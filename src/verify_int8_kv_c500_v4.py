#!/usr/bin/env python3
"""
verify_int8_kv_c500_v4.py
Tests the 3 exact levers identified from v3's latency-bound diagnosis on MetaX C500:
  - Uses true contiguous PAGE_SIZE=64 (block_size=64 in platform.py -> 1 scalar phys_blk per 64 tokens, 4x fewer loop iters)
  - Kernel A: PAGE_SIZE=64 + K layout [B, H_KV, 64, D] + tl.dot(Q, tl.trans(K))
  - Kernel B: PAGE_SIZE=64 + K layout [B, H_KV, D, 64] (pre-transposed, ZERO tl.trans, matching #827)
  - Kernel C: PAGE_SIZE=64 + pure vector dot (NO tl.dot, NO GQA=8->16 zero-padding)
"""
import time
import torch
import triton
import triton.language as tl


@triton.jit
def _decode_int8_blk64_dot_kernel(
    q_ptr,          # [B, H_KV, GQA, D] bf16
    k_cache_ptr,    # [num_blocks, H_KV, BLOCK_N, D] int8 (contiguous!)
    v_cache_ptr,    # [num_blocks, H_KV, BLOCK_N, D] int8 (contiguous!)
    k_scale_ptr,    # [num_blocks, H_KV, BLOCK_N] float16
    v_scale_ptr,    # [num_blocks, H_KV, BLOCK_N] float16
    bt_ptr,         # [B, max_num_blocks] int32
    seq_lens_ptr,   # [B] int32
    mid_out_ptr,    # [B, H_KV, NUM_SPLITS, GQA, D] float32
    mid_lse_ptr,    # [B, H_KV, NUM_SPLITS, GQA] float32
    stride_qb, stride_qh, stride_qg,
    stride_cb, stride_ch, stride_cn,
    stride_sb, stride_sh,
    stride_bt_b,
    stride_mob, stride_moh, stride_mos, stride_mog,
    stride_mlb, stride_mlh, stride_mls,
    sm_scale,
    GQA: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    b = tl.program_id(0)
    kv_h = tl.program_id(1)
    split_id = tl.program_id(2)

    seq_len = tl.load(seq_lens_ptr + b)
    n_pages_total = tl.cdiv(seq_len, BLOCK_N)
    pages_per_split = tl.cdiv(n_pages_total, NUM_SPLITS)
    page_start = split_id * pages_per_split
    page_end = tl.minimum(page_start + pages_per_split, n_pages_total)

    g_offs = tl.arange(0, 16)
    g_mask = g_offs < GQA
    d_offs = tl.arange(0, HEAD_DIM)
    n_offs = tl.arange(0, BLOCK_N)

    if page_start >= page_end:
        lse_off = b * stride_mlb + kv_h * stride_mlh + split_id * stride_mls + g_offs
        tl.store(mid_lse_ptr + lse_off, tl.full((16,), -float("inf"), dtype=tl.float32), mask=g_mask)
        return

    q = tl.load(
        q_ptr + b * stride_qb + kv_h * stride_qh + g_offs[:, None] * stride_qg + d_offs[None, :],
        mask=g_mask[:, None], other=0.0,
    ).to(tl.bfloat16)

    m_i = tl.full((16,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((16,), dtype=tl.float32)
    acc = tl.zeros((16, HEAD_DIM), dtype=tl.float32)

    for page_idx in range(page_start, page_end):
        phys_blk = tl.load(bt_ptr + b * stride_bt_b + page_idx)
        tok_base = page_idx * BLOCK_N
        n_mask = (tok_base + n_offs) < seq_len

        c_base = phys_blk * stride_cb + kv_h * stride_ch
        s_base = phys_blk * stride_sb + kv_h * stride_sh

        k_i8 = tl.load(
            k_cache_ptr + c_base + n_offs[:, None] * stride_cn + d_offs[None, :],
            mask=n_mask[:, None], other=0,
        )
        k_sc = tl.load(k_scale_ptr + s_base + n_offs, mask=n_mask, other=0.0).to(tl.float32)

        qk = tl.dot(q, tl.trans(k_i8.to(tl.bfloat16))) * (k_sc[None, :] * sm_scale)
        qk = tl.where(n_mask[None, :], qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_i8 = tl.load(
            v_cache_ptr + c_base + n_offs[:, None] * stride_cn + d_offs[None, :],
            mask=n_mask[:, None], other=0,
        )
        v_sc = tl.load(v_scale_ptr + s_base + n_offs, mask=n_mask, other=0.0).to(tl.float32)

        p_sc = (p * v_sc[None, :]).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p_sc, v_i8.to(tl.bfloat16))
        m_i = m_ij

    acc = acc / tl.maximum(l_i[:, None], 1e-12)
    lse = m_i + tl.log(tl.maximum(l_i, 1e-12))

    mo_base = b * stride_mob + kv_h * stride_moh + split_id * stride_mos
    tl.store(mid_out_ptr + mo_base + g_offs[:, None] * stride_mog + d_offs[None, :], acc, mask=g_mask[:, None])
    lse_off = b * stride_mlb + kv_h * stride_mlh + split_id * stride_mls + g_offs
    tl.store(mid_lse_ptr + lse_off, lse, mask=g_mask)


@triton.jit
def _decode_int8_blk64_pretrans_k_kernel(
    q_ptr,          # [B, H_KV, GQA, D] bf16
    kt_cache_ptr,   # [num_blocks, H_KV, D, BLOCK_N] int8 (pre-transposed K, ZERO tl.trans!)
    v_cache_ptr,    # [num_blocks, H_KV, BLOCK_N, D] int8
    k_scale_ptr,    # [num_blocks, H_KV, BLOCK_N] float16
    v_scale_ptr,    # [num_blocks, H_KV, BLOCK_N] float16
    bt_ptr,         # [B, max_num_blocks] int32
    seq_lens_ptr,   # [B] int32
    mid_out_ptr, mid_lse_ptr,
    stride_qb, stride_qh, stride_qg,
    stride_ktb, stride_kth, stride_ktd,
    stride_vb, stride_vh, stride_vn,
    stride_sb, stride_sh,
    stride_bt_b,
    stride_mob, stride_moh, stride_mos, stride_mog,
    stride_mlb, stride_mlh, stride_mls,
    sm_scale,
    GQA: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    b = tl.program_id(0)
    kv_h = tl.program_id(1)
    split_id = tl.program_id(2)

    seq_len = tl.load(seq_lens_ptr + b)
    n_pages_total = tl.cdiv(seq_len, BLOCK_N)
    pages_per_split = tl.cdiv(n_pages_total, NUM_SPLITS)
    page_start = split_id * pages_per_split
    page_end = tl.minimum(page_start + pages_per_split, n_pages_total)

    g_offs = tl.arange(0, 16)
    g_mask = g_offs < GQA
    d_offs = tl.arange(0, HEAD_DIM)
    n_offs = tl.arange(0, BLOCK_N)

    if page_start >= page_end:
        lse_off = b * stride_mlb + kv_h * stride_mlh + split_id * stride_mls + g_offs
        tl.store(mid_lse_ptr + lse_off, tl.full((16,), -float("inf"), dtype=tl.float32), mask=g_mask)
        return

    q = tl.load(
        q_ptr + b * stride_qb + kv_h * stride_qh + g_offs[:, None] * stride_qg + d_offs[None, :],
        mask=g_mask[:, None], other=0.0,
    ).to(tl.bfloat16)

    m_i = tl.full((16,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((16,), dtype=tl.float32)
    acc = tl.zeros((16, HEAD_DIM), dtype=tl.float32)

    for page_idx in range(page_start, page_end):
        phys_blk = tl.load(bt_ptr + b * stride_bt_b + page_idx)
        tok_base = page_idx * BLOCK_N
        n_mask = (tok_base + n_offs) < seq_len

        kt_base = phys_blk * stride_ktb + kv_h * stride_kth
        v_base = phys_blk * stride_vb + kv_h * stride_vh
        s_base = phys_blk * stride_sb + kv_h * stride_sh

        kt_i8 = tl.load(
            kt_cache_ptr + kt_base + d_offs[:, None] * stride_ktd + n_offs[None, :],
            mask=n_mask[None, :], other=0,
        )
        k_sc = tl.load(k_scale_ptr + s_base + n_offs, mask=n_mask, other=0.0).to(tl.float32)

        qk = tl.dot(q, kt_i8.to(tl.bfloat16)) * (k_sc[None, :] * sm_scale)
        qk = tl.where(n_mask[None, :], qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_i8 = tl.load(
            v_cache_ptr + v_base + n_offs[:, None] * stride_vn + d_offs[None, :],
            mask=n_mask[:, None], other=0,
        )
        v_sc = tl.load(v_scale_ptr + s_base + n_offs, mask=n_mask, other=0.0).to(tl.float32)

        p_sc = (p * v_sc[None, :]).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p_sc, v_i8.to(tl.bfloat16))
        m_i = m_ij

    acc = acc / tl.maximum(l_i[:, None], 1e-12)
    lse = m_i + tl.log(tl.maximum(l_i, 1e-12))

    mo_base = b * stride_mob + kv_h * stride_moh + split_id * stride_mos
    tl.store(mid_out_ptr + mo_base + g_offs[:, None] * stride_mog + d_offs[None, :], acc, mask=g_mask[:, None])
    lse_off = b * stride_mlb + kv_h * stride_mlh + split_id * stride_mls + g_offs
    tl.store(mid_lse_ptr + lse_off, lse, mask=g_mask)


@triton.jit
def _decode_int8_blk64_vec_kernel(
    q_ptr,          # [B, H_Q, D] bf16 — 1 Q head per CTA (NO tl.dot, NO GQA padding)
    k_cache_ptr,    # [num_blocks, H_KV, BLOCK_N, D] int8
    v_cache_ptr,    # [num_blocks, H_KV, BLOCK_N, D] int8
    k_scale_ptr,    # [num_blocks, H_KV, BLOCK_N] float16
    v_scale_ptr,    # [num_blocks, H_KV, BLOCK_N] float16
    bt_ptr,         # [B, max_num_blocks] int32
    seq_lens_ptr,   # [B] int32
    mid_out_ptr,    # [B, H_Q, NUM_SPLITS, D] float32
    mid_lse_ptr,    # [B, H_Q, NUM_SPLITS] float32
    stride_qb, stride_qh,
    stride_cb, stride_ch, stride_cn,
    stride_sb, stride_sh,
    stride_bt_b,
    stride_mob, stride_moh, stride_mos,
    stride_mlb, stride_mlh,
    sm_scale,
    GQA: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    b = tl.program_id(0)
    hq = tl.program_id(1)
    split_id = tl.program_id(2)
    kv_h = hq // GQA

    seq_len = tl.load(seq_lens_ptr + b)
    n_pages_total = tl.cdiv(seq_len, BLOCK_N)
    pages_per_split = tl.cdiv(n_pages_total, NUM_SPLITS)
    page_start = split_id * pages_per_split
    page_end = tl.minimum(page_start + pages_per_split, n_pages_total)

    d_offs = tl.arange(0, HEAD_DIM)
    n_offs = tl.arange(0, BLOCK_N)

    if page_start >= page_end:
        tl.store(mid_lse_ptr + b * stride_mlb + hq * stride_mlh + split_id, -float("inf"))
        return

    q = tl.load(q_ptr + b * stride_qb + hq * stride_qh + d_offs).to(tl.float32) * sm_scale
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)

    for page_idx in range(page_start, page_end):
        phys_blk = tl.load(bt_ptr + b * stride_bt_b + page_idx)
        tok_base = page_idx * BLOCK_N
        n_mask = (tok_base + n_offs) < seq_len

        c_base = phys_blk * stride_cb + kv_h * stride_ch
        s_base = phys_blk * stride_sb + kv_h * stride_sh

        k_i8 = tl.load(k_cache_ptr + c_base + n_offs[:, None] * stride_cn + d_offs[None, :], mask=n_mask[:, None], other=0)
        k_sc = tl.load(k_scale_ptr + s_base + n_offs, mask=n_mask, other=0.0).to(tl.float32)

        qk = tl.sum(k_i8.to(tl.float32) * q[None, :], axis=1) * k_sc
        qk = tl.where(n_mask, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=0))
        p = tl.exp(qk - m_ij)
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=0)

        v_i8 = tl.load(v_cache_ptr + c_base + n_offs[:, None] * stride_cn + d_offs[None, :], mask=n_mask[:, None], other=0)
        v_sc = tl.load(v_scale_ptr + s_base + n_offs, mask=n_mask, other=0.0).to(tl.float32)

        acc = acc * alpha + tl.sum((p * v_sc)[:, None] * v_i8.to(tl.float32), axis=0)
        m_i = m_ij

    acc = acc / tl.maximum(l_i, 1e-12)
    lse = m_i + tl.log(tl.maximum(l_i, 1e-12))
    tl.store(mid_out_ptr + b * stride_mob + hq * stride_moh + split_id * stride_mos + d_offs, acc)
    tl.store(mid_lse_ptr + b * stride_mlb + hq * stride_mlh + split_id, lse)


@triton.jit
def _split_kv_reduce_kernel(
    mid_out_ptr, mid_lse_ptr, out_ptr,
    stride_mob, stride_moh, stride_mos, stride_mog,
    stride_mlb, stride_mlh, stride_mls,
    stride_ob, stride_oh, stride_og,
    GQA: tl.constexpr, HEAD_DIM: tl.constexpr, NUM_SPLITS: tl.constexpr,
):
    b = tl.program_id(0)
    head_flat = tl.program_id(1)
    kv_h = head_flat // GQA
    g = head_flat % GQA
    s_offs = tl.arange(0, NUM_SPLITS)
    d_offs = tl.arange(0, HEAD_DIM)
    lse = tl.load(mid_lse_ptr + b * stride_mlb + kv_h * stride_mlh + s_offs * stride_mls + g)
    m_max = tl.max(lse, axis=0)
    w = tl.exp(lse - m_max)
    w_sum = tl.maximum(tl.sum(w, axis=0), 1e-12)
    mo = tl.load(mid_out_ptr + b * stride_mob + kv_h * stride_moh + s_offs[:, None] * stride_mos + g * stride_mog + d_offs[None, :])
    out = tl.sum(mo * w[:, None], axis=0) / w_sum
    tl.store(out_ptr + b * stride_ob + kv_h * stride_oh + g * stride_og + d_offs, out.to(tl.bfloat16))


def main():
    torch.manual_seed(42)
    B, SEQ_LEN, H_Q, H_KV, D, BLOCK_N = 64, 16384, 16, 2, 128, 64
    GQA = H_Q // H_KV
    sm_scale = 1.0 / (D ** 0.5)

    n_pages = SEQ_LEN // BLOCK_N
    num_blocks = B * n_pages
    bt64 = torch.arange(num_blocks, dtype=torch.int32, device="cuda").view(B, n_pages)
    seq_lens = torch.full((B,), SEQ_LEN, dtype=torch.int32, device="cuda")

    q = torch.randn(B, H_Q, D, dtype=torch.bfloat16, device="cuda")
    # Build BF16 reference with PAGE_SIZE=64 (flash_attn_with_kvcache expects [num_blocks, page_size, H_KV, D])
    k_bf16 = torch.randn(num_blocks, BLOCK_N, H_KV, D, dtype=torch.bfloat16, device="cuda")
    v_bf16 = torch.randn(num_blocks, BLOCK_N, H_KV, D, dtype=torch.bfloat16, device="cuda")

    from vllm_fl.dispatch.backends.vendor.metax.impl.attention.utils.fa_utils import flash_attn_with_kvcache
    def run_bf16():
        return flash_attn_with_kvcache(
            q=q.unsqueeze(1), k_cache=k_bf16, v_cache=v_bf16,
            block_table=bt64, cache_seqlens=seq_lens,
            softmax_scale=sm_scale, causal=True,
        ).squeeze(1)

    out_ref = run_bf16()
    for _ in range(5):
        run_bf16()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        run_bf16()
    torch.cuda.synchronize()
    us_ref = (time.perf_counter() - t0) / 30 * 1e6
    print(f"Baseline bf16_native (page64): {us_ref:7.1f} us/layer | 42L = {us_ref*42/1000:6.2f} ms/step\n")

    # Prepare INT8 caches in [num_blocks, H_KV, BLOCK_N, D] & pre-transposed K [num_blocks, H_KV, D, BLOCK_N]
    k_bhnd = k_bf16.permute(0, 2, 1, 3).contiguous()  # [num_blocks, H_KV, 64, 128]
    v_bhnd = v_bf16.permute(0, 2, 1, 3).contiguous()
    k_sc = (k_bhnd.float().abs().amax(dim=-1) / 127.0).clamp(min=1e-8)
    v_sc = (v_bhnd.float().abs().amax(dim=-1) / 127.0).clamp(min=1e-8)
    k_i8 = torch.round(k_bhnd.float() / k_sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).contiguous()
    v_i8 = torch.round(v_bhnd.float() / v_sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).contiguous()
    kt_i8 = k_i8.transpose(-1, -2).contiguous()  # [num_blocks, H_KV, 128, 64]
    k_sc16 = k_sc.to(torch.float16).contiguous()
    v_sc16 = v_sc.to(torch.float16).contiguous()

    q_4d = q.view(B, H_KV, GQA, D)
    out_i8 = torch.empty((B, H_Q, D), dtype=torch.bfloat16, device="cuda")
    out_4d = out_i8.view(B, H_KV, GQA, D)

    for num_splits in (8, 16):
        mid_out = torch.empty((B, H_KV, num_splits, GQA, D), dtype=torch.float32, device="cuda")
        mid_lse = torch.empty((B, H_KV, num_splits, GQA), dtype=torch.float32, device="cuda")
        for nw in (4, 8):
            # Kernel A: dot + tl.trans
            def run_a():
                _decode_int8_blk64_dot_kernel[(B, H_KV, num_splits)](
                    q_4d, k_i8, v_i8, k_sc16, v_sc16, bt64, seq_lens, mid_out, mid_lse,
                    q_4d.stride(0), q_4d.stride(1), q_4d.stride(2),
                    k_i8.stride(0), k_i8.stride(1), k_i8.stride(2),
                    k_sc16.stride(0), k_sc16.stride(1), bt64.stride(0),
                    mid_out.stride(0), mid_out.stride(1), mid_out.stride(2), mid_out.stride(3),
                    mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
                    sm_scale, GQA=GQA, HEAD_DIM=D, BLOCK_N=BLOCK_N, NUM_SPLITS=num_splits, num_warps=nw,
                )
                _split_kv_reduce_kernel[(B, H_Q)](
                    mid_out, mid_lse, out_4d,
                    mid_out.stride(0), mid_out.stride(1), mid_out.stride(2), mid_out.stride(3),
                    mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
                    out_4d.stride(0), out_4d.stride(1), out_4d.stride(2),
                    GQA=GQA, HEAD_DIM=D, NUM_SPLITS=num_splits, num_warps=2,
                )
                return out_i8

            # Kernel B: dot + pre-transposed K (ZERO tl.trans)
            def run_b():
                _decode_int8_blk64_pretrans_k_kernel[(B, H_KV, num_splits)](
                    q_4d, kt_i8, v_i8, k_sc16, v_sc16, bt64, seq_lens, mid_out, mid_lse,
                    q_4d.stride(0), q_4d.stride(1), q_4d.stride(2),
                    kt_i8.stride(0), kt_i8.stride(1), kt_i8.stride(2),
                    v_i8.stride(0), v_i8.stride(1), v_i8.stride(2),
                    k_sc16.stride(0), k_sc16.stride(1), bt64.stride(0),
                    mid_out.stride(0), mid_out.stride(1), mid_out.stride(2), mid_out.stride(3),
                    mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
                    sm_scale, GQA=GQA, HEAD_DIM=D, BLOCK_N=BLOCK_N, NUM_SPLITS=num_splits, num_warps=nw,
                )
                _split_kv_reduce_kernel[(B, H_Q)](
                    mid_out, mid_lse, out_4d,
                    mid_out.stride(0), mid_out.stride(1), mid_out.stride(2), mid_out.stride(3),
                    mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
                    out_4d.stride(0), out_4d.stride(1), out_4d.stride(2),
                    GQA=GQA, HEAD_DIM=D, NUM_SPLITS=num_splits, num_warps=2,
                )
                return out_i8

            for label, fn in [("A_blk64_dot", run_a), ("B_blk64_pretransK", run_b)]:
                out_t = fn()
                torch.cuda.synchronize()
                cos = torch.nn.functional.cosine_similarity(out_ref.float().flatten(), out_t.float().flatten(), dim=0).item()
                for _ in range(5):
                    fn()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(30):
                    fn()
                torch.cuda.synchronize()
                us = (time.perf_counter() - t0) / 30 * 1e6
                print(f"  {label:18s} splits={num_splits:2d} warps={nw}: {us:7.1f} us/layer (42L={us*42/1000:5.2f} ms) | cos={cos:.6f}")

    # Kernel C: pure vector dot (NO tl.dot, NO GQA padding)
    for num_splits in (8, 16):
        mid_out_v = torch.empty((B, H_Q, num_splits, D), dtype=torch.float32, device="cuda")
        mid_lse_v = torch.empty((B, H_Q, num_splits), dtype=torch.float32, device="cuda")
        for nw in (4,):
            def run_c():
                _decode_int8_blk64_vec_kernel[(B, H_Q, num_splits)](
                    q, k_i8, v_i8, k_sc16, v_sc16, bt64, seq_lens, mid_out_v, mid_lse_v,
                    q.stride(0), q.stride(1),
                    k_i8.stride(0), k_i8.stride(1), k_i8.stride(2),
                    k_sc16.stride(0), k_sc16.stride(1), bt64.stride(0),
                    mid_out_v.stride(0), mid_out_v.stride(1), mid_out_v.stride(2),
                    mid_lse_v.stride(0), mid_lse_v.stride(1),
                    sm_scale, GQA=GQA, HEAD_DIM=D, BLOCK_N=BLOCK_N, NUM_SPLITS=num_splits, num_warps=nw,
                )
                return mid_out_v
            for _ in range(5):
                run_c()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(30):
                run_c()
            torch.cuda.synchronize()
            us = (time.perf_counter() - t0) / 30 * 1e6
            print(f"  {'C_blk64_vec_nodot':18s} splits={num_splits:2d} warps={nw}: {us:7.1f} us/layer (42L={us*42/1000:5.2f} ms) [stage1 only]")


if __name__ == "__main__":
    main()