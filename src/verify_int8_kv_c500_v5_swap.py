#!/usr/bin/env python3
"""
verify_int8_kv_c500_v5_swap.py
Tests swapped-dimension INT8 KV Decode (tl.dot(K, Q^T)) on MetaX C500:
  - Transposes Q ONCE outside the loop: q_t [128, 16]
  - Inner loop loads K [BLOCK_N, 128] contiguously -> tl.dot(k_bf16, q_t) [BLOCK_N, 16] (ZERO K transpose!)
  - Only transposes tiny p_sc_t [BLOCK_N, 16] -> [16, BLOCK_N] for P*V
  - Tests true contiguous PAGE_SIZE=16 and PAGE_SIZE=32 (avoids BLOCK_N=64 VGPR spill)
"""
import time
import torch
import triton
import triton.language as tl


@triton.jit
def _decode_int8_swap_kernel(
    q_ptr,          # [B, H_KV, GQA, D] bf16
    k_cache_ptr,    # [num_blocks, H_KV, BLOCK_N, D] int8
    v_cache_ptr,    # [num_blocks, H_KV, BLOCK_N, D] int8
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

    # Load Q [16, 128] and transpose ONCE outside loop -> q_t [128, 16]
    q = tl.load(
        q_ptr + b * stride_qb + kv_h * stride_qh + g_offs[:, None] * stride_qg + d_offs[None, :],
        mask=g_mask[:, None], other=0.0,
    ).to(tl.bfloat16)
    q_t = tl.trans(q)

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

        # Swapped dot: K [BLOCK_N, 128] x Q^T [128, 16] -> [BLOCK_N, 16] (ZERO K transpose!)
        qk_t = tl.dot(k_i8.to(tl.bfloat16), q_t) * (k_sc[:, None] * sm_scale)
        qk_t = tl.where(n_mask[:, None], qk_t, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk_t, axis=0))
        p_t = tl.exp(qk_t - m_ij[None, :])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p_t, axis=0)

        v_i8 = tl.load(
            v_cache_ptr + c_base + n_offs[:, None] * stride_cn + d_offs[None, :],
            mask=n_mask[:, None], other=0,
        )
        v_sc = tl.load(v_scale_ptr + s_base + n_offs, mask=n_mask, other=0.0).to(tl.float32)

        # Transpose only tiny [BLOCK_N, 16] -> [16, BLOCK_N]
        p_sc = tl.trans((p_t * v_sc[:, None]).to(tl.bfloat16))
        acc = acc * alpha[:, None] + tl.dot(p_sc, v_i8.to(tl.bfloat16))
        m_i = m_ij

    acc = acc / tl.maximum(l_i[:, None], 1e-12)
    lse = m_i + tl.log(tl.maximum(l_i, 1e-12))

    mo_base = b * stride_mob + kv_h * stride_moh + split_id * stride_mos
    tl.store(mid_out_ptr + mo_base + g_offs[:, None] * stride_mog + d_offs[None, :], acc, mask=g_mask[:, None])
    lse_off = b * stride_mlb + kv_h * stride_mlh + split_id * stride_mls + g_offs
    tl.store(mid_lse_ptr + lse_off, lse, mask=g_mask)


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


def run_for_page_size(page_size: int):
    torch.manual_seed(42)
    B, SEQ_LEN, H_Q, H_KV, D = 64, 16384, 16, 2, 128
    GQA = H_Q // H_KV
    sm_scale = 1.0 / (D ** 0.5)

    n_pages = SEQ_LEN // page_size
    num_blocks = B * n_pages
    bt = torch.arange(num_blocks, dtype=torch.int32, device="cuda").view(B, n_pages)
    seq_lens = torch.full((B,), SEQ_LEN, dtype=torch.int32, device="cuda")

    q = torch.randn(B, H_Q, D, dtype=torch.bfloat16, device="cuda")
    k_bf16 = torch.randn(num_blocks, page_size, H_KV, D, dtype=torch.bfloat16, device="cuda")
    v_bf16 = torch.randn(num_blocks, page_size, H_KV, D, dtype=torch.bfloat16, device="cuda")

    from vllm_fl.dispatch.backends.vendor.metax.impl.attention.utils.fa_utils import flash_attn_with_kvcache
    def run_bf16():
        return flash_attn_with_kvcache(
            q=q.unsqueeze(1), k_cache=k_bf16, v_cache=v_bf16,
            block_table=bt, cache_seqlens=seq_lens,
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
    print(f"\n=== PAGE_SIZE={page_size} | Baseline bf16_native: {us_ref:7.1f} us/layer (42L={us_ref*42/1000:5.2f} ms) ===")

    k_bhnd = k_bf16.permute(0, 2, 1, 3).contiguous()
    v_bhnd = v_bf16.permute(0, 2, 1, 3).contiguous()
    k_sc = (k_bhnd.float().abs().amax(dim=-1) / 127.0).clamp(min=1e-8)
    v_sc = (v_bhnd.float().abs().amax(dim=-1) / 127.0).clamp(min=1e-8)
    k_i8 = torch.round(k_bhnd.float() / k_sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).contiguous()
    v_i8 = torch.round(v_bhnd.float() / v_sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).contiguous()
    k_sc16 = k_sc.to(torch.float16).contiguous()
    v_sc16 = v_sc.to(torch.float16).contiguous()

    q_4d = q.view(B, H_KV, GQA, D)
    out_i8 = torch.empty((B, H_Q, D), dtype=torch.bfloat16, device="cuda")
    out_4d = out_i8.view(B, H_KV, GQA, D)

    for num_splits in (8, 16, 32):
        mid_out = torch.empty((B, H_KV, num_splits, GQA, D), dtype=torch.float32, device="cuda")
        mid_lse = torch.empty((B, H_KV, num_splits, GQA), dtype=torch.float32, device="cuda")
        for nw in (2, 4):
            def run_swap():
                _decode_int8_swap_kernel[(B, H_KV, num_splits)](
                    q_4d, k_i8, v_i8, k_sc16, v_sc16, bt, seq_lens, mid_out, mid_lse,
                    q_4d.stride(0), q_4d.stride(1), q_4d.stride(2),
                    k_i8.stride(0), k_i8.stride(1), k_i8.stride(2),
                    k_sc16.stride(0), k_sc16.stride(1), bt.stride(0),
                    mid_out.stride(0), mid_out.stride(1), mid_out.stride(2), mid_out.stride(3),
                    mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
                    sm_scale, GQA=GQA, HEAD_DIM=D, BLOCK_N=page_size, NUM_SPLITS=num_splits, num_warps=nw,
                )
                _split_kv_reduce_kernel[(B, H_Q)](
                    mid_out, mid_lse, out_4d,
                    mid_out.stride(0), mid_out.stride(1), mid_out.stride(2), mid_out.stride(3),
                    mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
                    out_4d.stride(0), out_4d.stride(1), out_4d.stride(2),
                    GQA=GQA, HEAD_DIM=D, NUM_SPLITS=num_splits, num_warps=2,
                )
                return out_i8

            out_t = run_swap()
            torch.cuda.synchronize()
            cos = torch.nn.functional.cosine_similarity(out_ref.float().flatten(), out_t.float().flatten(), dim=0).item()
            for _ in range(5):
                run_swap()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(30):
                run_swap()
            torch.cuda.synchronize()
            us = (time.perf_counter() - t0) / 30 * 1e6
            print(f"  swap_dot BLOCK_N={page_size:2d} splits={num_splits:2d} warps={nw}: {us:7.1f} us/layer (42L={us*42/1000:5.2f} ms) | cos={cos:.6f}")


if __name__ == "__main__":
    for ps in (16, 32):
        run_for_page_size(ps)