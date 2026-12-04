#!/usr/bin/env python3
"""
verify_int8_kv_c500_v2.py
Optimized Triton INT8 KV Split-KV Decode for MetaX C500:
  1. Scale hoisting: move k_scale to after QK^T and v_scale onto P before P*V
     (reduces dequant multiplications by 8x for D=128; int8->bf16 is exact).
  2. Multi-page vectorized loading (BLOCK_N=32 or 64, loading 2 or 4 pages/iter).
  3. Sweeps BLOCK_N x NUM_SPLITS x num_warps against native BF16 flash_attn_with_kvcache.
"""
import time
import torch
import triton
import triton.language as tl


@triton.jit
def _reshape_and_cache_int8_kernel(
    key_ptr, val_ptr,
    k_cache_ptr, v_cache_ptr,
    k_scale_ptr, v_scale_ptr,
    slot_map_ptr,
    stride_kn, stride_kh,
    stride_vn, stride_vh,
    stride_cb, stride_cs, stride_ch,
    stride_sb, stride_ss,
    H_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    tok = tl.program_id(0)
    slot = tl.load(slot_map_ptr + tok)
    if slot < 0:
        return
    blk = slot // BLOCK_SIZE
    off = slot % BLOCK_SIZE
    d_offs = tl.arange(0, HEAD_DIM)

    for h in tl.static_range(0, H_KV):
        k = tl.load(key_ptr + tok * stride_kn + h * stride_kh + d_offs).to(tl.float32)
        v = tl.load(val_ptr + tok * stride_vn + h * stride_vh + d_offs).to(tl.float32)

        ks = tl.maximum(tl.max(tl.abs(k), axis=0) / 127.0, 1e-8)
        vs = tl.maximum(tl.max(tl.abs(v), axis=0) / 127.0, 1e-8)

        kq = k / ks
        k_q = tl.where(kq >= 0.0, kq + 0.5, kq - 0.5).to(tl.int8)
        vq = v / vs
        v_q = tl.where(vq >= 0.0, vq + 0.5, vq - 0.5).to(tl.int8)

        c_off = blk * stride_cb + off * stride_cs + h * stride_ch + d_offs
        s_off = blk * stride_sb + off * stride_ss + h
        tl.store(k_cache_ptr + c_off, k_q)
        tl.store(v_cache_ptr + c_off, v_q)
        tl.store(k_scale_ptr + s_off, ks.to(tl.float16))
        tl.store(v_scale_ptr + s_off, vs.to(tl.float16))


@triton.jit
def _paged_decode_split_kv_int8_v2_kernel(
    q_ptr,          # [B, H_KV, GQA, D] bf16
    k_cache_ptr,    # [num_blocks, PAGE_SIZE, H_KV, D] int8
    v_cache_ptr,    # [num_blocks, PAGE_SIZE, H_KV, D] int8
    k_scale_ptr,    # [num_blocks, PAGE_SIZE, H_KV] float16
    v_scale_ptr,    # [num_blocks, PAGE_SIZE, H_KV] float16
    bt_ptr,         # [B, max_num_blocks] int32
    seq_lens_ptr,   # [B] int32
    mid_out_ptr,    # [B, H_KV, NUM_SPLITS, GQA, D] float32
    mid_lse_ptr,    # [B, H_KV, NUM_SPLITS, GQA] float32
    stride_qb, stride_qh, stride_qg,
    stride_cb, stride_cs, stride_ch,
    stride_sb, stride_ss,
    stride_bt_b,
    stride_mob, stride_moh, stride_mos, stride_mog,
    stride_mlb, stride_mlh, stride_mls,
    sm_scale,
    GQA: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGES_PER_ITER: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    b = tl.program_id(0)
    kv_h = tl.program_id(1)
    split_id = tl.program_id(2)

    seq_len = tl.load(seq_lens_ptr + b)
    n_pages_total = tl.cdiv(seq_len, PAGE_SIZE)
    pages_per_split = tl.cdiv(tl.cdiv(n_pages_total, NUM_SPLITS), PAGES_PER_ITER) * PAGES_PER_ITER
    page_start = split_id * pages_per_split
    page_end = tl.minimum(page_start + pages_per_split, n_pages_total)

    g_offs = tl.arange(0, 16)
    g_mask = g_offs < GQA
    d_offs = tl.arange(0, HEAD_DIM)

    if page_start >= page_end:
        lse_off = b * stride_mlb + kv_h * stride_mlh + split_id * stride_mls + g_offs
        tl.store(mid_lse_ptr + lse_off, tl.full((16,), -float("inf"), dtype=tl.float32), mask=g_mask)
        return

    q = tl.load(
        q_ptr + b * stride_qb + kv_h * stride_qh + g_offs[:, None] * stride_qg + d_offs[None, :],
        mask=g_mask[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    m_i = tl.full((16,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((16,), dtype=tl.float32)
    acc = tl.zeros((16, HEAD_DIM), dtype=tl.float32)

    p_idx = tl.arange(0, PAGES_PER_ITER)
    s_idx = tl.arange(0, PAGE_SIZE)
    n_offs = tl.arange(0, BLOCK_N)

    for p_base in range(page_start, page_end, PAGES_PER_ITER):
        p_valid = (p_base + p_idx) < n_pages_total
        blk_ids = tl.load(bt_ptr + b * stride_bt_b + (p_base + p_idx), mask=p_valid, other=0)

        tok_base = p_base * PAGE_SIZE
        n_mask = (tok_base + n_offs) < seq_len

        row_c = (blk_ids[:, None] * stride_cb + s_idx[None, :] * stride_cs).reshape(BLOCK_N)
        row_s = (blk_ids[:, None] * stride_sb + s_idx[None, :] * stride_ss).reshape(BLOCK_N)

        k_i8 = tl.load(
            k_cache_ptr + kv_h * stride_ch + row_c[:, None] + d_offs[None, :],
            mask=n_mask[:, None],
            other=0,
        )
        k_sc = tl.load(k_scale_ptr + kv_h + row_s, mask=n_mask, other=0.0).to(tl.float32)

        # Direct int8->bf16 (exact for [-127, 127]), hoist k_scale after QK^T
        k_bf16 = k_i8.to(tl.bfloat16)
        qk = tl.dot(q, tl.trans(k_bf16)) * (k_sc[None, :] * sm_scale)
        qk = tl.where(n_mask[None, :], qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_i8 = tl.load(
            v_cache_ptr + kv_h * stride_ch + row_c[:, None] + d_offs[None, :],
            mask=n_mask[:, None],
            other=0,
        )
        v_sc = tl.load(v_scale_ptr + kv_h + row_s, mask=n_mask, other=0.0).to(tl.float32)

        # Hoist v_scale onto P before P*V dot (8x fewer muls)
        p_scaled = (p * v_sc[None, :]).to(tl.bfloat16)
        v_bf16 = v_i8.to(tl.bfloat16)

        acc = acc * alpha[:, None] + tl.dot(p_scaled, v_bf16)
        m_i = m_ij

    acc = acc / tl.maximum(l_i[:, None], 1e-12)
    lse = m_i + tl.log(tl.maximum(l_i, 1e-12))

    mo_base = b * stride_mob + kv_h * stride_moh + split_id * stride_mos
    tl.store(
        mid_out_ptr + mo_base + g_offs[:, None] * stride_mog + d_offs[None, :],
        acc,
        mask=g_mask[:, None],
    )
    lse_off = b * stride_mlb + kv_h * stride_mlh + split_id * stride_mls + g_offs
    tl.store(mid_lse_ptr + lse_off, lse, mask=g_mask)


@triton.jit
def _split_kv_reduce_kernel(
    mid_out_ptr, mid_lse_ptr, out_ptr,
    stride_mob, stride_moh, stride_mos, stride_mog,
    stride_mlb, stride_mlh, stride_mls,
    stride_ob, stride_oh, stride_og,
    GQA: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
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

    mo = tl.load(
        mid_out_ptr + b * stride_mob + kv_h * stride_moh + s_offs[:, None] * stride_mos + g * stride_mog + d_offs[None, :]
    )
    out = tl.sum(mo * w[:, None], axis=0) / w_sum
    tl.store(out_ptr + b * stride_ob + kv_h * stride_oh + g * stride_og + d_offs, out.to(tl.bfloat16))


def main():
    torch.manual_seed(42)
    B, SEQ_LEN, H_Q, H_KV, D, PAGE_SIZE = 64, 16384, 16, 2, 128, 16
    GQA = H_Q // H_KV
    sm_scale = 1.0 / (D ** 0.5)

    n_pages_per_seq = SEQ_LEN // PAGE_SIZE
    num_blocks = B * n_pages_per_seq
    block_table = torch.arange(num_blocks, dtype=torch.int32, device="cuda").view(B, n_pages_per_seq)
    seq_lens = torch.full((B,), SEQ_LEN, dtype=torch.int32, device="cuda")

    q = torch.randn(B, H_Q, D, dtype=torch.bfloat16, device="cuda")
    k_bf16 = torch.randn(num_blocks, PAGE_SIZE, H_KV, D, dtype=torch.bfloat16, device="cuda")
    v_bf16 = torch.randn(num_blocks, PAGE_SIZE, H_KV, D, dtype=torch.bfloat16, device="cuda")

    k_int8 = torch.empty_like(k_bf16, dtype=torch.int8)
    v_int8 = torch.empty_like(v_bf16, dtype=torch.int8)
    k_scale = torch.empty((num_blocks, PAGE_SIZE, H_KV), dtype=torch.float16, device="cuda")
    v_scale = torch.empty((num_blocks, PAGE_SIZE, H_KV), dtype=torch.float16, device="cuda")

    flat_slots = torch.arange(num_blocks * PAGE_SIZE, dtype=torch.int64, device="cuda")
    k_flat, v_flat = k_bf16.view(-1, H_KV, D), v_bf16.view(-1, H_KV, D)
    _reshape_and_cache_int8_kernel[(k_flat.shape[0],)](
        k_flat, v_flat, k_int8, v_int8, k_scale, v_scale, flat_slots,
        k_flat.stride(0), k_flat.stride(1), v_flat.stride(0), v_flat.stride(1),
        k_int8.stride(0), k_int8.stride(1), k_int8.stride(2),
        k_scale.stride(0), k_scale.stride(1),
        H_KV=H_KV, HEAD_DIM=D, BLOCK_SIZE=PAGE_SIZE, num_warps=4,
    )

    from vllm_fl.dispatch.backends.vendor.metax.impl.attention.utils.fa_utils import flash_attn_with_kvcache
    def run_bf16():
        return flash_attn_with_kvcache(
            q=q.unsqueeze(1), k_cache=k_bf16, v_cache=v_bf16,
            block_table=block_table, cache_seqlens=seq_lens,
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
    print(f"Baseline bf16_native: {us_ref:7.1f} us/layer | 42L = {us_ref*42/1000:6.2f} ms/step\n")

    q_4d = q.view(B, H_KV, GQA, D)
    out_int8 = torch.empty((B, H_Q, D), dtype=torch.bfloat16, device="cuda")
    out_4d = out_int8.view(B, H_KV, GQA, D)

    for pages_per_iter in (2, 4):
        block_n = pages_per_iter * PAGE_SIZE
        for num_splits in (4, 8, 16):
            mid_out = torch.empty((B, H_KV, num_splits, GQA, D), dtype=torch.float32, device="cuda")
            mid_lse = torch.empty((B, H_KV, num_splits, GQA), dtype=torch.float32, device="cuda")
            for nw in (4, 8):
                def run_v2():
                    _paged_decode_split_kv_int8_v2_kernel[(B, H_KV, num_splits)](
                        q_4d, k_int8, v_int8, k_scale, v_scale, block_table, seq_lens,
                        mid_out, mid_lse,
                        q_4d.stride(0), q_4d.stride(1), q_4d.stride(2),
                        k_int8.stride(0), k_int8.stride(1), k_int8.stride(2),
                        k_scale.stride(0), k_scale.stride(1),
                        block_table.stride(0),
                        mid_out.stride(0), mid_out.stride(1), mid_out.stride(2), mid_out.stride(3),
                        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
                        sm_scale,
                        GQA=GQA, HEAD_DIM=D, PAGE_SIZE=PAGE_SIZE,
                        PAGES_PER_ITER=pages_per_iter, BLOCK_N=block_n, NUM_SPLITS=num_splits,
                        num_warps=nw,
                    )
                    _split_kv_reduce_kernel[(B, H_Q)](
                        mid_out, mid_lse, out_4d,
                        mid_out.stride(0), mid_out.stride(1), mid_out.stride(2), mid_out.stride(3),
                        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
                        out_4d.stride(0), out_4d.stride(1), out_4d.stride(2),
                        GQA=GQA, HEAD_DIM=D, NUM_SPLITS=num_splits, num_warps=2,
                    )
                    return out_int8

                out_test = run_v2()
                torch.cuda.synchronize()
                cos = torch.nn.functional.cosine_similarity(out_ref.float().flatten(), out_test.float().flatten(), dim=0).item()
                for _ in range(5):
                    run_v2()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(30):
                    run_v2()
                torch.cuda.synchronize()
                us = (time.perf_counter() - t0) / 30 * 1e6
                print(f"  BLOCK_N={block_n:2d} splits={num_splits:2d} warps={nw}: {us:7.1f} us/layer (42L={us*42/1000:5.2f} ms) | cos={cos:.6f}")


if __name__ == "__main__":
    main()