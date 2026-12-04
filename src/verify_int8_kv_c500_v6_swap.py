#!/usr/bin/env python3
"""
verify_int8_kv_c500_v6_vec_small.py
最后两个未测组合:
  1. 纯向量(无 tl.dot/无转置), BLOCK_N in {16, 32}, num_warps in {1, 2, 4}
  2. 打印每个 kernel 的寄存器数 / spill 数(如果 MACA 的 triton 后端暴露这个信息),
     直接确认是不是寄存器溢出,而不是继续靠耗时数字猜
"""
import time
import torch
import triton
import triton.language as tl


@triton.jit
def _decode_int8_vec_kernel(
    q_ptr,          # [B, H_Q, D] bf16 — 1 query head per CTA, 无 GQA 补零, 无 tl.dot
    k_cache_ptr,    # [num_blocks, H_KV, BLOCK_N, D] int8
    v_cache_ptr,    # [num_blocks, H_KV, BLOCK_N, D] int8
    k_scale_ptr,    # [num_blocks, H_KV, BLOCK_N] float16
    v_scale_ptr,    # [num_blocks, H_KV, BLOCK_N] float16
    bt_ptr, seq_lens_ptr,
    mid_out_ptr, mid_lse_ptr,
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

        k_i8 = tl.load(k_cache_ptr + c_base + n_offs[:, None] * stride_cn + d_offs[None, :],
                        mask=n_mask[:, None], other=0)
        k_sc = tl.load(k_scale_ptr + s_base + n_offs, mask=n_mask, other=0.0).to(tl.float32)

        qk = tl.sum(k_i8.to(tl.float32) * q[None, :], axis=1) * k_sc
        qk = tl.where(n_mask, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=0))
        p = tl.exp(qk - m_ij)
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=0)

        v_i8 = tl.load(v_cache_ptr + c_base + n_offs[:, None] * stride_cn + d_offs[None, :],
                        mask=n_mask[:, None], other=0)
        v_sc = tl.load(v_scale_ptr + s_base + n_offs, mask=n_mask, other=0.0).to(tl.float32)

        acc = acc * alpha + tl.sum((p * v_sc)[:, None] * v_i8.to(tl.float32), axis=0)
        m_i = m_ij

    acc = acc / tl.maximum(l_i, 1e-12)
    lse = m_i + tl.log(tl.maximum(l_i, 1e-12))
    tl.store(mid_out_ptr + b * stride_mob + hq * stride_moh + split_id * stride_mos + d_offs, acc)
    tl.store(mid_lse_ptr + b * stride_mlb + hq * stride_mlh + split_id, lse)


@triton.jit
def _split_kv_reduce_vec_kernel(
    mid_out_ptr, mid_lse_ptr, out_ptr,
    stride_mob, stride_moh, stride_mos,
    stride_mlb, stride_mlh,
    stride_ob, stride_oh,
    HEAD_DIM: tl.constexpr, NUM_SPLITS: tl.constexpr,
):
    b = tl.program_id(0)
    hq = tl.program_id(1)
    s_offs = tl.arange(0, NUM_SPLITS)
    d_offs = tl.arange(0, HEAD_DIM)
    lse = tl.load(mid_lse_ptr + b * stride_mlb + hq * stride_mlh + s_offs)
    m_max = tl.max(lse, axis=0)
    w = tl.exp(lse - m_max)
    w_sum = tl.maximum(tl.sum(w, axis=0), 1e-12)
    mo = tl.load(mid_out_ptr + b * stride_mob + hq * stride_moh + s_offs[:, None] * stride_mos + d_offs[None, :])
    out = tl.sum(mo * w[:, None], axis=0) / w_sum
    tl.store(out_ptr + b * stride_ob + hq * stride_oh + d_offs, out.to(tl.bfloat16))


def _report_regs(compiled, label):
    """尽量打印寄存器/spill 信息；不同 Triton 版本属性名不一样，拿到什么算什么。"""
    info = []
    for attr in ("n_regs", "n_spills", "shared", "num_warps"):
        v = getattr(compiled, attr, None)
        if v is not None:
            info.append(f"{attr}={v}")
    if info:
        print(f"    [{label}] " + ", ".join(info))
    else:
        print(f"    [{label}] (此 Triton/MACA 版本未暴露 n_regs/n_spills 属性，建议改用 asm dump 或 profiler 确认)")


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
    print(f"\n=== PAGE_SIZE={page_size} | Baseline bf16_native: {us_ref:7.1f} us/layer ===")

    k_bhnd = k_bf16.permute(0, 2, 1, 3).contiguous()
    v_bhnd = v_bf16.permute(0, 2, 1, 3).contiguous()
    k_sc = (k_bhnd.float().abs().amax(dim=-1) / 127.0).clamp(min=1e-8)
    v_sc = (v_bhnd.float().abs().amax(dim=-1) / 127.0).clamp(min=1e-8)
    k_i8 = torch.round(k_bhnd.float() / k_sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).contiguous()
    v_i8 = torch.round(v_bhnd.float() / v_sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).contiguous()
    k_sc16 = k_sc.to(torch.float16).contiguous()
    v_sc16 = v_sc.to(torch.float16).contiguous()

    out_i8 = torch.empty((B, H_Q, D), dtype=torch.bfloat16, device="cuda")

    for num_splits in (8, 16):
        mid_out = torch.empty((B, H_Q, num_splits, D), dtype=torch.float32, device="cuda")
        mid_lse = torch.empty((B, H_Q, num_splits), dtype=torch.float32, device="cuda")
        for nw in (1, 2, 4):   # <-- 新增 num_warps=1
            def run_vec():
                k1 = _decode_int8_vec_kernel[(B, H_Q, num_splits)](
                    q, k_i8, v_i8, k_sc16, v_sc16, bt, seq_lens, mid_out, mid_lse,
                    q.stride(0), q.stride(1),
                    k_i8.stride(0), k_i8.stride(1), k_i8.stride(2),
                    k_sc16.stride(0), k_sc16.stride(1), bt.stride(0),
                    mid_out.stride(0), mid_out.stride(1), mid_out.stride(2),
                    mid_lse.stride(0), mid_lse.stride(1),
                    sm_scale, GQA=GQA, HEAD_DIM=D, BLOCK_N=page_size, NUM_SPLITS=num_splits, num_warps=nw,
                )
                k2 = _split_kv_reduce_vec_kernel[(B, H_Q)](
                    mid_out, mid_lse, out_i8,
                    mid_out.stride(0), mid_out.stride(1), mid_out.stride(2),
                    mid_lse.stride(0), mid_lse.stride(1),
                    out_i8.stride(0), out_i8.stride(1),
                    HEAD_DIM=D, NUM_SPLITS=num_splits, num_warps=2,
                )
                return out_i8, k1

            (out_t, compiled1) = run_vec()
            torch.cuda.synchronize()
            cos = torch.nn.functional.cosine_similarity(out_ref.float().flatten(), out_t.float().flatten(), dim=0).item()
            for _ in range(5):
                run_vec()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(30):
                run_vec()
            torch.cuda.synchronize()
            us = (time.perf_counter() - t0) / 30 * 1e6
            print(f"  vec_nodot BLOCK_N={page_size:2d} splits={num_splits:2d} warps={nw}: "
                  f"{us:7.1f} us/layer (42L={us*42/1000:5.2f} ms) | cos={cos:.6f}")
            _report_regs(compiled1, f"BLOCK_N={page_size} splits={num_splits} warps={nw}")


if __name__ == "__main__":
    for ps in (16, 32):
        run_for_page_size(ps)