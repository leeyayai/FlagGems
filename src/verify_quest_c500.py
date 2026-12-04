#!/usr/bin/env python3
"""
verify_quest_c500.py
5-second benchmark & recall/accuracy check on MetaX C500 for:
  Quest Page-Summary Sparse Selection + Native BF16 flash_attn_with_kvcache.
  Uses the exact identity:
      sum_d max(q_d * k_min_d, q_d * k_max_d) = q_pos @ k_max^T + q_neg @ k_min^T
  to score all 1,024 pages per request at 1/32 of full KV memory traffic,
  then feeds compact_bt directly into native 1.40 TB/s BF16 flash_attn_with_kvcache.
"""
import time
import torch
import triton
import triton.language as tl


@triton.jit
def _quest_score_pages_kernel(
    q_pos_ptr,      # [B, H_KV, GQA, D] bf16
    q_neg_ptr,      # [B, H_KV, GQA, D] bf16
    k_min_ptr,      # [num_blocks, H_KV, D] bf16
    k_max_ptr,      # [num_blocks, H_KV, D] bf16
    bt_ptr,         # [B, max_pages] int32
    seq_lens_ptr,   # [B] int32
    scores_ptr,     # [B, max_pages] float32
    stride_qb, stride_qh, stride_qg,
    stride_kb, stride_kh,
    stride_bt_b,
    stride_sc_b,
    max_pages,
    SINK_PAGES: tl.constexpr,
    LOCAL_PAGES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    GQA: tl.constexpr,
    H_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    b = tl.program_id(0)
    p_tile = tl.program_id(1)

    seq_len = tl.load(seq_lens_ptr + b)
    n_pages = tl.cdiv(seq_len, PAGE_SIZE)

    p_offs = p_tile * BLOCK_P + tl.arange(0, BLOCK_P)
    p_valid = p_offs < n_pages
    blk_ids = tl.load(bt_ptr + b * stride_bt_b + p_offs, mask=p_valid, other=0)

    d_offs = tl.arange(0, HEAD_DIM)
    g_offs = tl.arange(0, 16)
    g_mask = g_offs < GQA

    # Aggregate max upper-bound score across all 16 Q heads (2 KV groups x 8 Q heads)
    page_score = tl.full((BLOCK_P,), -1e30, dtype=tl.float32)

    for h in tl.static_range(0, H_KV):
        qp = tl.load(
            q_pos_ptr + b * stride_qb + h * stride_qh + g_offs[:, None] * stride_qg + d_offs[None, :],
            mask=g_mask[:, None], other=0.0,
        ).to(tl.bfloat16)
        qn = tl.load(
            q_neg_ptr + b * stride_qb + h * stride_qh + g_offs[:, None] * stride_qg + d_offs[None, :],
            mask=g_mask[:, None], other=0.0,
        ).to(tl.bfloat16)

        kmin = tl.load(
            k_min_ptr + blk_ids[:, None] * stride_kb + h * stride_kh + d_offs[None, :],
            mask=p_valid[:, None], other=0.0,
        ).to(tl.bfloat16)
        kmax = tl.load(
            k_max_ptr + blk_ids[:, None] * stride_kb + h * stride_kh + d_offs[None, :],
            mask=p_valid[:, None], other=0.0,
        ).to(tl.bfloat16)

        # [BLOCK_P, 128] x [128, 16] -> [BLOCK_P, 16] (ZERO K transpose!)
        ub = tl.dot(kmax, tl.trans(qp)) + tl.dot(kmin, tl.trans(qn))
        ub = tl.where(g_mask[None, :], ub, -1e30)
        head_max = tl.max(ub, axis=1)
        page_score = tl.maximum(page_score, head_max)

    # Anchor pages: force-keep sink pages and recent local pages (except very last page handled separately)
    is_last = p_offs == (n_pages - 1)
    is_anchor = (p_offs < SINK_PAGES) | ((p_offs >= (n_pages - LOCAL_PAGES)) & (~is_last))
    page_score = tl.where(is_anchor, 1e20, page_score)
    # Exclude out-of-range and very last page from topk (last page is pinned to compact_bt[:, -1])
    page_score = tl.where(p_valid & (~is_last), page_score, -1e30)

    tl.store(scores_ptr + b * stride_sc_b + p_offs, page_score, mask=p_offs < max_pages)


def build_compact_bt(
    q: torch.Tensor,          # [B, H_Q, D] bf16
    k_min: torch.Tensor,      # [num_blocks, H_KV, D] bf16
    k_max: torch.Tensor,      # [num_blocks, H_KV, D] bf16
    bt: torch.Tensor,         # [B, max_pages] int32
    seq_lens: torch.Tensor,   # [B] int32
    scores_buf: torch.Tensor, # [B, max_pages] float32
    compact_bt: torch.Tensor, # [B, K_BUDGET] int32
    compact_lens: torch.Tensor,
    k_budget: int,
    page_size: int = 16,
    sink_pages: int = 4,
    local_pages: int = 32,
):
    B, H_Q, D = q.shape
    H_KV = k_min.shape[1]
    GQA = H_Q // H_KV
    max_pages = bt.shape[1]

    q4 = q.view(B, H_KV, GQA, D)
    q_pos = torch.clamp(q4, min=0.0)
    q_neg = torch.clamp(q4, max=0.0)

    BLOCK_P = 32
    grid = (B, triton.cdiv(max_pages, BLOCK_P))
    _quest_score_pages_kernel[grid](
        q_pos, q_neg, k_min, k_max, bt, seq_lens, scores_buf,
        q_pos.stride(0), q_pos.stride(1), q_pos.stride(2),
        k_min.stride(0), k_min.stride(1),
        bt.stride(0), scores_buf.stride(0),
        max_pages,
        SINK_PAGES=sink_pages, LOCAL_PAGES=local_pages,
        PAGE_SIZE=page_size, GQA=GQA, H_KV=H_KV, HEAD_DIM=D, BLOCK_P=BLOCK_P,
        num_warps=4,
    )

    # Pick top (k_budget - 1) full pages + pin the very last page to column -1
    top_idx = torch.topk(scores_buf, k=k_budget - 1, dim=-1, sorted=False).indices
    compact_bt[:, : k_budget - 1] = torch.gather(bt, dim=1, index=top_idx)

    last_page_idx = ((seq_lens - 1) // page_size).to(torch.int64).unsqueeze(1)
    compact_bt[:, k_budget - 1 : k_budget] = torch.gather(bt, dim=1, index=last_page_idx)

    last_rem = ((seq_lens - 1) % page_size) + 1
    compact_lens.copy_((k_budget - 1) * page_size + last_rem)
    return compact_bt, compact_lens


def main():
    torch.manual_seed(42)
    B, SEQ_LEN, H_Q, H_KV, D, PAGE_SIZE = 64, 16384, 16, 2, 128, 16
    sm_scale = 1.0 / (D ** 0.5)
    n_pages = SEQ_LEN // PAGE_SIZE
    num_blocks = B * n_pages

    bt = torch.arange(num_blocks, dtype=torch.int32, device="cuda").view(B, n_pages)
    seq_lens = torch.full((B,), SEQ_LEN, dtype=torch.int32, device="cuda")

    q = torch.randn(B, H_Q, D, dtype=torch.bfloat16, device="cuda")
    k_bf16 = torch.randn(num_blocks, PAGE_SIZE, H_KV, D, dtype=torch.bfloat16, device="cuda") * 0.5
    v_bf16 = torch.randn(num_blocks, PAGE_SIZE, H_KV, D, dtype=torch.bfloat16, device="cuda") * 0.5

    # Plant realistic heavy-hitter spikes (20 random historical pages per req aligned with Q)
    q_kv = q.view(B, H_KV, H_Q // H_KV, D).mean(dim=2)  # [B, H_KV, D]
    for b in range(B):
        spike_pages = torch.randint(4, n_pages - 32, (20,), device="cuda")
        for sp in spike_pages.tolist():
            blk = b * n_pages + sp
            k_bf16[blk, 0] = q_kv[b] * 2.5

    # Precompute page min/max summary [num_blocks, H_KV, D]
    k_min = k_bf16.amin(dim=1).contiguous()
    k_max = k_bf16.amax(dim=1).contiguous()

    from vllm_fl.dispatch.backends.vendor.metax.impl.attention.utils.fa_utils import flash_attn_with_kvcache

    def run_bf16_full():
        return flash_attn_with_kvcache(
            q=q.unsqueeze(1), k_cache=k_bf16, v_cache=v_bf16,
            block_table=bt, cache_seqlens=seq_lens,
            softmax_scale=sm_scale, causal=True,
        ).squeeze(1)

    out_ref = run_bf16_full()
    for _ in range(5):
        run_bf16_full()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        run_bf16_full()
    torch.cuda.synchronize()
    us_ref = (time.perf_counter() - t0) / 30 * 1e6
    print(f"Baseline bf16_native (full 16K = 1024 pages): {us_ref:7.1f} us/layer | 42L = {us_ref*42/1000:5.2f} ms/step\n")

    scores_buf = torch.empty((B, n_pages), dtype=torch.float32, device="cuda")

    for k_budget in (128, 256, 384):
        compact_bt = torch.empty((B, k_budget), dtype=torch.int32, device="cuda")
        compact_lens = torch.empty((B,), dtype=torch.int32, device="cuda")

        def run_select_only():
            return build_compact_bt(q, k_min, k_max, bt, seq_lens, scores_buf, compact_bt, compact_lens, k_budget)

        def run_e2e_quest():
            cbt, clens = build_compact_bt(q, k_min, k_max, bt, seq_lens, scores_buf, compact_bt, compact_lens, k_budget)
            return flash_attn_with_kvcache(
                q=q.unsqueeze(1), k_cache=k_bf16, v_cache=v_bf16,
                block_table=cbt, cache_seqlens=clens,
                softmax_scale=sm_scale, causal=True,
            ).squeeze(1)

        out_q = run_e2e_quest()
        torch.cuda.synchronize()
        cos = torch.nn.functional.cosine_similarity(out_ref.float().flatten(), out_q.float().flatten(), dim=0).item()

        for _ in range(5):
            run_select_only()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            run_select_only()
        torch.cuda.synchronize()
        us_sel = (time.perf_counter() - t0) / 30 * 1e6

        for _ in range(5):
            run_e2e_quest()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            run_e2e_quest()
        torch.cuda.synchronize()
        us_tot = (time.perf_counter() - t0) / 30 * 1e6
        us_fa = us_tot - us_sel
        speedup = us_ref / us_tot
        print(
            f"  K_BUDGET={k_budget:3d} ({k_budget*PAGE_SIZE:4d} tok): "
            f"select={us_sel:5.1f}us + native_fa={us_fa:5.1f}us = {us_tot:5.1f}us/layer "
            f"(42L={us_tot*42/1000:5.2f}ms, {speedup:.2f}x) | cos={cos:.6f}"
        )


if __name__ == "__main__":
    main()