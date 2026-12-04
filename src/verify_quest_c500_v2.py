#!/usr/bin/env python3
"""
verify_quest_c500_v2.py
5-second benchmark on MetaX C500 testing all 3 select-latency optimizations:
  1. Fused q_pos / q_neg inside _quest_score_pages_kernel (zero external torch.clamp)
  2. PAGE_SIZE=16 vs PAGE_SIZE=32 (halves pages 1024->512, topk size, and summary VRAM 6.25%->3.1%)
  3. Step-interval reuse (refresh full topk every R=4 steps; intermediate steps only update last page)
Also verifies spike recall & cos_sim on realistic peaky attention distributions.
"""
import time
import torch
import triton
import triton.language as tl


@triton.jit
def _quest_score_pages_fused_kernel(
    q_ptr,          # [B, H_KV, GQA, D] bf16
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

    page_score = tl.full((BLOCK_P,), -1e30, dtype=tl.float32)

    for h in tl.static_range(0, H_KV):
        q = tl.load(
            q_ptr + b * stride_qb + h * stride_qh + g_offs[:, None] * stride_qg + d_offs[None, :],
            mask=g_mask[:, None], other=0.0,
        ).to(tl.float32)
        qp = tl.maximum(q, 0.0).to(tl.bfloat16)
        qn = tl.minimum(q, 0.0).to(tl.bfloat16)

        kmin = tl.load(
            k_min_ptr + blk_ids[:, None] * stride_kb + h * stride_kh + d_offs[None, :],
            mask=p_valid[:, None], other=0.0,
        ).to(tl.bfloat16)
        kmax = tl.load(
            k_max_ptr + blk_ids[:, None] * stride_kb + h * stride_kh + d_offs[None, :],
            mask=p_valid[:, None], other=0.0,
        ).to(tl.bfloat16)

        ub = tl.dot(kmax, tl.trans(qp)) + tl.dot(kmin, tl.trans(qn))
        ub = tl.where(g_mask[None, :], ub, -1e30)
        page_score = tl.maximum(page_score, tl.max(ub, axis=1))

    is_last = p_offs == (n_pages - 1)
    is_anchor = (p_offs < SINK_PAGES) | ((p_offs >= (n_pages - LOCAL_PAGES)) & (~is_last))
    page_score = tl.where(is_anchor, 1e20, page_score)
    page_score = tl.where(p_valid & (~is_last), page_score, -1e30)

    tl.store(scores_ptr + b * stride_sc_b + p_offs, page_score, mask=p_offs < max_pages)


def select_full(
    q, k_min, k_max, bt, seq_lens, scores_buf, compact_bt, compact_lens,
    k_budget, page_size, sink_pages, local_pages,
):
    B, H_Q, D = q.shape
    H_KV = k_min.shape[1]
    GQA = H_Q // H_KV
    max_pages = bt.shape[1]
    q4 = q.view(B, H_KV, GQA, D)

    BLOCK_P = 32
    _quest_score_pages_fused_kernel[(B, triton.cdiv(max_pages, BLOCK_P))](
        q4, k_min, k_max, bt, seq_lens, scores_buf,
        q4.stride(0), q4.stride(1), q4.stride(2),
        k_min.stride(0), k_min.stride(1),
        bt.stride(0), scores_buf.stride(0),
        max_pages,
        SINK_PAGES=sink_pages, LOCAL_PAGES=local_pages,
        PAGE_SIZE=page_size, GQA=GQA, H_KV=H_KV, HEAD_DIM=D, BLOCK_P=BLOCK_P,
        num_warps=4,
    )

    top_idx = torch.topk(scores_buf, k=k_budget - 1, dim=-1, sorted=False).indices
    compact_bt[:, : k_budget - 1] = torch.gather(bt, dim=1, index=top_idx)

    last_page_idx = ((seq_lens - 1) // page_size).to(torch.int64).unsqueeze(1)
    compact_bt[:, k_budget - 1 : k_budget] = torch.gather(bt, dim=1, index=last_page_idx)
    last_rem = ((seq_lens - 1) % page_size) + 1
    compact_lens.copy_((k_budget - 1) * page_size + last_rem)
    return compact_bt, compact_lens


def select_refresh_last_only(bt, seq_lens, compact_bt, compact_lens, k_budget, page_size):
    """Fast path for intermediate decode steps: reuse historical pages, refresh only last page & length."""
    last_page_idx = ((seq_lens - 1) // page_size).to(torch.int64).unsqueeze(1)
    compact_bt[:, k_budget - 1 : k_budget] = torch.gather(bt, dim=1, index=last_page_idx)
    last_rem = ((seq_lens - 1) % page_size) + 1
    compact_lens.copy_((k_budget - 1) * page_size + last_rem)
    return compact_bt, compact_lens


def bench_page_size(page_size: int):
    torch.manual_seed(42)
    B, SEQ_LEN, H_Q, H_KV, D = 64, 16384, 16, 2, 128
    sm_scale = 1.0 / (D ** 0.5)
    n_pages = SEQ_LEN // page_size
    num_blocks = B * n_pages
    sink_pages = max(2, 64 // page_size)
    local_pages = max(8, 512 // page_size)

    bt = torch.arange(num_blocks, dtype=torch.int32, device="cuda").view(B, n_pages)
    seq_lens = torch.full((B,), SEQ_LEN, dtype=torch.int32, device="cuda")

    q = torch.randn(B, H_Q, D, dtype=torch.bfloat16, device="cuda")
    k_bf16 = torch.randn(num_blocks, page_size, H_KV, D, dtype=torch.bfloat16, device="cuda") * 0.4
    v_bf16 = torch.randn(num_blocks, page_size, H_KV, D, dtype=torch.bfloat16, device="cuda") * 0.4

    # Realistic peaky heavy-hitter spikes (20 historical pages strongly aligned with Q)
    q_kv = q.view(B, H_KV, H_Q // H_KV, D).mean(dim=2)
    q_kv = q_kv / (q_kv.norm(dim=-1, keepdim=True) + 1e-6) * 4.5
    planted = []
    for b in range(B):
        sp = torch.randint(sink_pages, n_pages - local_pages, (20,), device="cuda").unique()
        planted.append(set(sp.tolist()))
        for p in sp.tolist():
            k_bf16[b * n_pages + p, 0] = q_kv[b]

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
    print(f"\n=== PAGE_SIZE={page_size} (n_pages={n_pages}, summary={2.0/(2*page_size)*100:.2f}% KV) | Baseline bf16_native: {us_ref:.1f} us/layer (42L={us_ref*42/1000:.2f} ms) ===")

    scores_buf = torch.empty((B, n_pages), dtype=torch.float32, device="cuda")

    for target_toks in (2048, 4096):
        k_budget = target_toks // page_size
        compact_bt = torch.empty((B, k_budget), dtype=torch.int32, device="cuda")
        compact_lens = torch.empty((B,), dtype=torch.int32, device="cuda")

        # Accuracy + spike recall check
        cbt, clens = select_full(q, k_min, k_max, bt, seq_lens, scores_buf, compact_bt, compact_lens, k_budget, page_size, sink_pages, local_pages)
        out_q = flash_attn_with_kvcache(
            q=q.unsqueeze(1), k_cache=k_bf16, v_cache=v_bf16,
            block_table=cbt, cache_seqlens=clens,
            softmax_scale=sm_scale, causal=True,
        ).squeeze(1)
        torch.cuda.synchronize()
        cos = torch.nn.functional.cosine_similarity(out_ref.float().flatten(), out_q.float().flatten(), dim=0).item()

        cbt_cpu = cbt.cpu().tolist()
        hits, total_sp = 0, 0
        for b in range(B):
            chosen_pages = set((blk - b * n_pages) for blk in cbt_cpu[b])
            hits += len(planted[b] & chosen_pages)
            total_sp += len(planted[b])
        recall = hits / max(total_sp, 1) * 100.0

        # Measure full select only
        for _ in range(5):
            select_full(q, k_min, k_max, bt, seq_lens, scores_buf, compact_bt, compact_lens, k_budget, page_size, sink_pages, local_pages)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            select_full(q, k_min, k_max, bt, seq_lens, scores_buf, compact_bt, compact_lens, k_budget, page_size, sink_pages, local_pages)
        torch.cuda.synchronize()
        us_sel_full = (time.perf_counter() - t0) / 30 * 1e6

        # Measure fast refresh only (intermediate reuse steps)
        for _ in range(5):
            select_refresh_last_only(bt, seq_lens, compact_bt, compact_lens, k_budget, page_size)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            select_refresh_last_only(bt, seq_lens, compact_bt, compact_lens, k_budget, page_size)
        torch.cuda.synchronize()
        us_sel_fast = (time.perf_counter() - t0) / 30 * 1e6

        # Measure native_fa on compact_bt
        for _ in range(5):
            flash_attn_with_kvcache(q=q.unsqueeze(1), k_cache=k_bf16, v_cache=v_bf16, block_table=cbt, cache_seqlens=clens, softmax_scale=sm_scale, causal=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            flash_attn_with_kvcache(q=q.unsqueeze(1), k_cache=k_bf16, v_cache=v_bf16, block_table=cbt, cache_seqlens=clens, softmax_scale=sm_scale, causal=True)
        torch.cuda.synchronize()
        us_fa = (time.perf_counter() - t0) / 30 * 1e6

        tot_r1 = us_sel_full + us_fa
        tot_r4 = (us_sel_full + 3.0 * us_sel_fast) / 4.0 + us_fa
        print(
            f"  keep={target_toks:4d} ({k_budget:3d}p): sel_full={us_sel_full:5.1f}us, sel_fast={us_sel_fast:4.1f}us, fa={us_fa:5.1f}us | "
            f"R=1: {tot_r1:5.1f}us (42L={tot_r1*42/1000:5.2f}ms, {us_ref/tot_r1:.2f}x) | "
            f"R=4: {tot_r4:5.1f}us (42L={tot_r4*42/1000:5.2f}ms, {us_ref/tot_r4:.2f}x) | "
            f"recall={recall:5.1f}%, cos={cos:.6f}"
        )


if __name__ == "__main__":
    for ps in (16, 32):
        bench_page_size(ps)