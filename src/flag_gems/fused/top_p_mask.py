# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _top_p_stats_chunk_kernel(
    logits_ptr,
    p_ptr,
    stride_row,
    V,
    max_buf_ptr,
    min_buf_ptr,
    sumexp_buf_ptr,
    BLOCK_V: tl.constexpr,
):
    row = ext.program_id(0)
    chunk = ext.program_id(1)
    n_chunks = tl.num_programs(1)

    p = tl.load(p_ptr + row).to(tl.float32)
    if p >= 1.0:
        return

    offs = chunk * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = offs < V
    row_ptr = logits_ptr + row * stride_row
    x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)

    valid = mask & (x > -1e30)
    has_valid = tl.max(valid.to(tl.int32), axis=0) > 0
    m_c = tl.where(has_valid, tl.max(tl.where(valid, x, -float("inf")), axis=0), -float("inf"))
    min_c = tl.where(has_valid, tl.min(tl.where(valid, x, float("inf")), axis=0), float("inf"))
    sumexp_c = tl.sum(tl.where(valid, tl.exp(x - tl.where(has_valid, m_c, 0.0)), 0.0), axis=0)

    idx = row * n_chunks + chunk
    tl.store(max_buf_ptr + idx, m_c)
    tl.store(min_buf_ptr + idx, min_c)
    tl.store(sumexp_buf_ptr + idx, sumexp_c)


@libentry()
@triton.jit
def _top_p_stats_combine_kernel(
    p_ptr,
    max_buf_ptr,
    min_buf_ptr,
    sumexp_buf_ptr,
    n_chunks,
    m_out_ptr,
    lo_out_ptr,
    hi_out_ptr,
    target_mass_out_ptr,
    BLOCK_C: tl.constexpr,
):
    row = ext.program_id(0)
    p = tl.load(p_ptr + row).to(tl.float32)
    if p >= 1.0:
        return

    offs = tl.arange(0, BLOCK_C)
    mask = offs < n_chunks
    base = row * n_chunks

    local_max = tl.load(max_buf_ptr + base + offs, mask=mask, other=-float("inf"))
    local_min = tl.load(min_buf_ptr + base + offs, mask=mask, other=float("inf"))
    local_sumexp = tl.load(sumexp_buf_ptr + base + offs, mask=mask, other=0.0)

    m = tl.max(local_max, axis=0)
    min_x = tl.min(local_min, axis=0)
    m_safe = tl.where(m > -1e30, m, 0.0)
    valid_c = mask & (local_max > -1e30)
    z = tl.sum(tl.where(valid_c, local_sumexp * tl.exp(local_max - m_safe), 0.0), axis=0)

    tl.store(m_out_ptr + row, m)
    tl.store(lo_out_ptr + row, min_x)
    tl.store(hi_out_ptr + row, m)
    tl.store(target_mass_out_ptr + row, p * z)


@libentry()
@triton.jit
def _top_p_mass3_chunk_kernel(
    logits_ptr,
    p_ptr,
    stride_row,
    V,
    m_ptr,
    lo_ptr,
    hi_ptr,
    mass_buf_ptr,  # [B, 3, n_chunks]
    BLOCK_V: tl.constexpr,
):
    row = ext.program_id(0)
    chunk = ext.program_id(1)
    n_chunks = tl.num_programs(1)

    p = tl.load(p_ptr + row).to(tl.float32)
    if p >= 1.0:
        return

    m = tl.load(m_ptr + row)
    if m <= -1e30:
        return

    lo = tl.load(lo_ptr + row)
    hi = tl.load(hi_ptr + row)
    step = (hi - lo) * 0.25
    t1 = lo + step
    t2 = lo + 2.0 * step
    t3 = lo + 3.0 * step

    offs = chunk * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = offs < V
    row_ptr = logits_ptr + row * stride_row
    x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)

    valid = mask & (x > -1e30)
    w = tl.where(valid, tl.exp(x - m), 0.0)
    s1 = tl.sum(tl.where(x >= t1, w, 0.0), axis=0)
    s2 = tl.sum(tl.where(x >= t2, w, 0.0), axis=0)
    s3 = tl.sum(tl.where(x >= t3, w, 0.0), axis=0)

    base = row * 3 * n_chunks
    tl.store(mass_buf_ptr + base + chunk, s1)
    tl.store(mass_buf_ptr + base + n_chunks + chunk, s2)
    tl.store(mass_buf_ptr + base + 2 * n_chunks + chunk, s3)


@libentry()
@triton.jit
def _top_p_quad_combine_kernel(
    p_ptr,
    m_ptr,
    mass_buf_ptr,
    n_chunks,
    target_mass_ptr,
    lo_ptr,
    hi_ptr,
    BLOCK_C: tl.constexpr,
):
    row = ext.program_id(0)
    p = tl.load(p_ptr + row).to(tl.float32)
    if p >= 1.0:
        return

    m = tl.load(m_ptr + row)
    if m <= -1e30:
        return

    offs = tl.arange(0, BLOCK_C)
    mask = offs < n_chunks
    base = row * 3 * n_chunks

    s1 = tl.sum(tl.load(mass_buf_ptr + base + offs, mask=mask, other=0.0), axis=0)
    s2 = tl.sum(tl.load(mass_buf_ptr + base + n_chunks + offs, mask=mask, other=0.0), axis=0)
    s3 = tl.sum(tl.load(mass_buf_ptr + base + 2 * n_chunks + offs, mask=mask, other=0.0), axis=0)

    target_mass = tl.load(target_mass_ptr + row)
    lo = tl.load(lo_ptr + row)
    hi = tl.load(hi_ptr + row)
    step = (hi - lo) * 0.25
    t1 = lo + step
    t2 = lo + 2.0 * step
    t3 = lo + 3.0 * step

    new_lo = tl.where(
        s3 >= target_mass, t3,
        tl.where(s2 >= target_mass, t2, tl.where(s1 >= target_mass, t1, lo)),
    )
    new_hi = tl.where(
        s3 >= target_mass, hi,
        tl.where(s2 >= target_mass, t3, tl.where(s1 >= target_mass, t2, t1)),
    )

    tl.store(lo_ptr + row, new_lo)
    tl.store(hi_ptr + row, new_hi)


@libentry()
@triton.jit
def _top_p_finalize_kernel(
    logits_ptr,
    p_ptr,
    stride_row,
    V,
    m_ptr,
    lo_ptr,
    target_mass_ptr,
    BLOCK_V: tl.constexpr,
):
    row = ext.program_id(0)
    row_ptr = logits_ptr + row * stride_row

    p = tl.load(p_ptr + row).to(tl.float32)
    if p >= 1.0:
        return

    m = tl.load(m_ptr + row)
    if m <= -1e30:
        return

    lo = tl.load(lo_ptr + row)
    target_mass = tl.load(target_mass_ptr + row)

    # Snap lo to actual smallest valid logit >= lo (bcc636d exact boundary alignment)
    tau = float("inf")
    for start in range(0, V, BLOCK_V):
        offs = start + tl.arange(0, BLOCK_V)
        mask = offs < V
        x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
        boundary_x = tl.where(mask & (x >= lo) & (x > -1e30), x, float("inf"))
        tau = tl.minimum(tau, tl.min(boundary_x, axis=0))

    # Stable tie-breaking at boundary tau and in-place masking
    mass_gt = 0.0
    for start in range(0, V, BLOCK_V):
        offs = start + tl.arange(0, BLOCK_V)
        mask = offs < V
        x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
        cond_gt = mask & (x > tau) & (x > -1e30)
        mass_gt += tl.sum(tl.where(cond_gt, tl.exp(x - m), 0.0), axis=0)

    rem = tl.maximum(target_mass - mass_gt, 0.0)
    w_eq = tl.exp(tau - m)
    keep_eq_total = tl.maximum(tl.ceil(rem / tl.maximum(w_eq, 1e-38)).to(tl.int32), 0)
    if p <= 0.0:
        tau = m
        keep_eq_total = 1

    eq_seen = 0
    neg_inf = tl.full([BLOCK_V], -float("inf"), dtype=logits_ptr.dtype.element_ty)
    for start in range(0, V, BLOCK_V):
        offs = start + tl.arange(0, BLOCK_V)
        mask = offs < V
        x_orig = tl.load(row_ptr + offs, mask=mask, other=-float("inf"))
        x = x_orig.to(tl.float32)

        is_gt = x > tau
        is_eq = mask & (x == tau) & (x > -1e30)
        eq_i32 = is_eq.to(tl.int32)
        eq_global_rank = eq_seen + tl.cumsum(eq_i32, axis=0)

        pass_keep = is_gt | (is_eq & (eq_global_rank <= keep_eq_total))
        eq_seen += tl.sum(eq_i32, axis=0)

        out = tl.where(pass_keep, x_orig, neg_inf)
        tl.store(row_ptr + offs, out, mask=mask)


def top_p_mask_(
    logits: torch.Tensor,
    p: torch.Tensor,
    block_v: int = 4096,
    num_iters: int = 12,
) -> torch.Tensor:
    """In-place sort-free top-p masking on 2D logits [batch, vocab_size].

    Uses chunk-parallel 1-pass stats + fixed 12-round 4-ary (3-pivot) search
    (4^12 = 2^24 resolution) + exact bcc636d tie-break finalize.
    """
    logger.debug("GEMS TOP_P_MASK_")
    assert logits.ndim == 2, f"Expected 2D logits, got {logits.shape}"
    B, V = logits.shape
    if p.ndim == 0:
        p = p.expand(B)
    assert p.shape == (B,), f"Expected p shape ({B},), got {p.shape}"
    p = p.contiguous()

    n_chunks = triton.cdiv(V, block_v)
    BLOCK_C = triton.next_power_of_2(n_chunks)
    dev = logits.device
    stride_row = logits.stride(0)

    max_buf = torch.empty((B, n_chunks), dtype=torch.float32, device=dev)
    min_buf = torch.empty((B, n_chunks), dtype=torch.float32, device=dev)
    sumexp_buf = torch.empty((B, n_chunks), dtype=torch.float32, device=dev)
    m_out = torch.empty((B,), dtype=torch.float32, device=dev)
    lo_out = torch.empty((B,), dtype=torch.float32, device=dev)
    hi_out = torch.empty((B,), dtype=torch.float32, device=dev)
    target_mass_out = torch.empty((B,), dtype=torch.float32, device=dev)
    mass_buf = torch.empty((B, 3, n_chunks), dtype=torch.float32, device=dev)

    with torch_device_fn.device(dev):
        _top_p_stats_chunk_kernel[(B, n_chunks)](
            logits,
            p,
            stride_row,
            V,
            max_buf,
            min_buf,
            sumexp_buf,
            BLOCK_V=block_v,
            num_warps=4,
        )
        _top_p_stats_combine_kernel[(B,)](
            p,
            max_buf,
            min_buf,
            sumexp_buf,
            n_chunks,
            m_out,
            lo_out,
            hi_out,
            target_mass_out,
            BLOCK_C=BLOCK_C,
            num_warps=4,
        )
        for _ in range(num_iters):
            _top_p_mass3_chunk_kernel[(B, n_chunks)](
                logits,
                p,
                stride_row,
                V,
                m_out,
                lo_out,
                hi_out,
                mass_buf,
                BLOCK_V=block_v,
                num_warps=4,
            )
            _top_p_quad_combine_kernel[(B,)](
                p,
                m_out,
                mass_buf,
                n_chunks,
                target_mass_out,
                lo_out,
                hi_out,
                BLOCK_C=BLOCK_C,
                num_warps=4,
            )
        _top_p_finalize_kernel[(B,)](
            logits,
            p,
            stride_row,
            V,
            m_out,
            lo_out,
            target_mass_out,
            BLOCK_V=block_v,
            num_warps=8,
        )
    return logits


@libentry()
@triton.jit
def _top_p_tau_chunk_kernel(
    logits_ptr,
    p_ptr,
    stride_row,
    V,
    m_ptr,
    lo_ptr,
    tau_buf_ptr,
    BLOCK_V: tl.constexpr,
):
    row = ext.program_id(0)
    chunk = ext.program_id(1)
    n_chunks = tl.num_programs(1)

    p = tl.load(p_ptr + row).to(tl.float32)
    m = tl.load(m_ptr + row)
    if (p >= 1.0) or (m <= -1e30):
        tl.store(tau_buf_ptr + row * n_chunks + chunk, float("inf"))
        return

    lo = tl.load(lo_ptr + row)
    offs = chunk * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = offs < V
    x = tl.load(logits_ptr + row * stride_row + offs, mask=mask, other=-float("inf")).to(tl.float32)
    boundary_x = tl.where(mask & (x >= lo) & (x > -1e30), x, float("inf"))
    tl.store(tau_buf_ptr + row * n_chunks + chunk, tl.min(boundary_x, axis=0))


@libentry()
@triton.jit
def _top_p_tau_combine_kernel(
    tau_buf_ptr,
    n_chunks,
    tau_out_ptr,
    BLOCK_C: tl.constexpr,
):
    row = ext.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < n_chunks
    vals = tl.load(tau_buf_ptr + row * n_chunks + offs, mask=mask, other=float("inf"))
    tl.store(tau_out_ptr + row, tl.min(vals, axis=0))


@libentry()
@triton.jit
def _top_p_gt_eq_chunk_kernel(
    logits_ptr,
    p_ptr,
    stride_row,
    V,
    m_ptr,
    tau_ptr,
    gt_buf_ptr,
    eq_cnt_buf_ptr,
    BLOCK_V: tl.constexpr,
):
    row = ext.program_id(0)
    chunk = ext.program_id(1)
    n_chunks = tl.num_programs(1)

    p = tl.load(p_ptr + row).to(tl.float32)
    m = tl.load(m_ptr + row)
    if (p >= 1.0) or (m <= -1e30):
        tl.store(gt_buf_ptr + row * n_chunks + chunk, 0.0)
        tl.store(eq_cnt_buf_ptr + row * n_chunks + chunk, 0)
        return

    tau = tl.load(tau_ptr + row)
    offs = chunk * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = offs < V
    x = tl.load(logits_ptr + row * stride_row + offs, mask=mask, other=-float("inf")).to(tl.float32)
    valid = mask & (x > -1e30)
    gt_mass = tl.sum(tl.where(valid & (x > tau), tl.exp(x - m), 0.0), axis=0)
    eq_cnt = tl.sum((valid & (x == tau)).to(tl.int32), axis=0)

    idx = row * n_chunks + chunk
    tl.store(gt_buf_ptr + idx, gt_mass)
    tl.store(eq_cnt_buf_ptr + idx, eq_cnt)


@libentry()
@triton.jit
def _top_p_gt_eq_combine_kernel(
    p_ptr,
    m_ptr,
    tau_ptr,
    target_mass_ptr,
    gt_buf_ptr,
    eq_cnt_buf_ptr,
    n_chunks,
    eq_prefix_buf_ptr,
    keep_eq_total_ptr,
    tau_out_ptr,
    BLOCK_C: tl.constexpr,
):
    row = ext.program_id(0)
    p = tl.load(p_ptr + row).to(tl.float32)
    m = tl.load(m_ptr + row)
    tau = tl.load(tau_ptr + row)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < n_chunks
    base = row * n_chunks

    if (p >= 1.0) or (m <= -1e30):
        tl.store(eq_prefix_buf_ptr + base + offs, tl.zeros([BLOCK_C], dtype=tl.int32), mask=mask)
        tl.store(keep_eq_total_ptr + row, 0)
        tl.store(tau_out_ptr + row, tau)
        return

    mass_gt = tl.sum(tl.load(gt_buf_ptr + base + offs, mask=mask, other=0.0), axis=0)
    eq_cnts = tl.load(eq_cnt_buf_ptr + base + offs, mask=mask, other=0)
    # Exclusive prefix sum of eq_cnts across chunks
    eq_incl = tl.cumsum(eq_cnts, axis=0)
    eq_excl = eq_incl - eq_cnts
    tl.store(eq_prefix_buf_ptr + base + offs, eq_excl, mask=mask)

    target_mass = tl.load(target_mass_ptr + row)
    rem = tl.maximum(target_mass - mass_gt, 0.0)
    w_eq = tl.exp(tau - m)
    keep_eq_total = tl.maximum(tl.ceil(rem / tl.maximum(w_eq, 1e-38)).to(tl.int32), 0)
    if p <= 0.0:
        tau = m
        keep_eq_total = 1

    tl.store(keep_eq_total_ptr + row, keep_eq_total)
    tl.store(tau_out_ptr + row, tau)


@libentry()
@triton.jit
def _top_p_gumbel_chunk_kernel(
    logits_ptr,
    p_ptr,
    stride_row,
    V,
    m_ptr,
    tau_ptr,
    eq_prefix_buf_ptr,
    keep_eq_total_ptr,
    seed_ptr,
    chunk_max_g_ptr,
    chunk_max_id_ptr,
    BLOCK_V: tl.constexpr,
):
    row = ext.program_id(0)
    chunk = ext.program_id(1)
    n_chunks = tl.num_programs(1)

    p = tl.load(p_ptr + row).to(tl.float32)
    m = tl.load(m_ptr + row)
    seed = tl.load(seed_ptr).to(tl.uint32)

    offs = chunk * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = offs < V
    x = tl.load(logits_ptr + row * stride_row + offs, mask=mask, other=-float("inf")).to(tl.float32)

    if p >= 1.0:
        # Still compute m_safe for p>=1.0? No, if p>=1.0 m wasn't computed; use x directly.
        pass_keep = mask & (x > -1e30)
        m_ref = 0.0
    else:
        if m <= -1e30:
            tl.store(chunk_max_g_ptr + row * n_chunks + chunk, -float("inf"))
            tl.store(chunk_max_id_ptr + row * n_chunks + chunk, 0)
            return
        tau = tl.load(tau_ptr + row)
        eq_off = tl.load(eq_prefix_buf_ptr + row * n_chunks + chunk)
        keep_eq_total = tl.load(keep_eq_total_ptr + row)

        is_gt = mask & (x > tau)
        is_eq = mask & (x == tau) & (x > -1e30)
        eq_rank = eq_off + tl.cumsum(is_eq.to(tl.int32), axis=0)
        pass_keep = is_gt | (is_eq & (eq_rank <= keep_eq_total))
        m_ref = m

    # Deterministic Philox per-(row, token_id) independent of chunking
    u = tl.rand(seed, row * V + offs)
    u = tl.minimum(tl.maximum(u, 1e-7), 1.0 - 1e-7)
    gumbel = -tl.log(-tl.log(u))
    score = tl.where(pass_keep, (x - m_ref) + gumbel, -float("inf"))

    # tl.argmax returns lowest index on tie
    best_g = tl.max(score, axis=0)
    local_idx = tl.argmax(score, axis=0)
    global_id = chunk * BLOCK_V + local_idx

    idx = row * n_chunks + chunk
    tl.store(chunk_max_g_ptr + idx, best_g)
    tl.store(chunk_max_id_ptr + idx, global_id)


@libentry()
@triton.jit
def _top_p_gumbel_combine_kernel(
    chunk_max_g_ptr,
    chunk_max_id_ptr,
    n_chunks,
    out_token_ids_ptr,
    BLOCK_C: tl.constexpr,
):
    row = ext.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < n_chunks
    base = row * n_chunks

    g_vals = tl.load(chunk_max_g_ptr + base + offs, mask=mask, other=-float("inf"))
    id_vals = tl.load(chunk_max_id_ptr + base + offs, mask=mask, other=0)

    # tl.argmax picks the lowest chunk index on exact ties -> deterministic
    best_c = tl.argmax(g_vals, axis=0)
    # Extract id_vals[best_c]
    best_id = tl.sum(tl.where(offs == best_c, id_vals, 0), axis=0)
    tl.store(out_token_ids_ptr + row, best_id.to(tl.int64))


def top_p_sample_fused(
    logits: torch.Tensor,
    p: torch.Tensor,
    block_v: int = 4096,
    num_iters: int = 12,
) -> torch.Tensor:
    """Fused sort-free top-p filtering + Gumbel-Max sampling without [B, V] mask writeback.

    Assumes logits are already temperature-scaled (as in vLLM TopKTopPSampler).
    Returns 1D int64 tensor of sampled token IDs with shape (B,).
    """
    logger.debug("GEMS TOP_P_SAMPLE_FUSED")
    assert logits.ndim == 2, f"Expected 2D logits, got {logits.shape}"
    B, V = logits.shape
    if p.ndim == 0:
        p = p.expand(B)
    assert p.shape == (B,), f"Expected p shape ({B},), got {p.shape}"
    p = p.contiguous()

    n_chunks = triton.cdiv(V, block_v)
    BLOCK_C = triton.next_power_of_2(n_chunks)
    dev = logits.device
    stride_row = logits.stride(0)

    max_buf = torch.empty((B, n_chunks), dtype=torch.float32, device=dev)
    min_buf = torch.empty((B, n_chunks), dtype=torch.float32, device=dev)
    sumexp_buf = torch.empty((B, n_chunks), dtype=torch.float32, device=dev)
    m_out = torch.empty((B,), dtype=torch.float32, device=dev)
    lo_out = torch.empty((B,), dtype=torch.float32, device=dev)
    hi_out = torch.empty((B,), dtype=torch.float32, device=dev)
    target_mass_out = torch.empty((B,), dtype=torch.float32, device=dev)
    mass_buf = torch.empty((B, 3, n_chunks), dtype=torch.float32, device=dev)

    tau_buf = torch.empty((B, n_chunks), dtype=torch.float32, device=dev)
    tau_out = torch.empty((B,), dtype=torch.float32, device=dev)
    gt_buf = torch.empty((B, n_chunks), dtype=torch.float32, device=dev)
    eq_cnt_buf = torch.empty((B, n_chunks), dtype=torch.int32, device=dev)
    eq_prefix_buf = torch.empty((B, n_chunks), dtype=torch.int32, device=dev)
    keep_eq_total = torch.empty((B,), dtype=torch.int32, device=dev)
    chunk_max_g = torch.empty((B, n_chunks), dtype=torch.float32, device=dev)
    chunk_max_id = torch.empty((B, n_chunks), dtype=torch.int32, device=dev)
    out_token_ids = torch.empty((B,), dtype=torch.int64, device=dev)
    seed_t = torch.randint(0, 2**31 - 1, (1,), dtype=torch.int64, device=dev)

    with torch_device_fn.device(dev):
        _top_p_stats_chunk_kernel[(B, n_chunks)](
            logits, p, stride_row, V, max_buf, min_buf, sumexp_buf,
            BLOCK_V=block_v, num_warps=4,
        )
        _top_p_stats_combine_kernel[(B,)](
            p, max_buf, min_buf, sumexp_buf, n_chunks,
            m_out, lo_out, hi_out, target_mass_out,
            BLOCK_C=BLOCK_C, num_warps=4,
        )
        for _ in range(num_iters):
            _top_p_mass3_chunk_kernel[(B, n_chunks)](
                logits, p, stride_row, V, m_out, lo_out, hi_out, mass_buf,
                BLOCK_V=block_v, num_warps=4,
            )
            _top_p_quad_combine_kernel[(B,)](
                p, m_out, mass_buf, n_chunks, target_mass_out, lo_out, hi_out,
                BLOCK_C=BLOCK_C, num_warps=4,
            )
        _top_p_tau_chunk_kernel[(B, n_chunks)](
            logits, p, stride_row, V, m_out, lo_out, tau_buf,
            BLOCK_V=block_v, num_warps=4,
        )
        _top_p_tau_combine_kernel[(B,)](
            tau_buf, n_chunks, tau_out, BLOCK_C=BLOCK_C, num_warps=4,
        )
        _top_p_gt_eq_chunk_kernel[(B, n_chunks)](
            logits, p, stride_row, V, m_out, tau_out, gt_buf, eq_cnt_buf,
            BLOCK_V=block_v, num_warps=4,
        )
        _top_p_gt_eq_combine_kernel[(B,)](
            p, m_out, tau_out, target_mass_out, gt_buf, eq_cnt_buf, n_chunks,
            eq_prefix_buf, keep_eq_total, tau_out,
            BLOCK_C=BLOCK_C, num_warps=4,
        )
        _top_p_gumbel_chunk_kernel[(B, n_chunks)](
            logits, p, stride_row, V, m_out, tau_out, eq_prefix_buf, keep_eq_total,
            seed_t, chunk_max_g, chunk_max_id,
            BLOCK_V=block_v, num_warps=4,
        )
        _top_p_gumbel_combine_kernel[(B,)](
            chunk_max_g, chunk_max_id, n_chunks, out_token_ids,
            BLOCK_C=BLOCK_C, num_warps=4,
        )
    return out_token_ids
