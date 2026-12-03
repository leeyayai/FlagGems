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
def _rej_round0_stats_chunk_kernel(
    logits_ptr,
    stride_row,
    V,
    max_buf_ptr,
    sumexp_buf_ptr,
    argmax_id_buf_ptr,
    BLOCK_V: tl.constexpr,
):
    row = ext.program_id(0)
    chunk = ext.program_id(1)
    n_chunks = tl.num_programs(1)

    offs = chunk * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = offs < V
    x = tl.load(logits_ptr + row * stride_row + offs, mask=mask, other=-float("inf")).to(tl.float32)

    valid = mask & (x > -1e30)
    has_valid = tl.max(valid.to(tl.int32), axis=0) > 0
    x_masked = tl.where(valid, x, -float("inf"))
    m_c = tl.where(has_valid, tl.max(x_masked, axis=0), -float("inf"))
    local_argmax = tl.argmax(x_masked, axis=0)
    sumexp_c = tl.sum(tl.where(valid, tl.exp(x - tl.where(has_valid, m_c, 0.0)), 0.0), axis=0)

    idx = row * n_chunks + chunk
    tl.store(max_buf_ptr + idx, m_c)
    tl.store(sumexp_buf_ptr + idx, sumexp_c)
    tl.store(argmax_id_buf_ptr + idx, (chunk * BLOCK_V + local_argmax).to(tl.int32))


@libentry()
@triton.jit
def _rej_round0_stats_combine_kernel(
    p_ptr,
    max_buf_ptr,
    sumexp_buf_ptr,
    argmax_id_buf_ptr,
    n_chunks,
    m0_out_ptr,
    target_mass0_ptr,
    top1_id_ptr,
    BLOCK_C: tl.constexpr,
):
    row = ext.program_id(0)
    p = tl.load(p_ptr + row).to(tl.float32)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < n_chunks
    base = row * n_chunks

    local_max = tl.load(max_buf_ptr + base + offs, mask=mask, other=-float("inf"))
    local_sumexp = tl.load(sumexp_buf_ptr + base + offs, mask=mask, other=0.0)
    local_ids = tl.load(argmax_id_buf_ptr + base + offs, mask=mask, other=0)

    m0 = tl.max(local_max, axis=0)
    best_c = tl.argmax(local_max, axis=0)
    top1_id = tl.sum(tl.where(offs == best_c, local_ids, 0), axis=0)

    m0_safe = tl.where(m0 > -1e30, m0, 0.0)
    valid_c = mask & (local_max > -1e30)
    z0 = tl.sum(tl.where(valid_c, local_sumexp * tl.exp(local_max - m0_safe), 0.0), axis=0)

    tl.store(m0_out_ptr + row, m0)
    tl.store(target_mass0_ptr + row, p * z0)
    tl.store(top1_id_ptr + row, top1_id.to(tl.int64))


@libentry()
@triton.jit
def _rej_pick_chunk_kernel(
    m_ptr,
    max_buf_ptr,
    sumexp_buf_ptr,
    n_chunks,
    rand_u_ptr,
    done_ptr,
    win_chunk_ptr,
    rem_u_ptr,
    BLOCK_C: tl.constexpr,
):
    row = ext.program_id(0)
    if tl.load(done_ptr + row) != 0:
        return

    m = tl.load(m_ptr + row)
    if m <= -1e30:
        tl.store(done_ptr + row, 1)
        tl.store(win_chunk_ptr + row, 0)
        tl.store(rem_u_ptr + row, 0.0)
        return

    offs = tl.arange(0, BLOCK_C)
    mask = offs < n_chunks
    base = row * n_chunks
    local_max = tl.load(max_buf_ptr + base + offs, mask=mask, other=-float("inf"))
    local_sumexp = tl.load(sumexp_buf_ptr + base + offs, mask=mask, other=0.0)

    valid_c = mask & (local_max > -1e30)
    chunk_mass = tl.where(valid_c, local_sumexp * tl.exp(local_max - m), 0.0)
    z = tl.sum(chunk_mass, axis=0)

    u = tl.load(rand_u_ptr + row)
    target_u = u * z

    incl = tl.cumsum(chunk_mass, axis=0)
    excl = incl - chunk_mass
    cand_hit = valid_c & (chunk_mass > 0.0) & (incl >= target_u)
    has_hit = tl.max(cand_hit.to(tl.int32), axis=0) > 0
    first_hit_c = tl.min(tl.where(cand_hit, offs, BLOCK_C), axis=0)
    last_valid_c = tl.max(tl.where(valid_c & (chunk_mass > 0.0), offs, 0), axis=0)
    win_c = tl.where(has_hit, first_hit_c, last_valid_c)

    win_excl = tl.sum(tl.where(offs == win_c, excl, 0.0), axis=0)
    rem_u = tl.maximum(target_u - win_excl, 0.0)

    tl.store(win_chunk_ptr + row, win_c.to(tl.int32))
    tl.store(rem_u_ptr + row, rem_u)


@libentry()
@triton.jit
def _rej_pick_token_kernel(
    logits_ptr,
    stride_row,
    V,
    m_ptr,
    lo_x_ptr,
    lo_id_ptr,
    use_lo_mask: tl.constexpr,
    win_chunk_ptr,
    rem_u_ptr,
    done_ptr,
    cand_id_ptr,
    cand_x_ptr,
    BLOCK_V: tl.constexpr,
):
    row = ext.program_id(0)
    if tl.load(done_ptr + row) != 0:
        return

    m = tl.load(m_ptr + row)
    lo_x = tl.load(lo_x_ptr + row)
    lo_id = tl.load(lo_id_ptr + row)
    win_c = tl.load(win_chunk_ptr + row)
    rem_u = tl.load(rem_u_ptr + row)

    offs = win_c * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = offs < V
    x = tl.load(logits_ptr + row * stride_row + offs, mask=mask, other=-float("inf")).to(tl.float32)

    if use_lo_mask:
        valid = mask & (x > -1e30) & ((x > lo_x) | ((x == lo_x) & (offs < lo_id)))
    else:
        valid = mask & (x > -1e30)

    w = tl.where(valid, tl.exp(x - m), 0.0)
    incl = tl.cumsum(w, axis=0)
    hit = valid & (incl >= rem_u)
    has_hit = tl.max(hit.to(tl.int32), axis=0) > 0
    local_offs = tl.arange(0, BLOCK_V)
    first_idx = tl.min(tl.where(hit, local_offs, BLOCK_V), axis=0)
    last_idx = tl.max(tl.where(valid, local_offs, 0), axis=0)
    chosen_local = tl.where(has_hit, first_idx, last_idx)

    chosen_x = tl.sum(tl.where(local_offs == chosen_local, x, 0.0), axis=0)
    chosen_id = win_c * BLOCK_V + chosen_local

    tl.store(cand_id_ptr + row, chosen_id.to(tl.int64))
    tl.store(cand_x_ptr + row, chosen_x)


@libentry()
@triton.jit
def _rej_verify_chunk_kernel(
    logits_ptr,
    stride_row,
    V,
    m_ptr,
    cand_x_ptr,
    cand_id_ptr,
    done_ptr,
    gt_buf_ptr,
    BLOCK_V: tl.constexpr,
):
    row = ext.program_id(0)
    if tl.load(done_ptr + row) != 0:
        return

    chunk = ext.program_id(1)
    n_chunks = tl.num_programs(1)
    m = tl.load(m_ptr + row)
    cand_x = tl.load(cand_x_ptr + row)
    cand_id = tl.load(cand_id_ptr + row)

    offs = chunk * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = offs < V
    x = tl.load(logits_ptr + row * stride_row + offs, mask=mask, other=-float("inf")).to(tl.float32)

    # Count mass strictly greater than cand_x, plus tied tokens appearing earlier in vocab order
    cond = mask & (x > -1e30) & ((x > cand_x) | ((x == cand_x) & (offs < cand_id)))
    gt_eq_before_mass = tl.sum(tl.where(cond, tl.exp(x - m), 0.0), axis=0)
    tl.store(gt_buf_ptr + row * n_chunks + chunk, gt_eq_before_mass)


@libentry()
@triton.jit
def _rej_verify_combine_kernel(
    p_ptr,
    m0_ptr,
    m_ptr,
    target_mass0_ptr,
    gt_buf_ptr,
    n_chunks,
    cand_id_ptr,
    cand_x_ptr,
    done_ptr,
    lo_x_ptr,
    lo_id_ptr,
    out_token_ids_ptr,
    BLOCK_C: tl.constexpr,
):
    row = ext.program_id(0)
    if tl.load(done_ptr + row) != 0:
        return

    p = tl.load(p_ptr + row).to(tl.float32)
    m0 = tl.load(m0_ptr + row)
    m = tl.load(m_ptr + row)
    target_mass0 = tl.load(target_mass0_ptr + row)
    # Rescale immutable original target_mass0 from m0-scale to current m-scale
    target_mass_r = target_mass0 * tl.exp(m0 - m)

    offs = tl.arange(0, BLOCK_C)
    mask = offs < n_chunks
    prefix_mass = tl.sum(tl.load(gt_buf_ptr + row * n_chunks + offs, mask=mask, other=0.0), axis=0)

    accept = (p >= 1.0) | (prefix_mass < target_mass_r) | ((p <= 0.0) & (prefix_mass <= 0.0))
    if accept:
        tl.store(done_ptr + row, 1)
        tl.store(out_token_ids_ptr + row, tl.load(cand_id_ptr + row))
    else:
        tl.store(lo_x_ptr + row, tl.load(cand_x_ptr + row))
        tl.store(lo_id_ptr + row, tl.load(cand_id_ptr + row))


@libentry()
@triton.jit
def _rej_masked_stats_chunk_kernel(
    logits_ptr,
    stride_row,
    V,
    lo_x_ptr,
    lo_id_ptr,
    done_ptr,
    max_buf_ptr,
    sumexp_buf_ptr,
    BLOCK_V: tl.constexpr,
):
    row = ext.program_id(0)
    if tl.load(done_ptr + row) != 0:
        return

    chunk = ext.program_id(1)
    n_chunks = tl.num_programs(1)
    lo_x = tl.load(lo_x_ptr + row)
    lo_id = tl.load(lo_id_ptr + row)

    offs = chunk * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = offs < V
    x = tl.load(logits_ptr + row * stride_row + offs, mask=mask, other=-float("inf")).to(tl.float32)

    valid = mask & (x > -1e30) & ((x > lo_x) | ((x == lo_x) & (offs < lo_id)))
    has_valid = tl.max(valid.to(tl.int32), axis=0) > 0
    m_c = tl.where(has_valid, tl.max(tl.where(valid, x, -float("inf")), axis=0), -float("inf"))
    sumexp_c = tl.sum(tl.where(valid, tl.exp(x - tl.where(has_valid, m_c, 0.0)), 0.0), axis=0)

    idx = row * n_chunks + chunk
    tl.store(max_buf_ptr + idx, m_c)
    tl.store(sumexp_buf_ptr + idx, sumexp_c)


@libentry()
@triton.jit
def _rej_masked_stats_combine_kernel(
    max_buf_ptr,
    n_chunks,
    done_ptr,
    m_out_ptr,
    BLOCK_C: tl.constexpr,
):
    row = ext.program_id(0)
    if tl.load(done_ptr + row) != 0:
        return

    offs = tl.arange(0, BLOCK_C)
    mask = offs < n_chunks
    local_max = tl.load(max_buf_ptr + row * n_chunks + offs, mask=mask, other=-float("inf"))
    tl.store(m_out_ptr + row, tl.max(local_max, axis=0))



@libentry()
@triton.jit
def _rej_exact_fallback_kernel(
    logits_ptr,
    p_ptr,
    stride_row,
    V,
    m0_ptr,
    target_mass0_ptr,
    rand_u_ptr,
    done_ptr,
    out_token_ids_ptr,
    BLOCK_V: tl.constexpr,
):
    row = ext.program_id(0)
    if tl.load(done_ptr + row) != 0:
        return

    p = tl.load(p_ptr + row).to(tl.float32)
    m0 = tl.load(m0_ptr + row)
    if m0 <= -1e30:
        tl.store(out_token_ids_ptr + row, 0)
        return

    row_ptr = logits_ptr + row * stride_row
    target_mass = tl.load(target_mass0_ptr + row)

    # Find min_x for search range [min_x, m0]
    min_x = float("inf")
    for start in range(0, V, BLOCK_V):
        offs = start + tl.arange(0, BLOCK_V)
        mask = offs < V
        x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
        valid_x = tl.where(mask & (x > -1e30), x, float("inf"))
        min_x = tl.minimum(min_x, tl.min(valid_x, axis=0))

    # 24-round binary search for exact boundary
    lo = min_x
    hi = m0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        mass = 0.0
        for start in range(0, V, BLOCK_V):
            offs = start + tl.arange(0, BLOCK_V)
            mask = offs < V
            x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
            cond = mask & (x >= mid) & (x > -1e30)
            mass += tl.sum(tl.where(cond, tl.exp(x - m0), 0.0), axis=0)
        lo = tl.where(mass >= target_mass, mid, lo)
        hi = tl.where(mass >= target_mass, hi, mid)

    tau = float("inf")
    for start in range(0, V, BLOCK_V):
        offs = start + tl.arange(0, BLOCK_V)
        mask = offs < V
        x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
        boundary_x = tl.where(mask & (x >= lo) & (x > -1e30), x, float("inf"))
        tau = tl.minimum(tau, tl.min(boundary_x, axis=0))

    mass_gt = 0.0
    eq_cnt = 0
    for start in range(0, V, BLOCK_V):
        offs = start + tl.arange(0, BLOCK_V)
        mask = offs < V
        x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
        valid = mask & (x > -1e30)
        mass_gt += tl.sum(tl.where(valid & (x > tau), tl.exp(x - m0), 0.0), axis=0)
        eq_cnt += tl.sum((valid & (x == tau)).to(tl.int32), axis=0)

    rem = tl.maximum(target_mass - mass_gt, 0.0)
    w_eq = tl.exp(tau - m0)
    keep_eq_total = tl.minimum(
        tl.maximum(tl.ceil(rem / tl.maximum(w_eq, 1e-38)).to(tl.int32), 0),
        eq_cnt,
    )
    tau = tl.where(p <= 0.0, m0, tau)
    keep_eq_total = tl.where(p <= 0.0, 1, keep_eq_total)

    kept_total_mass = tl.where(p <= 0.0, tl.exp(0.0), mass_gt + keep_eq_total.to(tl.float32) * w_eq)
    u = tl.load(rand_u_ptr + row)
    target_u = u * kept_total_mass

    # Walk once to sample exact token from kept set
    eq_seen = 0
    running_mass = 0.0
    chosen_id = 0
    found = 0
    for start in range(0, V, BLOCK_V):
        offs = start + tl.arange(0, BLOCK_V)
        mask = offs < V
        x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
        is_gt = mask & (x > tau)
        is_eq = mask & (x == tau) & (x > -1e30)
        eq_i32 = is_eq.to(tl.int32)
        eq_rank = eq_seen + tl.cumsum(eq_i32, axis=0)
        pass_keep = is_gt | (is_eq & (eq_rank <= keep_eq_total))
        eq_seen += tl.sum(eq_i32, axis=0)

        w = tl.where(pass_keep, tl.exp(x - m0), 0.0)
        blk_sum = tl.sum(w, axis=0)
        incl = running_mass + tl.cumsum(w, axis=0)
        hit = pass_keep & (incl >= target_u)
        has_hit = tl.max(hit.to(tl.int32), axis=0) > 0
        first_idx = tl.min(tl.where(hit, offs, V), axis=0)
        chosen_id = tl.where((found == 0) & has_hit, first_idx, chosen_id)
        found = tl.where((found == 0) & has_hit, 1, found)
        running_mass += blk_sum

    tl.store(out_token_ids_ptr + row, chosen_id.to(tl.int64))

def top_p_sample_rej_fused(
    logits: torch.Tensor,
    p: torch.Tensor,
    block_v: int = 4096,
    max_rounds: int = 4,
) -> torch.Tensor:
    """2-Pass Rejection Sampling for top-p without sorting, search, or [B, V] writeback.

    Uses immutable Round-0 target_mass0 (rescaled to local m_r) and (lo_x, lo_id) tie-breaking.
    Assumes logits are already temperature-scaled. Returns 1D int64 token IDs (B,).
    """
    logger.debug("GEMS TOP_P_SAMPLE_REJ_FUSED")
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
    sumexp_buf = torch.empty((B, n_chunks), dtype=torch.float32, device=dev)
    argmax_id_buf = torch.empty((B, n_chunks), dtype=torch.int32, device=dev)
    m0_out = torch.empty((B,), dtype=torch.float32, device=dev)
    m_out = torch.empty((B,), dtype=torch.float32, device=dev)
    target_mass0 = torch.empty((B,), dtype=torch.float32, device=dev)
    top1_ids = torch.empty((B,), dtype=torch.int64, device=dev)
    lo_x = torch.empty((B,), dtype=torch.float32, device=dev)
    lo_id = torch.empty((B,), dtype=torch.int64, device=dev)
    gt_buf = torch.empty((B, n_chunks), dtype=torch.float32, device=dev)

    done = torch.zeros((B,), dtype=torch.int32, device=dev)
    win_chunk = torch.empty((B,), dtype=torch.int32, device=dev)
    rem_u = torch.empty((B,), dtype=torch.float32, device=dev)
    cand_id = torch.empty((B,), dtype=torch.int64, device=dev)
    cand_x = torch.empty((B,), dtype=torch.float32, device=dev)
    out_token_ids = torch.zeros((B,), dtype=torch.int64, device=dev)

    rand_us = torch.rand((max_rounds + 1, B), dtype=torch.float32, device=dev).clamp_(0.0, 1.0 - 1e-6)

    with torch_device_fn.device(dev):
        # Round 0: full logits stats + pick + verify (2 passes!)
        _rej_round0_stats_chunk_kernel[(B, n_chunks)](
            logits, stride_row, V, max_buf, sumexp_buf, argmax_id_buf,
            BLOCK_V=block_v, num_warps=4,
        )
        _rej_round0_stats_combine_kernel[(B,)](
            p, max_buf, sumexp_buf, argmax_id_buf, n_chunks,
            m0_out, target_mass0, top1_ids, BLOCK_C=BLOCK_C, num_warps=4,
        )
        m_out.copy_(m0_out)
        _rej_pick_chunk_kernel[(B,)](
            m_out, max_buf, sumexp_buf, n_chunks, rand_us[0],
            done, win_chunk, rem_u, BLOCK_C=BLOCK_C, num_warps=4,
        )
        _rej_pick_token_kernel[(B,)](
            logits, stride_row, V, m_out, lo_x, lo_id, False,
            win_chunk, rem_u, done, cand_id, cand_x, BLOCK_V=block_v, num_warps=4,
        )
        _rej_verify_chunk_kernel[(B, n_chunks)](
            logits, stride_row, V, m_out, cand_x, cand_id, done, gt_buf,
            BLOCK_V=block_v, num_warps=4,
        )
        _rej_verify_combine_kernel[(B,)](
            p, m0_out, m_out, target_mass0, gt_buf, n_chunks,
            cand_id, cand_x, done, lo_x, lo_id, out_token_ids,
            BLOCK_C=BLOCK_C, num_warps=4,
        )

        # Fallback rounds for <5% rejected rows (95% of blocks exit at line 1)
        for r in range(1, max_rounds):
            _rej_masked_stats_chunk_kernel[(B, n_chunks)](
                logits, stride_row, V, lo_x, lo_id, done, max_buf, sumexp_buf,
                BLOCK_V=block_v, num_warps=4,
            )
            _rej_masked_stats_combine_kernel[(B,)](
                max_buf, n_chunks, done, m_out, BLOCK_C=BLOCK_C, num_warps=4,
            )
            _rej_pick_chunk_kernel[(B,)](
                m_out, max_buf, sumexp_buf, n_chunks, rand_us[r],
                done, win_chunk, rem_u, BLOCK_C=BLOCK_C, num_warps=4,
            )
            _rej_pick_token_kernel[(B,)](
                logits, stride_row, V, m_out, lo_x, lo_id, True,
                win_chunk, rem_u, done, cand_id, cand_x, BLOCK_V=block_v, num_warps=4,
            )
            _rej_verify_chunk_kernel[(B, n_chunks)](
                logits, stride_row, V, m_out, cand_x, cand_id, done, gt_buf,
                BLOCK_V=block_v, num_warps=4,
            )
            _rej_verify_combine_kernel[(B,)](
                p, m0_out, m_out, target_mass0, gt_buf, n_chunks,
                cand_id, cand_x, done, lo_x, lo_id, out_token_ids,
                BLOCK_C=BLOCK_C, num_warps=4,
            )

        # Exact unbiased fallback for any remaining done==0 rows (fast exit on done==1)
        _rej_exact_fallback_kernel[(B,)](
            logits, p, stride_row, V, m0_out, target_mass0, rand_us[max_rounds],
            done, out_token_ids, BLOCK_V=block_v, num_warps=8,
        )

    return out_token_ids
