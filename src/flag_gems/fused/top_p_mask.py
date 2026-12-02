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
def _top_p_mask_kernel(
    logits_ptr,
    p_ptr,
    stride_row,
    V,
    BLOCK_V: tl.constexpr,
    NUM_ITERS: tl.constexpr,
):
    row = ext.program_id(0)
    row_ptr = logits_ptr + row * stride_row

    p = tl.load(p_ptr + row).to(tl.float32)
    if p >= 1.0:
        return

    # Pass 1: 1-pass online max logit (m), min finite logit (min_x), and sum_exp (z)
    m = -float("inf")
    min_x = float("inf")
    z = 0.0
    for start in range(0, V, BLOCK_V):
        offs = start + tl.arange(0, BLOCK_V)
        mask = offs < V
        x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
        valid = mask & (x > -1e30)
        blk_max = tl.max(tl.where(valid, x, -float("inf")), axis=0)
        blk_min = tl.min(tl.where(valid, x, float("inf")), axis=0)
        m_new = tl.maximum(m, blk_max)
        scale = tl.where(m > -1e30, tl.exp(m - m_new), 0.0)
        blk_exp = tl.where(valid, tl.exp(x - m_new), 0.0)
        z = z * scale + tl.sum(blk_exp, axis=0)
        m = m_new
        min_x = tl.minimum(min_x, blk_min)

    if m == -float("inf"):
        return

    target_mass = p * z

    # Pass 2: fixed-round 7-pivot (8-ary) search in [min_x, m]
    # 8 fixed rounds = 8^8 = 2^24 resolution (matches 24-round binary search, 3x fewer scans)
    lo = min_x
    hi = m
    for _ in range(NUM_ITERS):
        step = (hi - lo) * 0.125
        t1 = lo + 1.0 * step
        t2 = lo + 2.0 * step
        t3 = lo + 3.0 * step
        t4 = lo + 4.0 * step
        t5 = lo + 5.0 * step
        t6 = lo + 6.0 * step
        t7 = lo + 7.0 * step

        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        s4 = 0.0
        s5 = 0.0
        s6 = 0.0
        s7 = 0.0
        for start in range(0, V, BLOCK_V):
            offs = start + tl.arange(0, BLOCK_V)
            mask = offs < V
            x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
            valid = mask & (x > -1e30)
            w = tl.where(valid, tl.exp(x - m), 0.0)
            s1 += tl.sum(tl.where(x >= t1, w, 0.0), axis=0)
            s2 += tl.sum(tl.where(x >= t2, w, 0.0), axis=0)
            s3 += tl.sum(tl.where(x >= t3, w, 0.0), axis=0)
            s4 += tl.sum(tl.where(x >= t4, w, 0.0), axis=0)
            s5 += tl.sum(tl.where(x >= t5, w, 0.0), axis=0)
            s6 += tl.sum(tl.where(x >= t6, w, 0.0), axis=0)
            s7 += tl.sum(tl.where(x >= t7, w, 0.0), axis=0)

        lo = tl.where(
            s7 >= target_mass, t7,
            tl.where(
                s6 >= target_mass, t6,
                tl.where(
                    s5 >= target_mass, t5,
                    tl.where(
                        s4 >= target_mass, t4,
                        tl.where(
                            s3 >= target_mass, t3,
                            tl.where(
                                s2 >= target_mass, t2,
                                tl.where(s1 >= target_mass, t1, lo),
                            ),
                        ),
                    ),
                ),
            ),
        )
        hi = tl.where(
            s7 >= target_mass, hi,
            tl.where(
                s6 >= target_mass, t7,
                tl.where(
                    s5 >= target_mass, t6,
                    tl.where(
                        s4 >= target_mass, t5,
                        tl.where(
                            s3 >= target_mass, t4,
                            tl.where(
                                s2 >= target_mass, t3,
                                tl.where(s1 >= target_mass, t2, t1),
                            ),
                        ),
                    ),
                ),
            ),
        )

    # Snap lo to actual smallest valid logit >= lo (bcc636d exact boundary alignment)
    tau = float("inf")
    for start in range(0, V, BLOCK_V):
        offs = start + tl.arange(0, BLOCK_V)
        mask = offs < V
        x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
        boundary_x = tl.where(mask & (x >= lo) & (x > -1e30), x, float("inf"))
        tau = tl.minimum(tau, tl.min(boundary_x, axis=0))

    # Pass 3: stable tie-breaking at boundary tau and in-place masking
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
    num_iters: int = 8,
) -> torch.Tensor:
    """In-place sort-free top-p masking on 2D logits [batch, vocab_size]."""
    logger.debug("GEMS TOP_P_MASK_")
    assert logits.ndim == 2, f"Expected 2D logits, got {logits.shape}"
    B, V = logits.shape
    if p.ndim == 0:
        p = p.expand(B)
    assert p.shape == (B,), f"Expected p shape ({B},), got {p.shape}"
    p = p.contiguous()

    with torch_device_fn.device(logits.device):
        _top_p_mask_kernel[(B,)](
            logits,
            p,
            logits.stride(0),
            V,
            BLOCK_V=block_v,
            NUM_ITERS=num_iters,
            num_warps=8,
        )
    return logits
