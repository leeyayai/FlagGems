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

    # Pass 1: compute max logit (m), min finite logit (min_x), and sum_exp (z)
    m = -float("inf")
    min_x = float("inf")
    for start in range(0, V, BLOCK_V):
        offs = start + tl.arange(0, BLOCK_V)
        mask = offs < V
        x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
        m = tl.maximum(m, tl.max(x, axis=0))
        valid_x = tl.where(mask & (x > -1e30), x, float("inf"))
        min_x = tl.minimum(min_x, tl.min(valid_x, axis=0))

    if m == -float("inf"):
        return

    z = 0.0
    for start in range(0, V, BLOCK_V):
        offs = start + tl.arange(0, BLOCK_V)
        mask = offs < V
        x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
        z += tl.sum(tl.where(mask & (x > -1e30), tl.exp(x - m), 0.0), axis=0)

    target_mass = p * z

    # Pass 2: binary search for probability mass boundary threshold tau in [min_x, m]
    lo = min_x
    hi = m
    for _ in range(NUM_ITERS):
        mid = 0.5 * (lo + hi)
        mass = 0.0
        for start in range(0, V, BLOCK_V):
            offs = start + tl.arange(0, BLOCK_V)
            mask = offs < V
            x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
            cond = mask & (x >= mid) & (x > -1e30)
            mass += tl.sum(tl.where(cond, tl.exp(x - m), 0.0), axis=0)
        if mass >= target_mass:
            lo = mid
        else:
            hi = mid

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
    num_iters: int = 24,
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
