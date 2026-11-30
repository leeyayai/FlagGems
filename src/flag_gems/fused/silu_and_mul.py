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

from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def silu_and_mul_kernel(x, y):
    x_fp32 = x.to(tl.float32)
    x_silu = tl.fdiv(x_fp32, (1.0 + tl.exp(-x_fp32)))
    return x_silu * y


@pointwise_dynamic(
    promotion_methods=[(0, 1, 2, "DEFAULT"), (0, 1, 2, "DEFAULT")], num_outputs=2
)
@triton.jit
def silu_and_mul_grad_kernel(x, y, dgrad):
    x_fp32 = x.to(tl.float32)
    sig = 1 / (1 + tl.exp(-x_fp32))
    x_silu = x_fp32 * sig
    d_x_silu = sig * (1 + x_fp32 * (1 - sig))
    dx = d_x_silu * dgrad * y
    dy = dgrad * x_silu
    return dx, dy


class SiluAndMul(torch.autograd.Function):
    """
    Training-capable path: builds an autograd graph via ctx.save_for_backward,
    so A and B stay referenced for backward(). Takes two already-split tensors.
    Use silu_and_mul_fused(x) below for inference instead -- it skips all of
    this bookkeeping.
    """

    @staticmethod
    def forward(ctx, A, B):
        ctx.save_for_backward(A, B)
        logger.debug("GEMS SILU AND MUL FORWARD")
        return silu_and_mul_kernel(A, B)

    def backward(ctx, grad_output):
        A, B = ctx.saved_tensors
        logger.debug("GEMS SILU AND MUL BACKWARD")
        grad_A, grad_B = silu_and_mul_grad_kernel(A, B, grad_output)
        return grad_A, grad_B


def silu_and_mul(A, B):
    return SiluAndMul.apply(A, B)


def silu_and_mul_out(A, B, out):
    logger.debug("GEMS SILU AND MUL OUT")
    silu_and_mul_kernel(A, B, out0=out)
    return out


# --------------------------------------------------------------------------
# Inference-only fused path.
#
# The two problems this replaces:
#   1. Python-level `x1, x2 = x[..., :d], x[..., d:]` before calling a
#      2-input kernel: that's an extra slice + two separately-strided base
#      pointers. The kernel below reads gate/up directly out of the single
#      contiguous [..., 2*d] gate_up_proj output in one launch instead.
#   2. torch.autograd.Function / ctx.save_for_backward: unnecessary for
#      decode/serving, where no backward pass happens. This path is a plain
#      function, so no graph is built and no extra tensor references are
#      kept alive.
# --------------------------------------------------------------------------


@triton.jit
def _fused_silu_and_mul_kernel(
    x_ptr,
    out_ptr,
    stride_x_row,
    stride_out_row,
    d,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    offs = col_block * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < d

    row_x_ptr = x_ptr + row * stride_x_row
    # gate = first d elements of the row, up = next d elements -- both read
    # straight out of the fused gate_up_proj output, no separate tensors.
    gate = tl.load(row_x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(row_x_ptr + d + offs, mask=mask, other=0.0).to(tl.float32)

    silu = gate / (1.0 + tl.exp(-gate))
    result = silu * up

    row_out_ptr = out_ptr + row * stride_out_row
    tl.store(row_out_ptr + offs, result.to(out_ptr.dtype.element_ty), mask=mask)


def silu_and_mul_fused(x: torch.Tensor, block_d: int = 1024) -> torch.Tensor:
    """
    Inference-only silu(gate) * up on the un-split gate_up_proj output.

    Args:
        x: tensor of shape [..., 2*d], contiguous in the last dimension
           (the direct output of a fused gate_up linear layer).
        block_d: Triton block size along d. Tune per hardware; prefer a
           value that divides d evenly for coalesced, vectorized access.

    Returns:
        tensor of shape [..., d]
    """
    logger.debug("GEMS FUSED SILU AND MUL FORWARD (inference-only)")
    assert x.shape[-1] % 2 == 0, "last dim of x must be even (gate/up concatenated)"
    d = x.shape[-1] // 2

    x_flat = x.reshape(-1, 2 * d)
    assert x_flat.is_contiguous(), "x must be contiguous along the last dimension"

    num_rows = x_flat.shape[0]
    out = torch.empty((num_rows, d), dtype=x.dtype, device=x.device)

    grid = (num_rows, triton.cdiv(d, block_d))
    _fused_silu_and_mul_kernel[grid](
        x_flat,
        out,
        x_flat.stride(0),
        out.stride(0),
        d,
        BLOCK_D=block_d,
    )

    return out.reshape(*x.shape[:-1], d)