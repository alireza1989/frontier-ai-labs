"""Fused residual add + RMSNorm in Triton (step 7).

One program handles one row. It loads the row of x and of residual once, writes their sum
(the new residual) once, reduces the sum's squares to 1/rms in registers, and writes the
normalised row times the weight once. The row (4,096 numbers for Qwen3-8B) fits in one
block, so nothing is read twice.

Triton has no macOS wheels, so this file imports only on Linux. The tests run it in
interpreter mode (TRITON_INTERPRET=1) on a CPU; step 7 compiles it for the GPU.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def add_rmsnorm_kernel(
    x_ptr, r_ptr, w_ptr, out_ptr, res_out_ptr, n_cols, row_stride, eps, BLOCK: tl.constexpr
):
    """Row `program_id(0)`: res_out = bf16(x + r); out = bf16(bf16(res_out / rms) * w).

    Do the arithmetic in float32 and round where add_rmsnorm_eager rounds: the sum before
    it is stored and normalised, and the normalised value before the weight multiplies it.
    Columns past n_cols (BLOCK is a power of two) are masked off.
    """
    # BEGIN SOLUTION
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    offsets = row * row_stride + cols
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    s = (x + r).to(tl.bfloat16)
    tl.store(res_out_ptr + offsets, s, mask=mask)
    s = s.to(tl.float32)
    variance = tl.sum(s * s, axis=0) / n_cols
    rstd = tl.rsqrt(variance + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    normed = (s * rstd).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + offsets, (normed * w).to(tl.bfloat16), mask=mask)
    # END SOLUTION


def add_rmsnorm_triton(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch one program per row. x and residual are contiguous (rows, hidden) bf16."""
    assert x.dtype == torch.bfloat16 and x.is_contiguous() and residual.is_contiguous()
    rows, hidden = x.shape
    out = torch.empty_like(x)
    new_residual = torch.empty_like(x)
    block = triton.next_power_of_2(hidden)
    # 8 warps (256 threads) for a 4,096-wide row: 16 numbers per thread.
    num_warps = 8 if block >= 4096 else 4
    add_rmsnorm_kernel[(rows,)](
        x,
        residual,
        weight,
        out,
        new_residual,
        hidden,
        x.stride(0),
        eps,
        BLOCK=block,
        num_warps=num_warps,
    )
    return out, new_residual
