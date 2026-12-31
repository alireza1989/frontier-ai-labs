"""Residual add followed by RMSNorm, the pattern between every pair of blocks in Qwen3 (step 7).

In the layer, the attention output is added to the residual stream, and the sum is then
normalised before the MLP:

    residual = x + residual
    out = rms_norm(residual) * weight

Both results are needed: `out` feeds the MLP and `residual` is carried on to the next add.
Unfused, PyTorch runs this as several kernels (an add, then the norm's square, mean, rsqrt,
multiplies and casts), each reading and writing the whole tensor. Fused, one kernel reads x,
residual and weight once and writes out and the new residual once. Serving engines fuse it
(vLLM calls it fused_add_rms_norm).

The fused kernels write the new residual to a new tensor instead of over the old one, so
the same inputs can be timed many times.
"""

from __future__ import annotations

import torch

EPS = 1e-6  # Qwen3-8B's rms_norm_eps


def add_rmsnorm_eager(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = EPS
) -> tuple[torch.Tensor, torch.Tensor]:
    """The reference: (rms_norm(x + residual) * weight, x + residual), as Qwen3 computes it.

    x and residual are (rows, hidden) bf16; weight is (hidden,). The add is in bf16 (the sum
    is rounded to bf16, as in the model), the norm in float32, and the normalised value is
    rounded to bf16 before the weight multiplies it.
    """
    # BEGIN SOLUTION
    new_residual = x + residual
    xf = new_residual.float()
    variance = xf.pow(2).mean(-1, keepdim=True)
    out = weight * (xf * torch.rsqrt(variance + eps)).to(x.dtype)
    return out, new_residual
    # END SOLUTION


def min_bytes(rows: int, hidden: int, bytes_per_number: int = 2) -> int:
    """The least memory traffic: read x and residual, write out and the new residual (four
    rows x hidden arrays), and read the weight once."""
    # BEGIN SOLUTION
    return bytes_per_number * (4 * rows * hidden + hidden)
    # END SOLUTION


def compiled(eps: float = EPS):
    """add_rmsnorm_eager through torch.compile, for fixed shapes (one compile per shape).

    torch.compile's default backend (Inductor) writes a Triton kernel for this function;
    it can fuse the add and the norm by itself, which is why the brief says not to be
    surprised if it comes close to the hand-written kernels.
    """
    return torch.compile(lambda x, r, w: add_rmsnorm_eager(x, r, w, eps), dynamic=False)


def make_inputs(rows: int, hidden: int, device, seed: int = 0):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(rows, hidden, generator=g, device=device, dtype=torch.bfloat16)
    residual = torch.randn(rows, hidden, generator=g, device=device, dtype=torch.bfloat16)
    weight = 1.0 + 0.1 * torch.randn(hidden, generator=g, device=device, dtype=torch.bfloat16)
    return x, residual, weight
