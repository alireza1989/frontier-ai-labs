"""Fused residual add + RMSNorm in Helion (step 7).

Helion (https://github.com/pytorch/helion) writes kernels as PyTorch code inside a loop over
tiles: `for tile in hl.tile(rows)` says "split the rows into blocks; each block is one
program". Helion turns the loop body into a Triton kernel and picks block sizes, warps and
other settings by trying many and timing them (autotuning). Compare with addnorm_triton.py,
where all of that is written by hand.

Settings used (helion 1.6.5): autotune_effort="quick" keeps the search to a minute or two per
shape (the default "full" can take much longer); static_shapes is on by default, so each
new shape is tuned and compiled once. HELION_AUTOTUNE_RANDOM_SEED fixes the search's random
choices (read in helion/runtime/settings.py at v1.6.5,
https://github.com/pytorch/helion/blob/v1.6.5/helion/runtime/settings.py).

Helion needs Triton, so this file imports only on Linux.
"""

from __future__ import annotations

import os

os.environ.setdefault("HELION_AUTOTUNE_RANDOM_SEED", "0")

import helion  # noqa: E402
import helion.language as hl  # noqa: E402
import torch  # noqa: E402


@helion.kernel(autotune_effort="quick")
def add_rmsnorm_helion(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """(rms_norm(x + residual) * weight, x + residual) for (rows, hidden) bf16 inputs.

    Inside `for tile_m in hl.tile(rows)`, read whole rows (x[tile_m, :]), and round where
    add_rmsnorm_eager rounds: the sum to bf16 before storing and normalising it, and the
    normalised value to bf16 before multiplying by the weight.
    """
    rows, hidden = x.size()
    out = torch.empty_like(x)
    new_residual = torch.empty_like(x)
    # BEGIN SOLUTION
    for tile_m in hl.tile(rows):
        s = (x[tile_m, :].to(torch.float32) + residual[tile_m, :].to(torch.float32)).to(x.dtype)
        new_residual[tile_m, :] = s
        sf = s.to(torch.float32)
        rstd = torch.rsqrt(torch.mean(sf * sf, dim=-1) + eps)
        normed = (sf * rstd[:, None]).to(x.dtype).to(torch.float32)
        out[tile_m, :] = (normed * weight[:].to(torch.float32)).to(x.dtype)
    # END SOLUTION
    return out, new_residual
