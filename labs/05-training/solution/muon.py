"""Muon: momentum SGD whose update is orthogonalised before it is applied.

For a weight matrix W with gradient G, Muon keeps a momentum buffer M like SGD does,
then replaces the update with the nearest semi-orthogonal matrix: if M = U S V^T,
the step is in the direction U V^T. Every direction in the update then gets the same
size, so directions with small gradients aren't drowned out by a few large ones.

Computing U V^T with an SVD is slow on a GPU, so Muon uses a few Newton-Schulz
iterations instead, which need only matrix products. This follows Keller Jordan's
reference implementation (https://github.com/KellerJordan/Muon, muon.py); a test
checks that this version takes exactly the same steps.

Muon is meant for the hidden weight matrices only. Embeddings, the output head and
1D parameters such as norm gains stay on AdamW (see `split_params`).
"""

from __future__ import annotations

import torch
from torch import nn


def newton_schulz(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximately orthogonalise G: return something close to U V^T, where G = U S V^T.

    The quintic iteration X <- aX + b(XX^T)X + c(XX^T)^2 X pushes every singular value
    of X towards 1. Its coefficients (3.4445, -4.7750, 2.0315) are tuned to move small
    singular values up fast, at the cost of not landing exactly on 1: for a random
    384 x 1536 matrix, five steps leave them between about 0.7 and 1.15, and a value
    that starts very close to 0 stays small. The reference reports that this works
    as well as an exact U V^T. Scale X first so its spectral norm is at most 1 (the
    Frobenius norm is an upper bound), and work with the wide orientation so X X^T is
    the smaller square matrix. Runs in bfloat16, as the reference does.

    The test compares the result with the reference bit for bit, and in bfloat16 the
    order of operations changes the rounding. To match it, add 1e-7 to the norm
    before dividing, and write each step as A = X X^T, then X = a X + (b A + c A A) X.
    """
    # BEGIN SOLUTION
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    tall = G.size(-2) > G.size(-1)
    if tall:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return X.mT if tall else X
    # END SOLUTION


class Muon(torch.optim.Optimizer):
    """Muon for 2D weight matrices.

    lr is in units of spectral norm per step: each update U V^T has spectral norm about
    1 before it is scaled by lr. momentum is the SGD momentum, with Nesterov's variant
    by default. For a matrix with more rows than columns the update is scaled up by
    sqrt(rows / cols), as in the reference.
    """

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
    ):
        params = list(params)
        if any(p.ndim != 2 for p in params):
            raise ValueError("Muon takes only 2D weight matrices; put the rest on AdamW")
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """One update of every matrix that has a gradient.

        momentum <- beta * momentum + (1 - beta) * grad
        direction <- grad + beta * (momentum - grad) with Nesterov, else momentum
        update <- newton_schulz(direction) * max(1, rows / cols) ** 0.5
        W <- W * (1 - lr * weight_decay) - lr * update

        The test compares with the reference bit for bit, so compute it the same way:
        the first two lines are torch.lerp (buf.lerp_(grad, 1 - beta) and
        grad.lerp(buf, beta)), which rounds differently from the formulas written
        out; scale the update while it is still bfloat16; then decay W and add the
        update in two separate in-place steps.
        """
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["momentum"] = torch.zeros_like(p)
                # BEGIN SOLUTION
                beta, lr = group["momentum"], group["lr"]
                buf = state["momentum"]
                buf.lerp_(p.grad, 1 - beta)
                direction = p.grad.lerp(buf, beta) if group["nesterov"] else buf
                update = newton_schulz(direction, group["ns_steps"])  # bfloat16
                update *= max(1, p.size(-2) / p.size(-1)) ** 0.5
                p.mul_(1 - lr * group["weight_decay"])
                p.add_(update, alpha=-lr)
                # END SOLUTION
        return loss


def split_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Split a GPT's parameters into (hidden matrices for Muon, the rest for AdamW).

    Hidden matrices are the 2D weights inside the transformer blocks. The token and
    position embeddings, the output head and every 1D parameter (the norm gains) go
    to AdamW: an embedding row is a lookup, not a linear map, and the head maps to
    vocabulary scores, so orthogonalising their updates doesn't fit them.
    """
    # BEGIN SOLUTION
    hidden, rest = [], []
    for name, p in model.named_parameters():
        if name.startswith("blocks.") and p.ndim == 2:
            hidden.append(p)
        else:
            rest.append(p)
    return hidden, rest
    # END SOLUTION
