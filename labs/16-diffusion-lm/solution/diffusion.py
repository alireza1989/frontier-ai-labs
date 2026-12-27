"""Masked diffusion (the "absorbing state" kind that MDLM and LLaDA use) on token sequences.

The forward process hides tokens. At time t in (0, 1], each token is independently replaced by
MASK with probability t, so t = 1 is all MASK and t near 0 is the clean text. The model reads
the partly hidden sequence and predicts the original token at every hidden position. Position 0
holds BOS and is never hidden, so it is an anchor for the sequence.

With this "linear" schedule the training loss that bounds the negative log-likelihood is

    (1 / t) * (sum over hidden positions of the cross-entropy of the original token)

averaged over t drawn uniformly (Sahoo et al., 2024, MDLM, "simple" form of the bound).
The 1/t is what makes it a bound and not just a masked-language-model loss.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .data import BPE_VOCAB, MASK


def sample_times(batch: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """One time per sequence in (0, 1]. They are evenly spread (one uniform draw shifted by
    i / batch), which gives the same average as independent draws with less noise."""
    u = torch.rand(1, generator=generator)
    t = (u + torch.arange(batch) / batch) % 1.0
    return t.clamp_min(1e-3)


def forward_mask(
    x: torch.Tensor, t: torch.Tensor, generator: torch.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hide tokens of `x` (batch, time) at times `t` (batch,). Returns the sequence with MASK
    in the hidden places, and a bool tensor that is True at the hidden places. Position 0 is
    never hidden."""
    # BEGIN SOLUTION
    u = torch.rand(x.shape, generator=generator)
    hidden = u < t[:, None]
    hidden[:, 0] = False
    return torch.where(hidden, torch.full_like(x, MASK), x), hidden
    # END SOLUTION


def mask_logits(logits: torch.Tensor, keep_reserved: bool = False) -> torch.Tensor:
    """The model may not predict MASK, so that logit becomes -inf. It may not predict the
    reserved name ids either, except in step 4, where they are the answers (`keep_reserved`)."""
    logits = logits.clone()
    logits[..., MASK] = float("-inf")
    if not keep_reserved:
        logits[..., BPE_VOCAB:] = float("-inf")
    return logits


def diffusion_loss(
    logits: torch.Tensor, x: torch.Tensor, hidden: torch.Tensor, t: torch.Tensor
) -> torch.Tensor:
    """The bound above, per token: the sum over hidden positions of (1/t) * cross-entropy,
    divided by the number of sequences times the number of positions that can be hidden
    (all but position 0). `logits` is (batch, time, vocab); `x` the original tokens."""
    # BEGIN SOLUTION
    ce = F.cross_entropy(logits.transpose(1, 2), x, reduction="none")
    weighted = ce * hidden / t[:, None]
    return weighted.sum() / (x.shape[0] * (x.shape[1] - 1))
    # END SOLUTION


def unmask_step(
    xt: torch.Tensor,
    proposal: torch.Tensor,
    t: float,
    s: float,
    uniform: torch.Tensor,
) -> torch.Tensor:
    """One reverse step from time t to an earlier time s < t. A hidden token is revealed with
    probability (t - s) / t, and then it takes the value the model proposed; a revealed token
    is never hidden again. `proposal` holds a sampled token for every position, `uniform`
    one uniform draw per position."""
    # BEGIN SOLUTION
    hidden = xt == MASK
    reveal = hidden & (uniform < (t - s) / t)
    return torch.where(reveal, proposal, xt)
    # END SOLUTION


def ar_loss(logits: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Next-token cross-entropy per token for the autoregressive twin: position i predicts
    token i + 1, and position 0 (BOS) is only context, so 127 tokens count per sequence."""
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
