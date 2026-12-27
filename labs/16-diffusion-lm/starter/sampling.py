# Same as solution/sampling.py: nothing to write in this file.
"""Generating text from each twin: left to right with a cache (AR), or by revealing hidden
tokens over a number of steps (diffusion), for whole sequences or just a gap in the middle.

Sampling from a model's probabilities is done on the CPU in float64. MPS has no float64,
and Zheng et al. (2024, https://arxiv.org/abs/2409.02908) showed that sampling masked diffusion
in float32 lowers the diversity of the text (and so flatters its perplexity), because
rounding changes which token the Gumbel noise picks. I use the same float64 sampler for both twins.
"""

from __future__ import annotations

import time

import torch

from flab import sync

from . import data, diffusion
from .model import Transformer


def draw(
    logits: torch.Tensor, generator: torch.Generator, temperature: float = 1.0
) -> torch.Tensor:
    """One token per row of `logits` (..., vocab), sampled in float64 on the CPU."""
    p = torch.softmax(logits.detach().float().cpu().to(torch.float64) / temperature, dim=-1)
    flat = torch.multinomial(p.reshape(-1, p.shape[-1]), 1, generator=generator)
    return flat.reshape(p.shape[:-1])


def limit_vocab(logits: torch.Tensor) -> torch.Tensor:
    """No sampling of the reserved name ids (they are untrained in steps 1 to 3)."""
    logits = logits.clone()
    logits[..., data.BPE_VOCAB :] = float("-inf")
    return logits


class Clock:
    """Adds up the seconds spent inside the model's forward passes (with the device synced),
    to tell them apart from the time spent sampling on the CPU."""

    def __init__(self, device: str):
        self.device, self.seconds = device, 0.0

    def run(self, fn, *args, **kwargs):
        sync(self.device)
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        sync(self.device)
        self.seconds += time.perf_counter() - t0
        return out


@torch.no_grad()
def ar_sample(
    model: Transformer,
    prompt: torch.Tensor,
    length: int,
    generator: torch.Generator,
    clock: Clock | None = None,
) -> torch.Tensor:
    """Continue `prompt` (batch, p) to `length` tokens in all, one token at a time, with a
    key/value cache. Returns (batch, length)."""
    device = prompt.device
    caches: list[dict] = [{} for _ in model.blocks]
    out = prompt
    run = clock.run if clock else (lambda fn, *a, **k: fn(*a, **k))
    logits = run(model, prompt, causal=True, caches=caches, start=0)[:, -1]
    while out.shape[1] < length:
        nxt = draw(limit_vocab(logits), generator).to(device)[:, None]
        out = torch.cat([out, nxt], dim=1)
        if out.shape[1] == length:
            break
        logits = run(model, nxt, causal=True, caches=caches, start=out.shape[1] - 1)[:, -1]
    return out


@torch.no_grad()
def diffusion_sample(
    model: Transformer,
    start: torch.Tensor,
    steps: int,
    generator: torch.Generator,
    clock: Clock | None = None,
) -> torch.Tensor:
    """Fill every MASK in `start` (batch, time) by `steps` reverse steps from t = 1 to t = 0.
    Tokens that are not MASK stay as they are, so a gap with a known prefix and suffix is
    filled by passing a sequence with MASK in the gap. Costs `steps` forward passes."""
    device = start.device
    xt = start.clone()
    for k in range(steps):
        t, s = 1 - k / steps, 1 - (k + 1) / steps
        run = clock.run if clock else (lambda fn, *a, **k: fn(*a, **k))
        logits = run(model, xt, causal=False)
        hidden = xt == data.MASK
        # sample only where a token is still hidden: the rest of the proposal is never used
        proposal = xt.clone()
        proposal[hidden] = draw(limit_vocab(diffusion.mask_logits(logits[hidden])), generator).to(
            device
        )
        uniform = torch.rand(xt.shape, generator=generator).to(device)
        xt = diffusion.unmask_step(xt, proposal, t, s, uniform)
    return xt


def start_masked(batch: int, length: int, device: str) -> torch.Tensor:
    """A batch of sequences that are BOS followed by MASK everywhere."""
    x = torch.full((batch, length), data.MASK, dtype=torch.long, device=device)
    x[:, 0] = data.BOS
    return x
