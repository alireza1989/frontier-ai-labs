"""Tier 1's sizes, compute and scaling-law fits (steps 6 and 7). No torch here, so the plan and
the fits run and are tested on any laptop.

The model sizes: five GPTs from 9 M to 54 M parameters for the fit, and one of 105 M (about
twice the largest) for step 7. The brief asks for 10 M to 150 M and a 300 M test model; at 20
tokens per parameter that is about 12 B tokens and, by my estimate, more than 30 hours on one
A100, so I scaled the sizes down (`./run.sh plan` prints the numbers).

Compute is C = 6 N D (N parameters, D training tokens), as the brief says. N counts every
parameter once, including the token embedding, which is also the output layer (they are tied),
so its matrix multiply is part of the 6 N.

The learning rate and batch size come from the fits in the DeepSeek LLM paper (section 3.1 of
https://arxiv.org/abs/2401.02954): eta = 0.3118 C^-0.125 and B = 0.2920 C^0.3271 tokens. Those
were fitted on DeepSeek's own models, data and schedule, from 1e17 to 2e19 FLOPs, so step 6
checks them with a small sweep of multipliers on two sizes before it trusts them.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

SMALL = os.environ.get("FLAB_SMALL") == "1"

VOCAB = 2048 if SMALL else 16384  # the byte-level BPE that corpus.py trains
BLOCK = 128 if SMALL else 512  # tokens of context
# Chinchilla's 20 tokens per parameter. FLAB_SMALL=1 uses 2, only to check that the code runs.
TOKENS_PER_PARAM = 2 if SMALL else 20
LR_MULTIPLIERS = (0.5, 1.0, 2.0)  # step 6's sweep, times the DeepSeek learning rate


@dataclass(frozen=True)
class Size:
    name: str
    n_layer: int
    n_embd: int
    n_head: int
    micro_batch: int  # sequences per forward pass; the rest of a batch is gradient accumulation


# Head size 64 throughout. micro_batch keeps the largest model inside 40 GB.
LADDER = [
    Size("A", 6, 256, 4, 128),
    Size("B", 7, 320, 5, 128),
    Size("C", 8, 384, 6, 128),
    Size("D", 8, 512, 8, 64),
    Size("E", 11, 576, 9, 64),
]
BIGGER = Size("F", 13, 768, 12, 32)  # about twice E's parameters
SWEEP_SIZES = ("A", "C")  # step 6 tries each learning-rate multiplier on these two

SMOKE_LADDER = [
    Size("s1", 1, 16, 1, 8),
    Size("s2", 1, 24, 1, 8),
    Size("s3", 2, 32, 2, 8),
    Size("s4", 2, 48, 2, 8),
    Size("s5", 2, 64, 2, 8),
]
SMOKE_BIGGER = Size("s6", 2, 96, 2, 8)
SMOKE_SWEEP_SIZES = ("s1", "s3")


def ladder() -> list[Size]:
    return SMOKE_LADDER if SMALL else LADDER


def bigger() -> Size:
    return SMOKE_BIGGER if SMALL else BIGGER


def sweep_sizes() -> tuple[str, ...]:
    return SMOKE_SWEEP_SIZES if SMALL else SWEEP_SIZES


def n_params(size: Size, vocab: int = VOCAB, block: int = BLOCK) -> int:
    """Parameters of torch_gpt.GPT: per layer 4 d^2 for attention, 8 d^2 for the MLP and two
    LayerNorms (weight and bias); a final LayerNorm; the token embedding (tied with the output
    layer, counted once) and the position embedding."""
    d, L = size.n_embd, size.n_layer
    return L * (12 * d * d + 4 * d) + 2 * d + vocab * d + block * d


def compute_6nd(n: float, d: float) -> float:
    """Training compute in FLOPs by the usual rule: 6 per parameter per token (2 for the forward
    pass, 4 for the backward pass)."""
    # BEGIN SOLUTION
    return 6.0 * n * d
    # END SOLUTION


def flops_per_token(size: Size, vocab: int = VOCAB, block: int = BLOCK) -> float:
    """6 N plus attention's own work, 6 x layers x context x width (Kaplan et al. 2020, table 1,
    times three for the backward pass). Used only for time estimates; the fit uses 6 N D."""
    return 6.0 * n_params(size, vocab, block) + 6.0 * size.n_layer * block * size.n_embd


def deepseek_lr(c: float) -> float:
    return 0.3118 * c**-0.125


def deepseek_batch_tokens(c: float) -> float:
    return 0.2920 * c**0.3271


@dataclass(frozen=True)
class RunPlan:
    name: str
    size: Size
    params: int
    batch_seqs: int
    steps: int
    tokens: int
    peak_lr: float
    warmup: int
    lr_multiplier: float

    @property
    def compute(self) -> float:
        return compute_6nd(self.params, self.tokens)


def plan_run(
    size: Size,
    lr_multiplier: float = 1.0,
    tokens: int | None = None,
    name: str | None = None,
) -> RunPlan:
    """A training run for `size`: TOKENS_PER_PARAM tokens per parameter unless `tokens` is
    given, a batch of a power-of-two number of sequences near DeepSeek's B(C), and DeepSeek's
    learning rate at C times `lr_multiplier`. Tokens are rounded to whole batches."""
    n = n_params(size)
    target = tokens if tokens is not None else TOKENS_PER_PARAM * n
    c = compute_6nd(n, target)
    seqs = deepseek_batch_tokens(c) / BLOCK
    # At least one micro-batch; both are powers of two, so a batch is whole micro-batches.
    batch = max(size.micro_batch, 2 ** round(math.log2(max(seqs, 1))))
    steps = max(1, round(target / (batch * BLOCK)))
    return RunPlan(
        name=name or f"{size.name}_lr{lr_multiplier:g}",
        size=size,
        params=n,
        batch_seqs=batch,
        steps=steps,
        tokens=steps * batch * BLOCK,
        peak_lr=lr_multiplier * deepseek_lr(c),
        warmup=min(1000, max(10, steps // 20)),
        lr_multiplier=lr_multiplier,
    )


# ---- fits ------------------------------------------------------------------------------------


def fit_power_law(c: Sequence[float], loss: Sequence[float]) -> dict:
    """Fit loss = a * C^-b by least squares on log loss against log C (a straight line on a
    log-log plot). Returns {"a", "b", "rms_log_residual"}."""
    # BEGIN SOLUTION
    x, y = np.log(np.asarray(c, float)), np.log(np.asarray(loss, float))
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (intercept + slope * x)
    return {
        "a": float(math.exp(intercept)),
        "b": float(-slope),
        "rms_log_residual": float(np.sqrt(np.mean(resid**2))),
    }
    # END SOLUTION


def fit_with_floor(c: Sequence[float], loss: Sequence[float], grid: int = 4000) -> dict:
    """Fit loss = e + a * C^-b, where e is the loss no amount of compute removes. For each e on a
    grid from 0 to just under the lowest loss, fit log(loss - e) against log C with a line, and
    keep the e whose curve is closest to the losses (squared error in log loss).
    Returns {"e", "a", "b", "rms_log_residual"}."""
    # BEGIN SOLUTION
    x, y = np.log(np.asarray(c, float)), np.asarray(loss, float)
    best = None
    for e in np.linspace(0.0, 0.999 * y.min(), grid):
        slope, intercept = np.polyfit(x, np.log(y - e), 1)
        pred = e + np.exp(intercept + slope * x)
        err = float(np.mean((np.log(pred) - np.log(y)) ** 2))
        if best is None or err < best[0]:
            best = (err, e, math.exp(intercept), -slope)
    err, e, a, b = best
    return {"e": float(e), "a": float(a), "b": float(b), "rms_log_residual": math.sqrt(err)}
    # END SOLUTION


def predict(fit: dict, c: float) -> float:
    """Loss at compute c from either fit."""
    return fit.get("e", 0.0) + fit["a"] * c ** -fit["b"]


# ---- what it costs ----------------------------------------------------------------------------

# Peak dense bfloat16 throughput from NVIDIA's data sheets, Google Cloud's spot prices from
# gpu/README.md, and the share of the peak I assume a small GPT reaches (model FLOPs
# utilisation). The utilisation is a guess. The run of 31 December 2026 on an A100 40GB measured
# about 27% for model A up to about 46% for F (from the tokens per second in the result files);
# the README has the numbers. The guesses stay here, so `./run.sh plan` prints the plan I made.
GPUS = {
    "A100 40GB": {"peak_tflops": 312, "usd_per_hour": 2.20, "assumed_mfu": 0.35},
    "A100 80GB": {"peak_tflops": 312, "usd_per_hour": 3.04, "assumed_mfu": 0.35},
    "H100 80GB": {"peak_tflops": 989, "usd_per_hour": 6.59, "assumed_mfu": 0.25},
}
# Output tokens per second I assume vLLM reaches with a 1.5 B model and large batches; a guess.
# Step 8 measured 11,706 and 11,903 in its two attempts on the A100 40GB.
ASSUMED_REWRITE_TOKENS_PER_S = {"A100 40GB": 12_000, "A100 80GB": 12_000, "H100 80GB": 25_000}


def gpu_hours(run: RunPlan, gpu: str) -> float:
    g = GPUS[gpu]
    flops = flops_per_token(run.size) * run.tokens
    return flops / (g["peak_tflops"] * 1e12 * g["assumed_mfu"]) / 3600
