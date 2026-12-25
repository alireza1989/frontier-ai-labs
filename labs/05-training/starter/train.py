# Same as solution/train.py: nothing to write in this file.
"""Train the small GPT with AdamW or with Muon, and record the loss curve.

Both optimizers get the same model, data order, batch size and learning-rate schedule,
and each has one learning rate to tune:

- "adamw": torch.optim.AdamW on every parameter.
- "muon": Muon on the hidden matrices, and AdamW on the embeddings, the output head and
  the norm gains, at one tenth of Muon's learning rate (a fixed rule, so Muon has no
  extra knob to tune).

Neither uses weight decay: the runs are short, and it keeps one knob per optimizer.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from flab import seed_everything, sync

from .data import Windows
from .gpt import GPT, GPTConfig
from .muon import Muon, split_params

ADAMW_BETAS = (0.9, 0.95)
MUON_AUX_LR_RATIO = 0.1  # Muon's AdamW part runs at lr x 0.1


@dataclass(frozen=True)
class RunConfig:
    optimizer: str  # "adamw" or "muon"
    lr: float
    steps: int
    batch: int = 16
    warmup_frac: float = 0.05
    eval_every: int = 100
    seed: int = 0


@dataclass
class RunResult:
    config: RunConfig
    steps: list[int] = field(default_factory=list)  # steps at which val loss was measured
    val_loss: list[float] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)  # mean over each eval interval
    seconds_per_step: float = 0.0  # training steps only, not evaluation
    diverged: bool = False

    @property
    def final_val_loss(self) -> float:
        """The loss at the end of the run; infinite if the run diverged before the end."""
        return self.val_loss[-1] if self.val_loss and not self.diverged else math.inf


def lr_factor(step: int, steps: int, warmup_frac: float) -> float:
    """Linear warm-up over the first `warmup_frac` of the steps, then linear decay to 0."""
    warmup = max(1, round(warmup_frac * steps))
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (steps - step) / max(1, steps - warmup))


def make_optimizers(model: GPT, cfg: RunConfig) -> list[torch.optim.Optimizer]:
    if cfg.optimizer == "adamw":
        return [torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=ADAMW_BETAS, weight_decay=0)]
    if cfg.optimizer == "muon":
        hidden, rest = split_params(model)
        aux_lr = cfg.lr * MUON_AUX_LR_RATIO
        return [
            Muon(hidden, lr=cfg.lr),
            torch.optim.AdamW(rest, lr=aux_lr, betas=ADAMW_BETAS, weight_decay=0),
        ]
    raise ValueError(f"unknown optimizer {cfg.optimizer!r}")


@torch.no_grad()
def evaluate(model: GPT, val: tuple[torch.Tensor, torch.Tensor], device: str, batch: int) -> float:
    """Mean loss over the fixed validation windows, in nats per byte."""
    model.eval()
    x_all, y_all = val
    total = 0.0
    for i in range(0, len(x_all), batch):
        x, y = x_all[i : i + batch].to(device), y_all[i : i + batch].to(device)
        total += model(x, y).item() * len(x)
    model.train()
    return total / len(x_all)


def train(
    cfg: RunConfig,
    model_cfg: GPTConfig,
    train_data: np.ndarray,
    val: tuple[torch.Tensor, torch.Tensor],
    device: str,
    log=print,
) -> RunResult:
    seed_everything(cfg.seed)
    model = GPT(model_cfg).to(device)
    optimizers = make_optimizers(model, cfg)
    base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]
    batches = Windows(train_data, model_cfg.seq, cfg.batch, seed=cfg.seed)
    result = RunResult(cfg)

    recent, eval_seconds, start = [], 0.0, time.perf_counter()
    for step in range(cfg.steps):
        factor = lr_factor(step, cfg.steps, cfg.warmup_frac)
        for opt, lrs in zip(optimizers, base_lrs, strict=True):
            for group, lr in zip(opt.param_groups, lrs, strict=True):
                group["lr"] = lr * factor
        x, y = batches.next(device)
        loss = model(x, y)
        loss.backward()
        for opt in optimizers:
            opt.step()
            opt.zero_grad(set_to_none=True)
        recent.append(loss.detach())

        last = step + 1 == cfg.steps
        if (step + 1) % cfg.eval_every == 0 or last:
            train_loss = torch.stack(recent).mean().item()
            recent = []
            if not math.isfinite(train_loss):
                result.diverged = True
                log(f"   step {step + 1}: loss is {train_loss}, stopping")
                break
            result.steps.append(step + 1)
            result.train_loss.append(train_loss)
            eval_start = time.perf_counter()
            result.val_loss.append(evaluate(model, val, device, cfg.batch))
            eval_seconds += time.perf_counter() - eval_start
            log(f"   step {step + 1:5d}  train {train_loss:.4f}  val {result.val_loss[-1]:.4f}")
    sync(device)
    result.seconds_per_step = (time.perf_counter() - start - eval_seconds) / (step + 1)
    return result
