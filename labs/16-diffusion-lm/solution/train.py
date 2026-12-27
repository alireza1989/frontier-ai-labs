"""Training and evaluating the twins: the schedule, one function that trains either kind,
checkpoints, and the held-out numbers (exact NLL for the AR twin, the bound for the diffusion
twin). Both twins see the same batches in the same order."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch

from flab import sync

from . import diffusion
from .model import Config, Transformer


def lr_at(step: int, total: int, peak: float, warmup: int, floor_share: float = 0.1) -> float:
    """Learning rate at `step`: a linear rise over `warmup` steps, then a cosine fall from
    `peak` to `floor_share * peak` at step `total`."""
    # BEGIN SOLUTION
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    floor = peak * floor_share
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * progress))
    # END SOLUTION


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def batch_order(n_windows: int, seed: int) -> np.ndarray:
    """A seeded shuffle of the window numbers. Batch k is entries k*B to (k+1)*B, so both
    twins, and a run that stopped and resumed, see the same data."""
    return np.random.default_rng(seed).permutation(n_windows)


def loss_for(
    kind: str,
    model,
    x: torch.Tensor,
    generator: torch.Generator | None = None,
    keep_reserved: bool = False,
):
    """Training loss of `kind` ("ar" or "mdlm") on a batch x (on the model's device).
    `keep_reserved` lets the diffusion loss predict the reserved name ids (step 4)."""
    if kind == "ar":
        return diffusion.ar_loss(model(x, causal=True), x)
    t = diffusion.sample_times(x.shape[0], generator)
    xt, hidden = diffusion.forward_mask(x.cpu(), t, generator)
    logits = diffusion.mask_logits(model(xt.to(x.device), causal=False), keep_reserved)
    return diffusion.diffusion_loss(logits, x, hidden.to(x.device), t.to(x.device))


@torch.no_grad()
def evaluate(kind: str, model, windows: torch.Tensor, repeats: int, batch: int = 128) -> float:
    """Held-out nats per token: exact for "ar", the bound for "mdlm" (an average over
    `repeats` evenly spread times for every sequence)."""
    model.eval()
    total, n = 0.0, 0
    for r in range(repeats if kind == "mdlm" else 1):
        gen = torch.Generator().manual_seed(1000 + r)
        for i in range(0, len(windows), batch):
            x = windows[i : i + batch]
            total += float(loss_for(kind, model, x, gen)) * len(x)
            n += len(x)
    model.train()
    return total / n


def save_checkpoint(path: Path, model, opt, step: int, history: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "step": step,
            "history": history,
            "config": model.config.__dict__,
        },
        tmp,
    )
    tmp.replace(path)


def load_model(path: Path, device: str) -> Transformer:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = Transformer(Config(**ck["config"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


def train(
    kind: str,
    config: Config,
    windows: torch.Tensor,
    held_out: torch.Tensor,
    *,
    steps: int,
    batch: int,
    peak_lr: float,
    warmup: int,
    eval_every: int,
    seed: int,
    ckpt: Path,
    device: str,
    log=print,
) -> tuple[Transformer, list[dict]]:
    """Train `kind` for `steps` steps of `batch` windows. Resumes from `ckpt` if it exists.
    `windows` is on the CPU (int64); each batch is moved to the device. Returns the model
    and the history, one entry per evaluation."""
    torch.manual_seed(seed)
    model = Transformer(config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.1)
    history, step = [], 0
    if ckpt.exists():
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, history = ck["step"], ck["history"]
        log(f"{kind}: resumed at step {step}")
    order = batch_order(len(windows), seed)
    held = held_out.to(device)
    gen = torch.Generator().manual_seed(seed + 1)
    if step == 0:
        history.append({"step": 0, "tokens": 0, "held_out": evaluate(kind, model, held, 2)})
    t_start, losses = time.perf_counter(), []
    while step < steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, peak_lr, warmup)
        idx = order[step * batch : (step + 1) * batch]
        gen.manual_seed(seed * 1_000_003 + step)  # a resumed run draws the same masks
        loss = loss_for(kind, model, windows[idx].to(device), gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        step += 1
        if step % eval_every == 0 or step == steps:
            sync(device)
            entry = {
                "step": step,
                "tokens": step * batch * (config.block - 1),
                "train_loss": float(np.mean(losses[-eval_every:])),
                "held_out": evaluate(kind, model, held, 2),
                "seconds_this_session": round(time.perf_counter() - t_start, 1),
            }
            history.append(entry)
            log(
                f"{kind} step {step}/{steps}  train {entry['train_loss']:.3f}  "
                f"held-out {entry['held_out']:.3f}  {entry['seconds_this_session']:.0f}s"
            )
            save_checkpoint(ckpt, model, opt, step, history)
    return model, history
