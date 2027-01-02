# Same as solution/train.py: nothing to write in this file.
"""Tier 2's training loop: one arm, resumable from its last checkpoint.

Every arm sees the same batches in the same order: the first `TRAIN.tokens` tokens of the token
stream, cut into sequences of the context length, in a seeded random order. The batch of a step
depends only on the step number, so a run that stops and resumes sees the same data as one that
does not. AdamW (betas 0.9 and 0.95, weight decay 0.1 on matrices only), linear warm-up, cosine
decay to a tenth, gradient clipping at 1.0, bfloat16 autocast on a GPU and torch.compile.

Spot machines can be taken back at any time, so a checkpoint (model, optimiser, step and the
loss curve so far) is written every 2.5% of the steps, and a run that finds one picks up there.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch

from .lm import LM
from .tier2 import ModelConfig, TrainConfig


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def plan(cfg: ModelConfig, tc: TrainConfig) -> tuple[int, int]:
    """(optimiser steps, tokens of the stream they read). Each step reads batch_seqs sequences
    of context + 1 tokens (inputs plus the last target), and no sequence is read twice."""
    steps = tc.tokens // (tc.batch_seqs * cfg.context)
    return steps, steps * tc.batch_seqs * (cfg.context + 1)


def sequence_order(n_seqs: int, seed: int) -> np.ndarray:
    """A seeded random order of the first n_seqs sequences of the stream."""
    return np.random.default_rng(seed).permutation(n_seqs)


def batch_at(tokens: np.ndarray, order: np.ndarray, step: int, batch: int, context: int):
    """Inputs and targets (shifted by one token), int64 on the CPU, for training step `step`:
    sequences order[step * batch : (step + 1) * batch], each context + 1 tokens long."""
    ids = order[step * batch : (step + 1) * batch].astype(np.int64)
    w = torch.from_numpy(
        tokens[ids[:, None] * (context + 1) + np.arange(context + 1)].astype(np.int64)
    )
    return w[:, :-1], w[:, 1:]


def lr_at(step: int, steps: int, peak: float, warmup: int, min_frac: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return peak * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * progress)))


def autocast(device: str):
    if device == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


@torch.no_grad()
def val_loss(model, tokens: np.ndarray, device: str, context: int, max_tokens: int, batch: int = 8):
    """Mean cross-entropy (nats per token) on whole sequences of the first max_tokens tokens."""
    n = min(len(tokens) - 1, max_tokens) // context
    model.eval()
    total = 0.0
    for start in range(0, n, batch):
        ids = np.arange(start, min(start + batch, n))
        w = torch.from_numpy(
            tokens[ids[:, None] * context + np.arange(context + 1)].astype(np.int64)
        )
        with autocast(device):
            total += float(model(w[:, :-1].to(device), w[:, 1:].to(device))) * len(ids)
    model.train()
    return total / n


def make_optimizer(model: LM, lr: float, wd: float, device: str) -> torch.optim.AdamW:
    decay = [p for p in model.parameters() if p.dim() >= 2]
    other = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": wd}, {"params": other, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
        fused=device == "cuda",
    )


def save(path: Path, model: LM, opt, step: int, history: list[dict], seconds: float) -> None:
    """Write to a temporary file, then rename, so a crash mid-write keeps the old checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "step": step,
            "history": history,
            "seconds": seconds,
        },
        tmp,
    )
    tmp.replace(path)


def build(cfg: ModelConfig, arm: str, device: str) -> LM:
    # The same seed for every arm. The arms draw different amounts of random numbers while they
    # are built, so even the layers they share (embedding, MLPs) start from different weights.
    torch.manual_seed(0)
    backend = "fla" if device == "cuda" else "torch"
    return LM(cfg, arm, backend).to(device)


def train(
    arm: str,
    cfg: ModelConfig,
    tc: TrainConfig,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    ckpt: Path,
    device: str,
    compile_model: bool | None = None,
) -> dict:
    """Train one arm as `tc` says and return its settings and loss curve."""
    tokens_per_step = tc.batch_seqs * cfg.context
    steps, stream_tokens = plan(cfg, tc)
    if len(train_tokens) < stream_tokens:
        raise SystemExit(
            f"{arm}: the token file has {len(train_tokens):,} tokens, "
            f"fewer than the {stream_tokens:,} this run reads"
        )
    order = sequence_order(steps * tc.batch_seqs, tc.seed)
    warmup = max(1, int(tc.warmup_frac * steps))
    accum = tc.batch_seqs // tc.micro_batch
    every = max(1, steps // tc.checkpoints)

    raw = build(cfg, arm, device)
    compile_model = device == "cuda" if compile_model is None else compile_model
    model = torch.compile(raw) if compile_model else raw
    opt = make_optimizer(raw, tc.peak_lr, tc.weight_decay, device)

    step, history, seconds_before = 0, [], 0.0
    if ckpt.exists():
        saved = torch.load(ckpt, map_location=device, weights_only=False)
        raw.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        step, history, seconds_before = saved["step"], saved["history"], saved["seconds"]
        print(f"{arm}: resumed at step {step} of {steps}", flush=True)
    else:
        loss0 = val_loss(model, val_tokens, device, cfg.context, tc.val_tokens_during)
        history.append({"step": 0, "tokens": 0, "val_loss": loss0})
        print(
            f"{arm}: {raw.n_params():,} parameters, untrained loss {loss0:.3f} "
            f"(ln vocab {math.log(cfg.vocab):.3f}), {steps} steps",
            flush=True,
        )

    start_step, t0, recent = step, time.perf_counter(), []
    for s in range(step, steps):
        lr = lr_at(s, steps, tc.peak_lr, warmup, tc.min_lr_frac)
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = batch_at(train_tokens, order, s, tc.batch_seqs, cfg.context)
        for xm, ym in zip(x.chunk(accum), y.chunk(accum), strict=True):
            with autocast(device):
                loss = model(xm.to(device, non_blocking=True), ym.to(device, non_blocking=True))
            (loss / accum).backward()
            recent.append(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), tc.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)

        if (s + 1) % every == 0 or s + 1 == steps:
            train_loss = float(torch.stack(recent).float().mean())
            recent = []
            if not math.isfinite(train_loss):
                raise SystemExit(f"{arm}: the loss is not finite at step {s + 1}")
            seconds = seconds_before + time.perf_counter() - t0
            rec = {
                "step": s + 1,
                "tokens": (s + 1) * tokens_per_step,
                "train_loss": round(train_loss, 4),
                "val_loss": round(
                    val_loss(model, val_tokens, device, cfg.context, tc.val_tokens_during), 4
                ),
                "lr": lr,
                "grad_norm": round(float(norm), 4),
                "seconds": round(seconds, 1),
            }
            history.append(rec)
            rate = (s + 1 - start_step) * tokens_per_step / (time.perf_counter() - t0)
            print(
                f"{arm} step {s + 1}/{steps}  train {train_loss:.3f}  val {rec['val_loss']:.3f}"
                f"  lr {lr:.2e}  {rate:,.0f} tok/s",
                flush=True,
            )
            save(ckpt, raw, opt, s + 1, history, seconds)
    if device == "cuda":
        torch.cuda.synchronize()
    session = time.perf_counter() - t0
    return {
        "arm": arm,
        "parameters": raw.n_params(),
        "parameters_without_embedding": raw.n_params() - raw.embed.weight.numel(),
        "layers": raw.kinds,
        "flops_per_token_estimate": raw.flops_per_token(cfg.context),
        "training": {
            "tokens": steps * tokens_per_step,
            "steps": steps,
            "tokens_per_step": tokens_per_step,
            "micro_batch": tc.micro_batch,
            "peak_lr": tc.peak_lr,
            "warmup_steps": warmup,
            "min_lr_frac": tc.min_lr_frac,
            "weight_decay": tc.weight_decay,
            "grad_clip": tc.grad_clip,
            "seed": tc.seed,
            "device": device,
            "compiled": compile_model,
            "gdn_backend": raw.backend if "gdn" in raw.kinds else None,
            "steps_this_session": steps - start_step,
            "seconds_this_session": round(session, 1),
            "seconds_total": history[-1].get("seconds") if len(history) > 1 else None,
            "tokens_per_second_this_session": round(
                (steps - start_step) * tokens_per_step / max(session, 1e-9)
            ),
            "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
            if device == "cuda"
            else None,
        },
        "curve": history,
    }
