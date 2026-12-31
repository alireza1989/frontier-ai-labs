# Same as solution/trainer.py: nothing to write in this file.
"""Tier 1's training loop in PyTorch: one run of one model, resumable from a checkpoint.

A run trains on the first `plan.tokens` tokens of a token file, in one pass, in a seeded random
order of 512-token blocks (twins.block_order, as in Tier 0), with AdamW, Tier 0's schedule
(linear warm-up, cosine decay to a tenth, twins.lr_at) and gradient clipping at 1.0. On a GPU
it uses bfloat16 autocast and torch.compile. The batch for a step depends only on the step
number and the seed, so a run that stops and resumes sees the same data as one that does not.

Spot machines can be taken back at any time. A checkpoint (model, optimiser, step and the loss
curve so far) is written at every evaluation, and a run that finds one picks up from it.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from . import twins
from .scaling import BLOCK, VOCAB, RunPlan
from .torch_gpt import GPT

SEED = 0
EVALS_PER_RUN = 20  # evaluations (and checkpoints) spread over a run


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def batch_at(tokens: np.ndarray, order: np.ndarray, step: int, batch: int, block: int):
    """Inputs and targets (targets shifted by one token) for training step `step`, as int64
    tensors on the CPU: the blocks order[step * batch : (step + 1) * batch]."""
    ids = order[step * batch : (step + 1) * batch].astype(np.int64)
    window = tokens[ids[:, None] * block + np.arange(block + 1)].astype(np.int64)
    w = torch.from_numpy(window)
    return w[:, :-1], w[:, 1:]


def autocast(device: str):
    """bfloat16 autocast on CUDA; float32 elsewhere (the CPU and MPS runs are only smoke tests)."""
    if device == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


@torch.no_grad()
def eval_loss(
    model, tokens: np.ndarray, device: str, max_tokens: int, block: int = BLOCK, batch: int = 32
) -> float:
    """Mean cross-entropy (nats per token) over the first `max_tokens` tokens, in whole blocks.
    The same tokens for every model, so the losses compare."""
    n_blocks = min(len(tokens) - 1, max_tokens) // block
    if n_blocks == 0:
        raise ValueError("fewer tokens than one block")
    model.eval()
    total = 0.0
    for start in range(0, n_blocks, batch):
        ids = np.arange(start, min(start + batch, n_blocks))
        w = torch.from_numpy(tokens[ids[:, None] * block + np.arange(block + 1)].astype(np.int64))
        x, y = w[:, :-1].to(device), w[:, 1:].to(device)
        with autocast(device):
            total += float(model(x, y)) * len(ids) * block
    model.train()
    return total / (n_blocks * block)


def scored_tokens(tokens: np.ndarray, max_tokens: int, block: int = BLOCK) -> int:
    """How many tokens eval_loss scores: whole blocks of the first `max_tokens`, and never past
    the end of a smaller set."""
    return min(len(tokens) - 1, max_tokens) // block * block


def make_optimizer(model: GPT, lr: float, device: str) -> torch.optim.AdamW:
    """AdamW with weight decay 0.1 on the matrices only (not on LayerNorm weights and biases)."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    other = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
        fused=device == "cuda",
    )


def save_checkpoint(path: Path, model: GPT, opt, step: int, history: list[dict]) -> None:
    """Write to a temporary file, then rename it, so a crash mid-write leaves the old one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "history": history},
        tmp,
    )
    tmp.replace(path)


def train(
    plan: RunPlan,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    ckpt: Path,
    device: str,
    eval_tokens: int,
    final_evals: dict[str, np.ndarray] | None = None,
    final_eval_tokens: int | None = None,
    compile_model: bool | None = None,
    vocab: int = VOCAB,
    block: int = BLOCK,
) -> dict:
    """Train one model as `plan` says. Returns its settings, loss curve and final losses.

    `val_tokens` is the fixed validation set: the curve uses its first `eval_tokens` tokens, the
    final loss `final_eval_tokens` of them (all, by default). `final_evals` are more held-out
    sets scored once at the end, by name.
    """
    if len(train_tokens) < plan.tokens + 1:
        raise SystemExit(
            f"{plan.name}: needs {plan.tokens + 1:,} tokens, the file has {len(train_tokens):,}"
        )
    torch.manual_seed(SEED)
    raw = GPT(plan.size, vocab, block).to(device)
    compile_model = device == "cuda" if compile_model is None else compile_model
    model = torch.compile(raw) if compile_model else raw
    opt = make_optimizer(raw, plan.peak_lr, device)
    order = twins.block_order(plan.tokens + 1, block, SEED)
    accum = plan.batch_seqs // plan.size.micro_batch
    eval_every = max(1, plan.steps // EVALS_PER_RUN)

    step, history = 0, []
    if ckpt.exists():
        saved = torch.load(ckpt, map_location=device)
        raw.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        step, history = saved["step"], saved["history"]
        print(f"{plan.name}: resumed at step {step} of {plan.steps}", flush=True)
    else:
        history.append(
            {
                "step": 0,
                "tokens": 0,
                "val_loss": eval_loss(model, val_tokens, device, eval_tokens, block),
            }
        )
        print(
            f"{plan.name}: untrained loss {history[0]['val_loss']:.3f}, "
            f"ln(vocab) {np.log(vocab):.3f}",
            flush=True,
        )

    tokens_per_step = plan.batch_seqs * block
    t_start, start_step, recent = time.perf_counter(), step, []
    for s in range(step, plan.steps):
        lr = twins.lr_at(s, plan.steps, plan.peak_lr, plan.warmup)
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = batch_at(train_tokens, order, s, plan.batch_seqs, block)
        for xm, ym in zip(x.chunk(accum), y.chunk(accum), strict=True):
            with autocast(device):
                loss = model(xm.to(device, non_blocking=True), ym.to(device, non_blocking=True))
            (loss / accum).backward()
            recent.append(loss.detach())
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        if (s + 1) % eval_every == 0 or s + 1 == plan.steps:
            train_loss = float(torch.stack(recent).float().mean())
            recent = []
            if not np.isfinite(train_loss):
                raise SystemExit(f"{plan.name}: loss is not finite at step {s + 1}")
            rec = {
                "step": s + 1,
                "tokens": (s + 1) * tokens_per_step,
                "train_loss": train_loss,
                "val_loss": eval_loss(model, val_tokens, device, eval_tokens, block),
                "lr": lr,
            }
            history.append(rec)
            elapsed = time.perf_counter() - t_start
            print(
                f"{plan.name} step {s + 1}/{plan.steps}  train {train_loss:.3f}  "
                f"val {rec['val_loss']:.3f}  lr {lr:.2e}  "
                f"{(s + 1 - start_step) * tokens_per_step / elapsed:,.0f} tok/s",
                flush=True,
            )
            save_checkpoint(ckpt, raw, opt, s + 1, history)
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t_start

    n_final = final_eval_tokens or len(val_tokens)
    finals = {"val_loss": eval_loss(model, val_tokens, device, n_final, block)}
    scored = {"val": scored_tokens(val_tokens, n_final, block)}
    for name, toks in (final_evals or {}).items():
        finals[f"{name}_loss"] = eval_loss(model, toks, device, n_final, block)
        scored[name] = scored_tokens(toks, n_final, block)
    print(f"{plan.name}: final {finals}", flush=True)
    return {
        "name": plan.name,
        "model": {
            "size": plan.size.name,
            "parameters": raw.n_params(),
            "layers": plan.size.n_layer,
            "width": plan.size.n_embd,
            "heads": plan.size.n_head,
            "context": block,
            "vocabulary": vocab,
        },
        "training": {
            "tokens": plan.tokens,
            "tokens_per_parameter": round(plan.tokens / raw.n_params(), 2),
            "compute_6nd": plan.compute,
            "steps": plan.steps,
            "batch_sequences": plan.batch_seqs,
            "micro_batch_sequences": plan.size.micro_batch,
            "peak_learning_rate": plan.peak_lr,
            "learning_rate_multiplier": plan.lr_multiplier,
            "warmup_steps": plan.warmup,
            "seed": SEED,
            "device": device,
            "compiled": compile_model,
            "steps_this_session": plan.steps - start_step,
            "seconds_this_session": round(seconds, 1),
            "tokens_per_second_this_session": round(
                (plan.steps - start_step) * tokens_per_step / max(seconds, 1e-9)
            ),
            "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
            if device == "cuda"
            else None,
        },
        "curve": history,
        "final": finals,
        # The tokens each final loss was measured on: at most n_final, fewer for a smaller set.
        # (The result files of the runs of 31 December 2026 hold only the cap, n_final, here.)
        "final_eval_tokens": scored,
        "final_eval_cap": n_final,
    }
