# Same as solution/step1.py: nothing to write in this file.
"""Step 1: train small MoE models on TinyStories, one per balancing method, and compare
their expert loads.

Run with ./run.sh step1 (MPS if there is one, otherwise the CPU; --device to choose).
Writes step1_<method>.json for each method, then step1_balance.json,
step1_load_histograms.png and step1_training.png comparing them. --methods trains only
some of the methods; --pad-to 1 turns off the padding of expert batches (moe.run_expert)
and adds _pad1 to the file names.

1. Data: the first 200,000 TinyStories training stories and 2,000 validation stories,
   in a byte-level BPE tokenizer of 4,096 tokens trained on the first 50,000 (data.py).
2. Model: a GPT of 4 blocks, width 256, whose every MLP is an MoE of 8 SwiGLU experts,
   2 per token, plus one shared expert (model.py, moe.py).
3. Training: the same model, the same seed and the same batches for each balancing
   method: "aux" (auxiliary loss, weight 0.01), "bias" (DeepSeek-style bias, rate
   0.001) and "none" (the control). 2,000 steps of 32 windows of 256 tokens, AdamW.
4. Load: every expert's share of the validation tokens in every layer. Balanced is a
   quarter each (2 of 8), and MaxVio measures how far the busiest expert is above it.

Checks: in the bias run the balancing loss has no gradient, so it can't enter the
training loss, and the biases move; with bias balancing every expert of every layer
gets between 0.2 and 0.3 of the validation tokens (a quarter, give or take a fifth).
The course's success criterion compares bias with aux: similar loss (here: validation
losses within 0.02 of each other) with a flatter load (a lower mean MaxVio).
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import asdict

import torch

from flab import plot, results_dir, seed_everything, write_result

from . import data
from .model import GPTConfig, MoEGPT
from .moe import BALANCE_METHODS, max_violation

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"

VOCAB = 512 if SMALL else 4096
TRAIN_STORIES = 2000 if SMALL else 200_000
VAL_STORIES = 200 if SMALL else 2000
TOKENIZER_STORIES = 2000 if SMALL else 50_000
CONTEXT = 64 if SMALL else 256
BATCH = 8 if SMALL else 32
STEPS = 20 if SMALL else 2000
WARMUP = 5 if SMALL else 100
LR = 1e-3
MIN_LR = 1e-4
WEIGHT_DECAY = 0.1
EVAL_EVERY = 10 if SMALL else 250
EVAL_BATCHES = 2 if SMALL else 16
AUX_WEIGHT = 0.01  # nanoMoE's default, from the Switch Transformer
BIAS_RATE = 0.001  # Wang et al. 2024 and DeepSeek-V3
SEED = 0
BALANCED_RANGE = (0.2, 0.3)  # "about a quarter": within a fifth of 2 / 8
SIMILAR_LOSS = 0.02  # validation losses this close count as similar
PAD_TO = 128  # see moe.run_expert


def model_config(balance: str, pad_to: int = PAD_TO) -> GPTConfig:
    size = (
        dict(dim=64, layers=2, heads=2, expert_hidden=128)
        if SMALL
        else dict(dim=256, layers=4, heads=4, expert_hidden=512)
    )
    return GPTConfig(
        vocab_size=VOCAB,
        context=CONTEXT,
        balance=balance,
        aux_weight=AUX_WEIGHT,
        bias_rate=BIAS_RATE,
        pad_to=pad_to,
        **size,
    )


def learning_rate(step: int) -> float:
    """Linear warm-up, then a cosine from LR down to MIN_LR."""
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    progress = (step - WARMUP) / max(1, STEPS - WARMUP)
    return MIN_LR + 0.5 * (LR - MIN_LR) * (1 + math.cos(math.pi * progress))


def optimizer(model: MoEGPT) -> torch.optim.Optimizer:
    """AdamW with weight decay on the matrices only, as in nanoGPT."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    rest = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": rest, "weight_decay": 0}]
    return torch.optim.AdamW(groups, lr=LR, betas=(0.9, 0.95))


@torch.no_grad()
def evaluate(model: MoEGPT, batches, device: str) -> dict:
    """Validation loss, and each layer's expert load over every validation token."""
    model.eval()
    losses, counts, tokens = [], 0, 0
    for x, y in batches:
        _, lm_loss, _ = model(x.to(device), y.to(device))
        losses.append(lm_loss.item())
        n = x.numel()
        counts = counts + model.loads().cpu() * n
        tokens += n
    model.train()
    load = counts / tokens
    return {
        "val_loss": sum(losses) / len(losses),
        "load": load,
        "max_violation_per_layer": [max_violation(row) for row in load],
        "max_violation": max_violation(load),
    }


def train(method: str, train_tokens, val_batches, device: str, pad_to: int) -> dict:
    seed_everything(SEED)
    cfg = model_config(method, pad_to)
    model = MoEGPT(cfg).to(device)
    opt = optimizer(model)
    gen = torch.Generator().manual_seed(SEED)  # the same batches for every method
    history = {"step": [], "lm_loss": [], "aux_loss": [], "batch_max_violation": []}
    evals = []
    started = time.perf_counter()
    first_step_check = None
    for step in range(STEPS):
        for group in opt.param_groups:
            group["lr"] = learning_rate(step)
        x, y = data.random_batch(train_tokens, BATCH, CONTEXT, gen)
        x, y = x.to(device), y.to(device)
        loss, parts = model.loss(x, y)
        if step == 0:
            aux = torch.stack([layer.aux_loss for layer in model.moe_layers()])
            first_step_check = {
                "aux_loss_has_gradient": bool(aux.requires_grad),
                "training_loss_equals_lm_loss": loss.item() == parts["lm_loss"],
            }
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        loads = model.loads()
        model.update_biases()
        history["step"].append(step)
        history["lm_loss"].append(parts["lm_loss"])
        history["aux_loss"].append(parts["aux_loss"])
        history["batch_max_violation"].append(max_violation(loads))
        if (step + 1) % EVAL_EVERY == 0 or step + 1 == STEPS:
            ev = evaluate(model, val_batches, device)
            evals.append(
                {"step": step + 1, "val_loss": ev["val_loss"], "max_violation": ev["max_violation"]}
            )
            print(
                f"  {method:>4} step {step + 1:>5}: train loss {parts['lm_loss']:.3f}, "
                f"val loss {ev['val_loss']:.3f}, val MaxVio {ev['max_violation']:.3f} "
                f"({time.perf_counter() - started:.0f} s)"
            )
    seconds = time.perf_counter() - started
    final = evaluate(model, val_batches, device)
    biases = torch.stack([layer.expert_bias for layer in model.moe_layers()]).cpu()
    return {
        "method": method,
        "val_loss": final["val_loss"],
        "val_load": final["load"].tolist(),
        "val_max_violation_per_layer": final["max_violation_per_layer"],
        "val_max_violation": final["max_violation"],
        "expert_bias": biases.tolist(),
        "first_step": first_step_check,
        "evals": evals,
        "history": {k: v[:: 10 if not SMALL else 1] for k, v in history.items()},
        "train_seconds": seconds,
        "seconds_per_step": seconds / STEPS,
        "config": asdict(cfg),
        "parameters": model.parameter_counts(),
    }


def histograms(runs: dict, path) -> None:
    import matplotlib.pyplot as plt

    plot.use_style()
    methods = list(runs)
    layers = len(runs[methods[0]]["val_load"])
    fig, axes = plt.subplots(
        len(methods), layers, figsize=(2.6 * layers, 2.2 * len(methods)), sharey=True, squeeze=False
    )
    cfg = runs[methods[0]]["config"]
    balanced = cfg["top_k"] / cfg["n_experts"]
    top = max(max(max(row) for row in run["val_load"]) for run in runs.values())
    for r, method in enumerate(methods):
        run = runs[method]
        for layer in range(layers):
            ax = axes[r][layer]
            load = run["val_load"][layer]
            ax.bar(range(len(load)), load, color=plot.COLORS[r], width=0.8)
            ax.axhline(balanced, color=plot.INK_SECONDARY, linestyle="--", linewidth=1)
            ax.set_ylim(0, max(top * 1.1, balanced * 1.5))
            ax.set_xticks(range(len(load)))
            ax.tick_params(axis="x", labelsize=7)
            ax.set_title(
                f"{method}, layer {layer}\nMaxVio {run['val_max_violation_per_layer'][layer]:.2f}",
                fontsize=9,
            )
            if layer == 0:
                ax.set_ylabel("share of tokens")
            if r == len(methods) - 1:
                ax.set_xlabel("expert")
    fig.suptitle(
        f"Expert load on {EVAL_BATCHES * BATCH * CONTEXT:,} validation tokens; "
        f"dashed line: balanced ({cfg['top_k']} of {cfg['n_experts']} = {balanced:.2f})"
    )
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


def curves(runs: dict, path) -> None:
    import matplotlib.pyplot as plt

    plot.use_style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8))
    for i, (method, run) in enumerate(runs.items()):
        steps = [e["step"] for e in run["evals"]]
        left.plot(steps, [e["val_loss"] for e in run["evals"]], label=method, color=plot.COLORS[i])
        h = run["history"]
        right.plot(h["step"], h["batch_max_violation"], label=method, color=plot.COLORS[i])
    left.set_title("Validation loss")
    left.set_xlabel("training step")
    left.set_ylabel("cross-entropy (nats per token)")
    left.legend()
    right.set_title("Load imbalance in each training batch")
    right.set_xlabel("training step")
    right.set_ylabel("MaxVio, mean over layers")
    right.legend()
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # cuda works in the code but hasn't been run: on Linux, uv sync installs a CPU-only
    # torch, so a CUDA run needs a CUDA build of torch first.
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default=default_device())
    parser.add_argument("--methods", nargs="+", choices=BALANCE_METHODS, default=BALANCE_METHODS)
    parser.add_argument("--pad-to", type=int, default=PAD_TO, help="1 turns padding off")
    args = parser.parse_args()
    suffix = "" if args.pad_to == PAD_TO else f"_pad{args.pad_to}"

    started = time.perf_counter()
    train_tokens, val_tokens, data_info = data.prepare(
        TRAIN_STORIES, VAL_STORIES, TOKENIZER_STORIES, VOCAB, SMALL
    )
    print(
        f"Data: {data_info['train_tokens']:,} training and {data_info['val_tokens']:,} "
        f"validation tokens ({time.perf_counter() - started:.0f} s)."
    )
    val_batches = data.fixed_batches(val_tokens, BATCH, CONTEXT, EVAL_BATCHES)
    settings = {
        "steps": STEPS, "batch": BATCH, "context": CONTEXT, "lr": LR, "min_lr": MIN_LR,
        "warmup": WARMUP, "weight_decay": WEIGHT_DECAY, "eval_batches": EVAL_BATCHES,
        "seed": SEED, "device": args.device, "balanced_range": BALANCED_RANGE,
        "similar_loss": SIMILAR_LOSS, "pad_to": args.pad_to,
    }  # fmt: skip

    runs = {}
    for method in args.methods:
        print(f"Training with balance={method} on {args.device}.")
        runs[method] = train(method, train_tokens, val_batches, args.device, args.pad_to)
        path = write_result(
            OUT / f"step1_{method}{suffix}.json",
            {"step": "03-moe step1", "data": data_info, "settings": settings, **runs[method]},
        )
        print(f"Wrote {path}")

    print(f"\n{'method':>6} {'val loss':>9} {'MaxVio':>7} {'min share':>10} {'max share':>10}")
    for method, run in runs.items():
        shares = [s for row in run["val_load"] for s in row]
        print(
            f"{method:>6} {run['val_loss']:>9.4f} {run['val_max_violation']:>7.3f} "
            f"{min(shares):>10.3f} {max(shares):>10.3f}"
        )

    checks, criteria = {}, {}  # the course's checks for this step; its success criterion 8
    label = "not run at small size" if SMALL else None
    if "bias" in runs:
        bias = runs["bias"]
        shares = [s for row in bias["val_load"] for s in row]
        moved = max(abs(b) for row in bias["expert_bias"] for b in row)
        checks["bias_no_aux_in_gradient"] = (
            not bias["first_step"]["aux_loss_has_gradient"]
            and bias["first_step"]["training_loss_equals_lm_loss"]
        )
        checks["bias_moved"] = moved > 0
        checks["bias_balanced"] = (
            BALANCED_RANGE[0] <= min(shares) and max(shares) <= BALANCED_RANGE[1]
        )
        print(
            f"\nCheck {'passed' if checks['bias_no_aux_in_gradient'] else 'FAILED'}: with bias "
            f"balancing the balancing loss has no gradient and the training loss is the "
            f"language-model loss alone."
        )
        print(
            f"Check {'passed' if checks['bias_moved'] else 'FAILED'}: the biases moved, "
            f"the largest to {moved:.3f}."
        )
        print(
            f"Check {label or ('passed' if checks['bias_balanced'] else 'FAILED')}: with bias "
            f"balancing every expert gets between {min(shares):.3f} and {max(shares):.3f} of "
            f"the validation tokens (needs {BALANCED_RANGE[0]} to {BALANCED_RANGE[1]})."
        )
    if "bias" in runs and "aux" in runs:
        gap = runs["bias"]["val_loss"] - runs["aux"]["val_loss"]
        criteria["similar_loss"] = abs(gap) <= SIMILAR_LOSS
        criteria["bias_flatter_than_aux"] = (
            runs["bias"]["val_max_violation"] < runs["aux"]["val_max_violation"]
        )
        print(
            f"Criterion {label or ('met' if criteria['similar_loss'] else 'NOT met')}: bias "
            f"minus aux validation loss is {gap:+.4f} (needs within {SIMILAR_LOSS})."
        )
        print(
            f"Criterion {label or ('met' if criteria['bias_flatter_than_aux'] else 'NOT met')}: "
            f"MaxVio {runs['bias']['val_max_violation']:.3f} with bias against "
            f"{runs['aux']['val_max_violation']:.3f} with aux."
        )

    if len(runs) > 1:
        histograms(runs, OUT / f"step1_load_histograms{suffix}.png")
        curves(runs, OUT / f"step1_training{suffix}.png")
        path = write_result(
            OUT / f"step1_balance{suffix}.json",
            {
                "step": "03-moe step1",
                "checks": checks,
                "criterion_8": criteria,
                "summary": {
                    m: {
                        "val_loss": r["val_loss"],
                        "val_max_violation": r["val_max_violation"],
                        "val_max_violation_per_layer": r["val_max_violation_per_layer"],
                        "min_share": min(s for row in r["val_load"] for s in row),
                        "max_share": max(s for row in r["val_load"] for s in row),
                        "train_seconds": r["train_seconds"],
                    }
                    for m, r in runs.items()
                },
                "data": data_info,
                "settings": settings,
                "seconds": time.perf_counter() - started,
            },
        )
        print(f"Wrote {path}")
    return 0 if SMALL or all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
