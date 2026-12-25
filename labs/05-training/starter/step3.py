# Same as solution/step3.py: nothing to write in this file.
"""Step 3: Muon against AdamW on TinyStories, with the same tuning budget for each.

Run with ./run.sh step3 (on MPS if the Mac has it, otherwise the CPU), or pass
--device cpu|mps|cuda. Writes step3_muon_vs_adamw_<device>.json and .png.

The comparison has two parts:

1. Tuning. Each optimizer gets the same number of runs: one per learning rate in its
   grid, all at SWEEP_STEPS steps. The lowest validation loss picks its learning rate.
2. Budgets. With its learning rate fixed, each optimizer trains again at a shorter and
   a longer step budget. Every run has its own full schedule (warm-up, then decay to
   zero), so every point is a finished run, not the middle of one.

The speedup compares the steps each optimizer needs to reach the same loss: the
final loss of the weaker optimizer at the longest budget. The stronger one reaches
it in fewer steps, found by interpolating its finished runs in log(steps).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import torch

from flab import plot, results_dir, write_result

from .data import fixed_windows, load_bytes
from .gpt import GPT, GPTConfig
from .muon import split_params
from .train import MUON_AUX_LR_RATIO, RunConfig, RunResult, train

# results/ for a full run of the solution, outputs/ (gitignored) otherwise.
OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"

if SMALL:  # a few seconds on any CPU, to check the code runs end to end
    MODEL = GPTConfig(seq=64, d_model=64, layers=2, heads=2)
    BATCH, SWEEP_STEPS, BUDGETS, EVAL_EVERY = 8, 30, (15, 30, 60), 15
    LRS = {"adamw": (2e-3, 8e-3), "muon": (0.02, 0.08)}
    TRAIN_BYTES, VAL_BYTES, VAL_WINDOWS = 2_000_000, 200_000, 16
else:  # about an hour on an M1 Pro (MPS)
    MODEL = GPTConfig()  # 6 layers, d_model 384, 512-byte windows: 11M parameters
    BATCH, SWEEP_STEPS, BUDGETS, EVAL_EVERY = 16, 1000, (500, 1000, 2000), 100
    LRS = {"adamw": (5e-4, 1e-3, 2e-3, 4e-3), "muon": (0.005, 0.01, 0.02, 0.04)}
    TRAIN_BYTES, VAL_BYTES, VAL_WINDOWS = 60_000_000, 2_000_000, 64

OPTIMIZERS = ("adamw", "muon")
NAMES = {"adamw": "AdamW", "muon": "Muon"}
FAIR_RANGE = (1.1, 1.4)  # the course's fair-comparison range for Muon's speedup


def steps_to_reach(points: list[tuple[int, float]], target: float) -> float | None:
    """Steps needed to reach `target` loss, interpolating finished runs in log(steps).

    `points` are (steps, final loss) for runs of increasing length. Returns None if even
    the shortest run is already below the target (the answer is below the shortest
    budget) or no run reaches it.
    """
    points = sorted(points)
    if points[0][1] <= target:
        return None
    for (s0, l0), (s1, l1) in zip(points, points[1:], strict=False):
        if l1 <= target:
            frac = (l0 - target) / (l0 - l1)
            return math.exp(math.log(s0) + frac * (math.log(s1) - math.log(s0)))
    return None


def param_split_check() -> dict:
    """Muon gets only the hidden matrices; embeddings, head and gains stay on AdamW."""
    model = GPT(MODEL)
    hidden, rest = split_params(model)
    names = {id(p): n for n, p in model.named_parameters()}
    hidden_names = [names[id(p)] for p in hidden]
    rest_names = [names[id(p)] for p in rest]
    ok = all(
        n.startswith("blocks.") and p.ndim == 2 for n, p in zip(hidden_names, hidden, strict=True)
    )
    ok &= {"tok_emb.weight", "pos_emb.weight", "head.weight"} <= set(rest_names)
    ok &= all(names[id(p)].endswith("norm.weight") for p in rest if p.ndim == 1)
    return {
        "muon_params": sum(p.numel() for p in hidden),
        "adamw_params": sum(p.numel() for p in rest),
        "adamw_tensors": rest_names,
        "passed": bool(ok) and len(hidden) + len(rest) == len(list(model.parameters())),
    }


def run(opt: str, lr: float, steps: int, train_data, val, device) -> RunResult:
    print(f"\n{NAMES[opt]}, lr {lr:g}, {steps} steps")
    cfg = RunConfig(opt, lr, steps, batch=BATCH, eval_every=EVAL_EVERY)
    result = train(cfg, MODEL, train_data, val, device)
    ms = result.seconds_per_step * 1000
    print(f"   final val loss {result.final_val_loss:.4f}, {ms:.0f} ms per training step")
    return result


def summary(r: RunResult) -> dict:
    return {
        "optimizer": r.config.optimizer,
        "lr": r.config.lr,
        "steps": r.config.steps,
        "final_val_loss": r.final_val_loss if math.isfinite(r.final_val_loss) else None,
        "diverged": r.diverged,
        "seconds_per_step": r.seconds_per_step,
        "curve": {"step": r.steps, "val_loss": r.val_loss, "train_loss": r.train_loss},
    }


def same_tuning_budget(sweep: dict[str, list[dict]], budget_runs: dict[str, dict]) -> bool:
    """Did both optimizers get the same tuning budget? Takes run summaries, as saved.

    True if each optimizer had the same number of tuning runs, all set to the same
    number of steps, and runs at the same step budgets, and every run either
    reached its last step or was stopped because it diverged (a diverged run still
    used up a tuning slot). Working from the summaries means the check can be
    repeated on a saved result file.
    """
    runs = {opt: list(sweep[opt]) + list(budget_runs[opt].values()) for opt in sweep}
    finished = all(
        r["diverged"] or (r["curve"]["step"] and r["curve"]["step"][-1] == r["steps"])
        for opt_runs in runs.values()
        for r in opt_runs
    )
    return (
        len({len(sweep[opt]) for opt in sweep}) == 1
        and len({r["steps"] for opt in sweep for r in sweep[opt]}) == 1
        and len({tuple(sorted(budget_runs[opt], key=int)) for opt in budget_runs}) == 1
        and all(r["steps"] == int(s) for opt in budget_runs for s, r in budget_runs[opt].items())
        and finished
    )


def draw(sweep, budget_runs, best, target, path) -> None:
    import matplotlib.pyplot as plt

    plot.use_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 4.0))
    longest = max(BUDGETS)
    for color, opt in zip(plot.COLORS, OPTIMIZERS, strict=False):
        r = budget_runs[opt][longest]
        ax1.plot(r.steps, r.val_loss, color=color, label=f"{NAMES[opt]} (lr {best[opt]:g})")
        pts = sorted((s, budget_runs[opt][s].final_val_loss) for s in BUDGETS)
        ax2.plot(*zip(*pts, strict=True), marker="o", color=color, label=NAMES[opt])
        lrs = [r.config.lr for r in sweep[opt] if not r.diverged]
        losses = [r.final_val_loss for r in sweep[opt] if not r.diverged]
        ax3.plot(lrs, losses, marker="o", color=color, label=NAMES[opt])
    ax1.set_title(f"Validation loss, {longest}-step runs")
    ax1.set_xlabel("step")
    ax1.set_ylabel("loss (nats per byte)")
    ax1.set_ylim(top=min(2.5, ax1.get_ylim()[1]))
    ax1.legend()
    ax2.axhline(target, color=plot.INK_SECONDARY, linewidth=1, linestyle="--")
    ax2.annotate(
        "target",
        (1.0, target),
        xycoords=ax2.get_yaxis_transform(),
        ha="left",
        va="center",
        fontsize=8,
        color=plot.INK_SECONDARY,
        xytext=(3, 0),
        textcoords="offset points",
    )
    ax2.set_xscale("log")
    ax2.set_xticks(BUDGETS, [str(b) for b in BUDGETS])
    ax2.minorticks_off()
    ax2.set_title("Final loss of each finished run")
    ax2.set_xlabel("steps in the run (log scale)")
    ax2.set_ylabel("final validation loss")
    ax2.legend()
    ax3.set_xscale("log")
    ax3.set_title(f"Tuning: {len(LRS['adamw'])} runs each, {SWEEP_STEPS} steps")
    ax3.set_xlabel("learning rate (log scale)")
    ax3.set_ylabel("final validation loss")
    ax3.legend()
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default = "cpu"
    if torch.cuda.is_available():
        default = "cuda"
    elif torch.backends.mps.is_available():
        default = "mps"
    # cuda works in the code but hasn't been run: on Linux, uv sync installs a
    # CPU-only torch, so a CUDA run needs a CUDA build of torch first.
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default=default)
    device = parser.parse_args().device
    started = time.perf_counter()

    n_runs = sum(len(v) for v in LRS.values()) + len(OPTIMIZERS) * (len(BUDGETS) - 1)
    total = sum(len(v) for v in LRS.values()) * SWEEP_STEPS + len(OPTIMIZERS) * (
        sum(BUDGETS) - SWEEP_STEPS
    )
    print(f"Device {device}. {n_runs} runs, {total:,} training steps in all.")
    split = param_split_check()
    print(
        f"Parameter split: Muon {split['muon_params']:,} (hidden matrices), AdamW "
        f"{split['adamw_params']:,} ({', '.join(split['adamw_tensors'][:3])}, ... norm gains)."
    )

    train_data = load_bytes("train", TRAIN_BYTES)
    val = fixed_windows(load_bytes("validation", VAL_BYTES), MODEL.seq, VAL_WINDOWS)

    # 1. Tuning: the same number of runs for each optimizer.
    sweep = {
        opt: [run(opt, lr, SWEEP_STEPS, train_data, val, device) for lr in LRS[opt]]
        for opt in OPTIMIZERS
    }
    best = {opt: min(sweep[opt], key=lambda r: r.final_val_loss).config.lr for opt in OPTIMIZERS}
    edge = {opt: best[opt] in (min(LRS[opt]), max(LRS[opt])) for opt in OPTIMIZERS}

    # 2. Budgets: each optimizer at its best learning rate, at every step budget.
    budget_runs = {opt: {} for opt in OPTIMIZERS}
    for opt in OPTIMIZERS:
        for steps in BUDGETS:
            if steps == SWEEP_STEPS:
                budget_runs[opt][steps] = next(r for r in sweep[opt] if r.config.lr == best[opt])
            else:
                budget_runs[opt][steps] = run(opt, best[opt], steps, train_data, val, device)

    longest = max(BUDGETS)
    finals = {opt: budget_runs[opt][longest].final_val_loss for opt in OPTIMIZERS}
    weaker = max(OPTIMIZERS, key=lambda o: finals[o])
    stronger = "muon" if weaker == "adamw" else "adamw"
    target = finals[weaker]
    points = [(s, budget_runs[stronger][s].final_val_loss) for s in BUDGETS]
    needed = steps_to_reach(points, target)
    sps = {opt: budget_runs[opt][longest].seconds_per_step for opt in OPTIMIZERS}
    if needed is None:
        steps_speedup = time_speedup = None
        note = (
            f"{NAMES[stronger]}'s shortest run already beats the target; speedup is at least "
            f"{longest / min(BUDGETS):.0f}x"
        )
    else:
        ratio = longest / needed  # how many times fewer steps the stronger one needs
        steps_speedup = ratio if stronger == "muon" else 1 / ratio
        muon_steps = needed if stronger == "muon" else longest
        adamw_steps = longest if stronger == "muon" else needed
        time_speedup = (adamw_steps * sps["adamw"]) / (muon_steps * sps["muon"])
        note = (
            f"{NAMES[stronger]} reaches {NAMES[weaker]}'s {longest}-step loss of {target:.4f} "
            f"in about {needed:.0f} steps"
        )

    print("\nTuning runs (final validation loss after", SWEEP_STEPS, "steps):")
    for opt in OPTIMIZERS:
        cells = "  ".join(f"lr {r.config.lr:g}: {r.final_val_loss:.4f}" for r in sweep[opt])
        print(f"   {NAMES[opt]:6} {cells}")
    for opt in OPTIMIZERS:
        if edge[opt]:
            print(f"   Note: {NAMES[opt]}'s best learning rate is at the edge of its grid.")
    print(
        f"\nBest runs at {longest} steps: "
        + ", ".join(
            f"{NAMES[o]} {finals[o]:.4f} (lr {best[o]:g}, {sps[o] * 1000:.0f} ms/step)"
            for o in OPTIMIZERS
        )
    )
    print(note + ".")
    if steps_speedup is not None:
        lo, hi = FAIR_RANGE
        where = (
            "inside" if lo <= steps_speedup <= hi else ("above" if steps_speedup > hi else "below")
        )
        print(
            f"Muon's speedup to the target loss: {steps_speedup:.2f}x in steps, "
            f"{time_speedup:.2f}x in wall-clock time (Muon's steps are slower). "
            f"The step speedup is {where} the {lo}-{hi}x fair-comparison range."
        )

    sweep_summaries = {opt: [summary(r) for r in sweep[opt]] for opt in OPTIMIZERS}
    budget_summaries = {
        opt: {str(s): summary(budget_runs[opt][s]) for s in BUDGETS} for opt in OPTIMIZERS
    }
    tuning_ok = same_tuning_budget(sweep_summaries, budget_summaries)
    print(
        f"\nCheck {'passed' if tuning_ok else 'FAILED'}: both optimizers had "
        f"{len(LRS['adamw'])} tuning runs of {SWEEP_STEPS} steps, then the same "
        f"{len(BUDGETS) - 1} extra budget runs, and every run went to its last step."
    )
    print(
        f"Check {'passed' if split['passed'] else 'FAILED'}: Muon trains only the 2D hidden "
        "matrices; the embeddings, the output head and the norm gains are on AdamW."
    )

    tag = f"{device}"
    draw(sweep, budget_runs, best, target, OUT / f"step3_muon_vs_adamw_{tag}.png")
    path = write_result(
        OUT / f"step3_muon_vs_adamw_{tag}.json",
        {
            "step": "step3",
            "device": device,
            "settings": {
                "model": vars(MODEL),
                "params": sum(p.numel() for p in GPT(MODEL).parameters()),
                "batch": BATCH,
                "tokens_per_step": BATCH * MODEL.seq,
                "tokenizer": "UTF-8 bytes (vocabulary 256)",
                "sweep_steps": SWEEP_STEPS,
                "budgets": BUDGETS,
                "lr_grids": LRS,
                "muon_aux_adamw_lr_ratio": MUON_AUX_LR_RATIO,
                "schedule": "linear warm-up over 5% of steps, then linear decay to 0",
                "weight_decay": 0,
                "train_bytes": TRAIN_BYTES,
                "val_windows": VAL_WINDOWS,
                "seed": 0,
            },
            "param_split": split,
            "sweep": sweep_summaries,
            "best_lr": best,
            "best_lr_at_grid_edge": edge,
            "budget_runs": budget_summaries,
            "target_loss": target,
            "target_from": weaker,
            "steps_to_target": {stronger: needed, weaker: longest},
            "speedup_steps": steps_speedup,
            "speedup_wall_clock": time_speedup,
            "fair_range": FAIR_RANGE,
            "note": note,
            "check_same_tuning_budget": tuning_ok,
            "elapsed_minutes": (time.perf_counter() - started) / 60,
        },
    )
    print(f"Wrote {path}")
    best_runs_ok = not any(budget_runs[o][s].diverged for o in OPTIMIZERS for s in BUDGETS)
    return 0 if tuning_ok and split["passed"] and best_runs_ok else 1


if __name__ == "__main__":
    sys.exit(main())
