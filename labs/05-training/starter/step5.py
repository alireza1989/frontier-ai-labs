# Same as solution/step5.py: nothing to write in this file.
"""Step 5: Float8 training against bfloat16, in throughput and in the loss curve.

Run on a node with 2 to 4 H100s (or other GPUs with FP8: Hopper or Ada): ./run.sh step5.
Writes step5_float8.json and .png.

Three runs of 1,000 steps each with FSDP2 and torch.compile, on the same batches:

- bf16: the reference.
- float8: the same run with torchao's Float8Linear (tensorwise scaling) for the linear
  layers of every block, and the weights all-gathered in FP8.
- bf16 with another seed for the initial weights: how far two bfloat16 runs drift apart
  by chance. A Float8 curve is "close" if its gap to bf16 is about this size.

The course's check: the Float8 curve should track the bfloat16 one closely; a curve that
drifts away early means a scaling or configuration problem, not a real effect. Here
"closely" is my own threshold, written down before the run: the mean gap between the
smoothed training curves, after warm-up, at most twice the gap between the two bfloat16
seeds plus 0.01 nats, and the same for the last validation loss.
"""

from __future__ import annotations

import argparse

import numpy as np

from flab import results_dir, write_result

from .runs import SIZES, SMALL, add_device_args, launch, processes
from .step4 import run_name

OUT = results_dir(__package__)
SMOOTH = 20  # steps in the moving average of the training loss
TRACK_FACTOR, TRACK_FLOOR = 2.0, 0.01  # my threshold for "tracks closely" (see above)
MEASURE_FROM = 20  # the first steps include compilation; tokens/s starts here


def smooth(values: list[float], window: int = SMOOTH) -> np.ndarray:
    """Trailing moving average: point i is the mean of values[max(0, i-window+1) : i+1]."""
    v = np.asarray(values, dtype=np.float64)
    c = np.cumsum(np.insert(v, 0, 0.0))
    i = np.arange(1, len(v) + 1)
    lo = np.maximum(0, i - window)
    return (c[i] - c[lo]) / (i - lo)


def compare_curves(ref: list[float], other: list[float], seed: list[float], warmup: int) -> dict:
    """Gaps between smoothed training curves after the warm-up, in nats per token.

    Returns the mean and largest gap of `other` to `ref`, the same for `seed` (the second
    bfloat16 run) to `ref`, the step where `other` is furthest from `ref`, and whether
    `other` tracks `ref` by the threshold in this module's docstring.
    """
    r, o, s = smooth(ref)[warmup:], smooth(other)[warmup:], smooth(seed)[warmup:]
    gap, seed_gap = np.abs(o - r), np.abs(s - r)
    limit = TRACK_FACTOR * float(seed_gap.mean()) + TRACK_FLOOR
    return {
        "mean_gap": float(gap.mean()),
        "max_gap": float(gap.max()),
        "max_gap_step": int(warmup + gap.argmax() + 1),
        "seed_mean_gap": float(seed_gap.mean()),
        "seed_max_gap": float(seed_gap.max()),
        "limit": limit,
        "tracks": bool(gap.mean() <= limit),
    }


def plot(runs: dict, warmup: int, path) -> None:
    import matplotlib.pyplot as plt

    from flab import plot as fplot

    fplot.use_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ref = smooth(runs["bf16"]["train_loss"])
    for color, (label, rec) in zip(fplot.COLORS, runs.items(), strict=False):
        curve = smooth(rec["train_loss"])
        steps = np.arange(1, len(curve) + 1)
        ax1.plot(steps, curve, color=color, label=label)
        val = rec["val_loss"]
        ax1.scatter([v["step"] for v in val], [v["val_loss"] for v in val], color=color, s=12)
        if label != "bf16":
            ax2.plot(steps[warmup:], (curve - ref)[warmup:], color=color, label=f"{label} - bf16")
    ax1.set_xlabel("step")
    ax1.set_ylabel("loss (nats per token)")
    ax1.set_title(f"Training loss ({SMOOTH}-step mean), validation dots")
    ax1.legend()
    ax2.axhline(0, color=fplot.INK_SECONDARY, linewidth=1)
    ax2.set_xlabel("step")
    ax2.set_ylabel("difference in smoothed loss (nats)")
    ax2.set_title("Gap to the bf16 run")
    ax2.legend()
    fplot.save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_device_args(parser)
    args = parser.parse_args()
    gpus, device = processes(args, "step 5")
    s = SIZES
    common = dict(
        model=s.model,
        seq=s.seq,
        micro_batch=s.micro_batch,
        layout="fsdp",
        steps=s.curve_steps,
        warmup=s.curve_warmup,
        measure_from=min(MEASURE_FROM, s.curve_steps - 1),
        eval_every=s.eval_every,
        eval_windows=s.eval_windows,
        **device,
    )
    runs = {
        "bf16": launch(__package__, run_name("fsdp", "none") + "-curve", gpus, **common),
        "float8": launch(
            __package__,
            run_name("fsdp", "none", "float8") + "-curve",
            gpus,
            **common,
            precision="float8",
        ),
        "bf16 seed 1": launch(
            __package__, run_name("fsdp", "none", seed=1) + "-curve", gpus, **common, seed=1
        ),
    }
    curves = compare_curves(
        runs["bf16"]["train_loss"],
        runs["float8"]["train_loss"],
        runs["bf16 seed 1"]["train_loss"],
        s.curve_warmup,
    )
    last = {k: r["val_loss"][-1]["val_loss"] for k, r in runs.items()}
    val_gap, val_seed_gap = (
        abs(last["float8"] - last["bf16"]),
        abs(last["bf16 seed 1"] - last["bf16"]),
    )
    val_limit = TRACK_FACTOR * val_seed_gap + TRACK_FLOOR
    speedup = runs["float8"]["tokens_per_s"] / runs["bf16"]["tokens_per_s"]
    checks = [
        {
            "check": "Float8 training curve tracks bf16 (mean gap after warm-up)",
            "passed": curves["tracks"],
            "detail": f"mean gap {curves['mean_gap']:.4f}, limit {curves['limit']:.4f} "
            f"(bf16 seed gap {curves['seed_mean_gap']:.4f}); largest gap "
            f"{curves['max_gap']:.4f} at step {curves['max_gap_step']}",
        },
        {
            "check": "Float8 last validation loss within the same limit",
            "passed": val_gap <= val_limit,
            "detail": f"{last['float8']:.4f} against {last['bf16']:.4f} (gap {val_gap:.4f}, "
            f"limit {val_limit:.4f})",
        },
    ]
    rows = {
        k: {
            "tokens_per_s": r["tokens_per_s"],
            "tokens_per_s_per_gpu": r["tokens_per_s_per_gpu"],
            "median_step_s": r["median_step_s"],
            "timed_steps": r["timed_steps"],
            "peak_allocated_gb": max(r["peak_allocated_bytes"]) / 1e9,
            "last_val_loss": last[k],
            "gpu": r["gpu"],
        }
        for k, r in runs.items()
    }
    print(f"\n{'run':<14} {'tokens/s/GPU':>13} {'peak GB':>8} {'last val':>9}")
    for k, row in rows.items():
        print(
            f"{k:<14} {row['tokens_per_s_per_gpu']:>13,.0f} {row['peak_allocated_gb']:>8.2f} "
            f"{row['last_val_loss']:>9.4f}"
        )
    print(f"Float8 / bf16 tokens per second: {speedup:.3f}")
    for c in checks:
        print(f"[{'pass' if c['passed'] else 'FAIL'}] {c['check']}: {c['detail']}")
    result = {
        "small": SMALL,
        "gpus": gpus,
        "device": args.device,
        "sizes": s.__dict__,
        "settings": common,
        "float8_recipe": "torchao Float8Linear, tensorwise dynamic scaling, FP8 all-gather "
        "under FSDP2, blocks' linear layers only (output head in bf16)",
        "threshold": {"smooth_steps": SMOOTH, "factor": TRACK_FACTOR, "floor": TRACK_FLOOR},
        "rows": rows,
        "float8_speedup": speedup,
        "curves": curves,
        "checks": checks,
        "runs": runs,
    }
    path = write_result(OUT / "step5_float8.json", result)
    plot(runs, s.curve_warmup, OUT / "step5_float8.png")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
