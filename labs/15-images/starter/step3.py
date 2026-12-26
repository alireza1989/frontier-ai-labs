# Same as solution/step3.py: nothing to write in this file.
"""Step 3: sample step 2's model at guidance 1, 2, 4 and 8, and watch variety collapse.

Run with ./run.sh step3 after step 2 (on MPS if the Mac has it, otherwise the CPU), or
pass --device cpu|mps|cuda. Writes step3_guidance.json, step3_guidance.png and
step3_steps_by_guidance.png.

Every guidance value starts from the same 1,000 noise images (100 per digit). Each set
is scored as in step 2: the classifier's accuracy, the Fréchet distance (FD) of its
features to the real test set's, and diversity, the mean pixel distance between two
samples of the same digit (metrics.py). The guidance sweep uses 32 Euler steps. The
same sweep at 1, 2, 4 and 8 steps as well gives the grid of samples by steps and
guidance that the course asks for.

Check: as guidance rises, samples of one digit look more alike, so diversity falls at
every step from 1 to 2 to 4 to 8. Where it falls below the diversity of real digits is
printed, and the figure shows it.
"""

from __future__ import annotations

import argparse
import os
import time

import torch

from flab import plot, results_dir, seed_everything, write_result

from .shared import (
    add_device_argument,
    eval_noise,
    generate,
    grid,
    load_dit,
    memory_gb,
    reference,
    score,
    work_dir,
)

OUT = results_dir(__package__)
WORK = work_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"

GUIDANCE = (1.0, 2.0, 4.0, 8.0)
PER_CLASS = 10 if SMALL else 100
SAMPLE_STEPS = 32
STEP_COUNTS = (1, 2, 4, 8, 32)  # for the grid by steps and guidance
SHOWN = (2, 7)  # the digits whose samples the figure shows
SEED = 0


def figure(rows, samples, labels, real, path):
    import matplotlib.pyplot as plt

    plot.use_style()
    fig = plt.figure(figsize=(13, 7.5))
    g = [r["guidance"] for r in rows]
    panels = [
        ("accuracy", "samples read as their digit", "Classifier accuracy", real["accuracy"]),
        ("fd", "Fréchet distance to real test digits", "FD (lower is better)", real["fd"]),
        ("diversity", "mean distance between two samples", "Diversity", real["diversity"]),
    ]
    for i, (key, ylabel, title, real_value) in enumerate(panels):
        ax = fig.add_subplot(2, 3, i + 1)
        ax.plot(g, [r[key] for r in rows], marker="o", color=plot.COLORS[0])
        ax.axhline(real_value, color=plot.INK_SECONDARY, linewidth=1, linestyle="--")
        ax.annotate(
            "real digits",
            (g[-1], real_value),
            textcoords="offset points",
            xytext=(-4, 4),
            ha="right",
            color=plot.INK_SECONDARY,
            fontsize=9,
        )
        ax.set_xscale("log", base=2)
        ax.set_xticks(g, [f"{x:g}" for x in g])
        ax.set_xlabel("guidance")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    ax = fig.add_subplot(2, 1, 2)
    per_digit = 8
    picks = [samples[r][labels == d][:per_digit] for r in range(len(rows)) for d in SHOWN]
    tiles = torch.cat(picks)
    ax.imshow(grid(tiles, len(rows), per_digit * len(SHOWN)), cmap="gray_r", vmin=0, vmax=1)
    ax.set_yticks([15 + 30 * i for i in range(len(rows))], [f"guidance {x:g}" for x in g])
    ax.set_xticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(
        f"The same noise at each guidance: {per_digit} samples of digit {SHOWN[0]}, "
        f"then {per_digit} of digit {SHOWN[1]}"
    )
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


def steps_by_guidance_figure(samples, cells, per_class, path):
    """One panel per (steps, guidance) pair: one sample of each digit, the same noise in
    every panel, with that pair's FD."""
    import matplotlib.pyplot as plt

    plot.use_style()
    fig, axes = plt.subplots(
        len(STEP_COUNTS),
        len(GUIDANCE),
        figsize=(3.0 * len(GUIDANCE), 1.55 * len(STEP_COUNTS) + 0.8),
    )
    first = torch.arange(10) * per_class  # the first sample of each digit
    fds = {(c["steps"], c["guidance"]): c["fd"] for c in cells}
    for i, n in enumerate(STEP_COUNTS):
        for j, g in enumerate(GUIDANCE):
            ax = axes[i, j]
            ax.imshow(grid(samples[n, g][first], 2, 5), cmap="gray_r", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(f"FD {fds[n, g]:.2f}", fontsize=9, color=plot.INK_SECONDARY)
            if j == 0:
                ax.set_ylabel(f"{n} step{'s' if n > 1 else ''}")
            if i == len(STEP_COUNTS) - 1:
                ax.set_xlabel(f"guidance {g:g}")
    fig.suptitle("Samples by Euler steps (rows) and guidance (columns), from the same noise")
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_device_argument(parser)
    device = parser.parse_args().device
    started = time.perf_counter()
    seed_everything(SEED)

    model, model_steps = load_dit(WORK, device)
    ref = reference(WORK, device, PER_CLASS)
    noise, labels = eval_noise(PER_CLASS)
    print(f"Device {device}. {len(labels)} samples per guidance value, {SAMPLE_STEPS} steps.")
    header = ("guidance", "accuracy", "FD", "diversity", "of real", "seconds")
    print("\n" + " ".join(f"{h:>{w}}" for h, w in zip(header, (8, 9, 7, 10, 8, 8), strict=True)))
    rows, samples = [], []
    for g in GUIDANCE:
        t0 = time.perf_counter()
        images = generate(model, noise, labels, SAMPLE_STEPS, g, device)
        seconds = time.perf_counter() - t0
        row = {"guidance": g, **score(images, labels, ref), "seconds": seconds}
        rows.append(row)
        samples.append(images)
        print(
            f"{g:>8g} {row['accuracy']:>9.1%} {row['fd']:>7.2f} {row['diversity']:>10.2f} "
            f"{row['diversity_vs_real']:>8.0%} {seconds:>8.1f}"
        )
    r = ref.real
    print(f"{'real':>8} {r['accuracy']:>9.1%} {r['fd']:>7.2f} {r['diversity']:>10.2f} {1:>8.0%}")

    divs = [row["diversity"] for row in rows]
    falls = all(b < a for a, b in zip(divs, divs[1:], strict=False))
    below = [row["guidance"] for row in rows if row["diversity"] < r["diversity"]]
    label = "not run at small size" if SMALL else ("passed" if falls else "FAILED")
    print(
        f"\nCheck {label}: diversity falls at every step up in guidance: "
        + " -> ".join(f"{d:.2f}" for d in divs)
        + "."
    )
    print(
        "Diversity is below that of real digits from guidance "
        + (f"{below[0]:g} on." if below else "... never, at these values.")
    )

    # The grid by steps and guidance: every pair, from the same noise.
    print(f"\nFD by Euler steps (rows) and guidance (columns), {len(labels)} samples each:")
    print(f"{'steps':>6} " + " ".join(f"{g:>7g}" for g in GUIDANCE))
    by_steps, grid_samples = [], {}
    for n in STEP_COUNTS:
        line = []
        for g, row, images in zip(GUIDANCE, rows, samples, strict=True):
            if n == SAMPLE_STEPS:
                cell, out = {k: row[k] for k in ("accuracy", "fd", "diversity")}, images
            else:
                out = generate(model, noise, labels, n, g, device)
                cell = {
                    k: v for k, v in score(out, labels, ref).items() if k != "diversity_vs_real"
                }
            by_steps.append({"steps": n, "guidance": g, **cell})
            grid_samples[n, g] = out
            line.append(cell["fd"])
        print(f"{n:>6} " + " ".join(f"{fd:>7.2f}" for fd in line))

    figure(rows, samples, labels, r, OUT / "step3_guidance.png")
    steps_by_guidance_figure(grid_samples, by_steps, PER_CLASS, OUT / "step3_steps_by_guidance.png")
    path = write_result(
        OUT / "step3_guidance.json",
        {
            "step": "15-images step3",
            "device": device,
            "checks": {"diversity_falls_as_guidance_rises": bool(falls)},
            "rows": rows,
            "steps_by_guidance": by_steps,
            "real": r,
            "diversity_below_real_from_guidance": below[0] if below else None,
            "classifier_test_accuracy": ref.test_accuracy,
            "mps_memory_gb": memory_gb(device),
            "seconds": time.perf_counter() - started,
            "settings": {
                "guidance": list(GUIDANCE),
                "per_class": PER_CLASS,
                "sample_steps": SAMPLE_STEPS,
                "step_counts": list(STEP_COUNTS),
                "model_trained_steps": model_steps,
                "seed": SEED,
            },
        },
    )
    print(f"Wrote {path}")
    return 0 if SMALL or falls else 1


if __name__ == "__main__":
    raise SystemExit(main())
