# Same as solution/step4.py: nothing to write in this file.
"""Step 4: distil step 2's model into a student that samples in 2 steps instead of 32.

Run with ./run.sh step4 after step 2 (on MPS if the Mac has it, otherwise the CPU), or
pass --device cpu|mps|cuda. Writes step4_distill.json and .png.

1. Targets: the teacher (step 2's model, guidance 2) turns 20,000 noise images, 2,000
   per digit, into samples with 32 Euler steps. Guidance 2 is a mild setting; step 3
   shows how it compares with the others. These noises are drawn separately from the
   ones the evaluation uses.
2. Student: a copy of the teacher's weights, trained for 3,000 steps of 128 pairs to
   land on the teacher's sample from the same noise and label in 2 Euler steps
   (distill.py). Adam at 1e-4, falling to zero along a cosine after a 100-step warm-up.
   The student runs without guidance: the targets already have it.
3. Comparison, on the 1,000 evaluation noises of steps 2 and 3 (100 per digit): the
   teacher at 32 steps, the teacher at 2 steps and the student at 2 steps, each scored
   as in step 2, plus the mean squared pixel distance to the teacher's 32-step samples
   and the time to make 1,000 samples. The teacher's 32-step row is the guidance-2 row
   of step 3, sampled again. Each row also gets its mean ink, the average pixel on a
   scale from 0 (blank) to 1 (full stroke), against the same real digits as step 2's
   baseline: guidance makes strokes bolder, and ink measures how much.

Check: the 2-step student has a lower FD than the teacher run at 2 steps, so the
distillation bought something; how close it gets to the teacher at 32 steps is printed.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import time

import torch

from flab import plot, results_dir, seed_everything, write_result

from .data import load_mnist
from .distill import distill_loss, student_sample
from .shared import (
    REAL_SEED,
    add_device_argument,
    eval_noise,
    generate,
    grid,
    load_dit,
    memory_gb,
    pick_per_class,
    reference,
    score,
    work_dir,
)

OUT = results_dir(__package__)
WORK = work_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"

TEACHER_GUIDANCE = 2.0
TEACHER_STEPS = 32
STUDENT_STEPS = 2
if SMALL:  # seconds on any CPU
    PAIRS_PER_CLASS, TRAIN_STEPS, BATCH, WARMUP, PER_CLASS = 4, 10, 8, 2, 10
else:  # about 20 minutes on an M1 Pro (MPS)
    PAIRS_PER_CLASS, TRAIN_STEPS, BATCH, WARMUP, PER_CLASS = 2000, 3000, 128, 100, 100
LR = 1e-4
TRAIN_NOISE_SEED = 3  # eval_noise uses its own seed, so the two sets are different
SEED = 0


def sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def timed(fn, device):
    sync(device)
    t0 = time.perf_counter()
    out = fn()
    sync(device)
    return out, time.perf_counter() - t0


def ink(images: torch.Tensor) -> float:
    """Mean pixel on a scale from 0 (blank) to 1 (full stroke); images are in [-1, 1]."""
    return float(((images + 1) / 2).mean())


def figure(losses, rows, samples, per_class, path):
    import matplotlib.pyplot as plt

    plot.use_style()
    fig = plt.figure(figsize=(13, 6.8))
    panels = fig.add_gridspec(len(samples), 2, width_ratios=(1, 1.7))
    ax = fig.add_subplot(panels[:, 0])
    every = max(1, len(losses) // 60)
    xs = list(range(every, len(losses) + 1, every))
    ax.plot(xs, [sum(losses[x - every : x]) / every for x in xs], color=plot.COLORS[0])
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("squared distance to the teacher's sample")
    ax.set_title("Distillation loss")
    # The samples come digit by digit: the first two of each digit, in two rows of ten.
    idx = torch.cat([torch.arange(10) * per_class + i for i in range(2)])
    for i, (row, images) in enumerate(zip(rows, samples, strict=True)):
        ax = fig.add_subplot(panels[i, 1])
        ax.imshow(grid(images[idx], 2, 10), cmap="gray_r", vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"{row['name']}: FD {row['fd']:.2f}, ink {row['ink']:.3f}", loc="left")
    fig.suptitle("Distillation, and two samples of each digit from the same noise in each panel")
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_device_argument(parser)
    device = parser.parse_args().device
    started = time.perf_counter()
    seed_everything(SEED)

    teacher, teacher_steps = load_dit(WORK, device)
    ref = reference(WORK, device, PER_CLASS)

    # 1. The teacher's 32-step samples, the student's targets.
    gen = torch.Generator().manual_seed(TRAIN_NOISE_SEED)
    labels = torch.arange(10).repeat_interleave(PAIRS_PER_CLASS)
    noise = torch.randn(len(labels), 1, 28, 28, generator=gen)
    targets, target_seconds = timed(
        lambda: generate(teacher, noise, labels, TEACHER_STEPS, TEACHER_GUIDANCE, device),
        device,
    )
    print(
        f"Device {device}. Teacher made {len(labels):,} targets ({TEACHER_STEPS} steps, "
        f"guidance {TEACHER_GUIDANCE:g}) in {target_seconds / 60:.1f} min."
    )

    # 2. Train the student from the teacher's weights.
    student = copy.deepcopy(teacher).requires_grad_(True).train()
    opt = torch.optim.Adam(student.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            min(1.0, (s + 1) / WARMUP)
            * 0.5
            * (1 + math.cos(math.pi * min(s, TRAIN_STEPS) / TRAIN_STEPS))
        ),
    )
    noise_d, labels_d, targets_d = noise.to(device), labels.to(device), targets.to(device)
    losses, train_started = [], time.perf_counter()
    for step in range(1, TRAIN_STEPS + 1):
        idx = torch.randint(0, len(labels), (BATCH,), device=device)
        loss = distill_loss(student, noise_d[idx], labels_d[idx], targets_d[idx], STUDENT_STEPS)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % max(1, TRAIN_STEPS // 6) == 0:
            print(
                f"step {step:5d}: loss {sum(losses[-100:]) / len(losses[-100:]):.4f}, "
                f"{(time.perf_counter() - train_started) / 60:.1f} min"
            )
    train_seconds = time.perf_counter() - train_started
    student.eval().requires_grad_(False)

    # 3. Compare on the evaluation noise.
    eval_x0, eval_labels = eval_noise(PER_CLASS)

    @torch.no_grad()
    def student_images():
        out = []
        for i in range(0, len(eval_x0), 500):
            x0, y = eval_x0[i : i + 500].to(device), eval_labels[i : i + 500].to(device)
            out.append(student_sample(student, x0, y, STUDENT_STEPS).clamp(-1, 1).cpu())
        return torch.cat(out)

    runs = [
        (
            f"teacher, {TEACHER_STEPS} steps",
            TEACHER_STEPS * 2,
            lambda: generate(
                teacher, eval_x0, eval_labels, TEACHER_STEPS, TEACHER_GUIDANCE, device
            ),
        ),
        (
            f"teacher, {STUDENT_STEPS} steps",
            STUDENT_STEPS * 2,
            lambda: generate(
                teacher, eval_x0, eval_labels, STUDENT_STEPS, TEACHER_GUIDANCE, device
            ),
        ),
        (f"student, {STUDENT_STEPS} steps", STUDENT_STEPS, student_images),
    ]
    rows, samples = [], []
    for name, calls, fn in runs:
        images, seconds = timed(fn, device)
        samples.append(images)
        rows.append(
            {
                "name": name,
                "network_calls_per_sample": calls,
                **score(images, eval_labels, ref),
                "ink": ink(images),
                "seconds_per_1000": seconds * 1000 / len(eval_labels),
            }
        )
    for row, images in zip(rows, samples, strict=True):
        row["mse_to_teacher_32"] = float(((images - samples[0]) ** 2).mean())

    test_images, test_labels = load_mnist("test")
    real_ink = ink(test_images[pick_per_class(test_labels, PER_CLASS, REAL_SEED)])

    header = ("", "calls", "accuracy", "FD", "diversity", "ink", "MSE to 32", "s/1000")
    widths = (18, 6, 9, 7, 10, 6, 10, 7)
    print("\n" + " ".join(f"{h:>{w}}" for h, w in zip(header, widths, strict=True)))
    for r in rows:
        print(
            f"{r['name']:>18} {r['network_calls_per_sample']:>6} {r['accuracy']:>9.1%} "
            f"{r['fd']:>7.2f} {r['diversity']:>10.2f} {r['ink']:>6.3f} "
            f"{r['mse_to_teacher_32']:>10.4f} {r['seconds_per_1000']:>7.2f}"
        )
    real = ref.real
    print(
        f"{'real digits':>18} {'':>6} {real['accuracy']:>9.1%} {real['fd']:>7.2f} "
        f"{real['diversity']:>10.2f} {real_ink:>6.3f}"
    )

    t32, t2, s2 = rows
    passed = s2["fd"] < t2["fd"]
    label = "not run at small size" if SMALL else ("passed" if passed else "FAILED")
    print(
        f"\nCheck {label}: the 2-step student's FD is {s2['fd']:.2f}, against "
        f"{t2['fd']:.2f} for the teacher at 2 steps and {t32['fd']:.2f} at 32 steps."
    )

    figure(losses, rows, samples, PER_CLASS, OUT / "step4_distill.png")
    path = write_result(
        OUT / "step4_distill.json",
        {
            "step": "15-images step4",
            "device": device,
            "checks": {"student_beats_teacher_at_2_steps": bool(passed)},
            "rows": rows,
            "real": {**ref.real, "ink": real_ink},
            "classifier_test_accuracy": ref.test_accuracy,
            "loss_every_100_steps": [
                sum(losses[i : i + 100]) / len(losses[i : i + 100])
                for i in range(0, len(losses), 100)
            ],
            "target_seconds": target_seconds,
            "train_seconds": train_seconds,
            "seconds_per_step": train_seconds / TRAIN_STEPS,
            "mps_memory_gb": memory_gb(device),
            "seconds": time.perf_counter() - started,
            "settings": {
                "teacher_guidance": TEACHER_GUIDANCE,
                "teacher_steps": TEACHER_STEPS,
                "student_steps": STUDENT_STEPS,
                "pairs": len(labels),
                "train_steps": TRAIN_STEPS,
                "batch": BATCH,
                "lr": LR,
                "warmup": WARMUP,
                "per_class": PER_CLASS,
                "model_trained_steps": teacher_steps,
                "seed": SEED,
                "train_noise_seed": TRAIN_NOISE_SEED,
            },
        },
    )
    print(f"Wrote {path}")
    return 0 if SMALL or passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
