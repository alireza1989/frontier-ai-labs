# Same as solution/step2.py: nothing to write in this file.
"""Step 2: a class-conditional DiT of about 10M parameters, trained with rectified flow
on MNIST, with classifier-free guidance.

Run with ./run.sh step2 (on MPS if the Mac has it, otherwise the CPU), or pass
--device cpu|mps|cuda. Writes step2_dit_mnist.json and .png, and saves the model in
outputs/work/ for steps 3 and 4.

1. The digit classifier every step scores samples with (metrics.py) is trained first,
   two passes over MNIST's 60,000 training images.
2. The DiT (dit.py) sees 4 x 4 patches, so a digit is 49 tokens. Each label is replaced
   by the null label 10% of the time, so the same network also learns the
   unconditional model that guidance needs.
3. Training: 12,000 steps of 128 images (about 26 passes over the data), AdamW at
   3e-4 after a 500-step warm-up. An exponential moving average (EMA) of the weights
   is kept and used for every sample; it averages out the last steps' noise. Its decay
   at step s is (1 + s) / (10 + s), capped at 0.9995, a cap 12,000 steps never reach:
   early on it follows the model closely, and at the end it averages over roughly the
   last 1,300 steps.
4. Every 2,000 steps, 200 samples at guidance 1 are scored, to show training progress.
   At the end, 1,000 samples (100 per digit, 32 Euler steps, guidance 1) are scored
   against the real test set.

Check: at guidance 1, the classifier reads at least 80% of the samples as the digit
they were generated for (chance is 10%).
"""

from __future__ import annotations

import argparse
import copy
import os
import time
from dataclasses import asdict

import torch

from flab import plot, results_dir, seed_everything, write_result

from .data import load_mnist
from .dit import DiT, DiTConfig, count_parameters
from .flow import drop_labels, flow_loss
from .shared import (
    add_device_argument,
    eval_noise,
    generate,
    grid,
    memory_gb,
    reference,
    save_dit,
    score,
    work_dir,
)

OUT = results_dir(__package__)
WORK = work_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"

if SMALL:  # seconds on any CPU, to check the code runs end to end
    MODEL = DiTConfig(patch=4, dim=32, depth=1, heads=2)
    STEPS, BATCH, WARMUP, EVAL_EVERY, PER_CLASS, PROGRESS_PER_CLASS = 30, 32, 5, 15, 10, 2
else:  # about half an hour on an M1 Pro (MPS)
    MODEL = DiTConfig(patch=4)  # dim 256, 8 blocks, 4 heads: 9.7M parameters
    STEPS, BATCH, WARMUP, EVAL_EVERY, PER_CLASS, PROGRESS_PER_CLASS = (
        12_000,
        128,
        500,
        2000,
        100,
        20,
    )
LR = 3e-4
EMA_DECAY = 0.9995
P_DROP = 0.1
SAMPLE_STEPS = 32
SEED = 0


def ema_decay(step: int) -> float:
    """EMA_DECAY, but smaller early on: (1 + step) / (10 + step) until that is larger.

    The EMA starts as a copy of the untrained model, whose output layers are zero. With a
    fixed decay of 0.9995 it would still hold 0.9995^2000, about 37%, of those weights
    after 2,000 steps, and its samples would lag far behind the model's.
    """
    return min(EMA_DECAY, (1 + step) / (10 + step))


def figure(losses, progress, images, path):
    import matplotlib.pyplot as plt

    plot.use_style()
    fig = plt.figure(figsize=(13, 5))
    ax1 = fig.add_subplot(1, 3, 1)
    every = 100
    xs = [every * (i + 1) for i in range(len(losses) // every)]
    ys = [sum(losses[i * every : (i + 1) * every]) / every for i in range(len(xs))]
    ax1.plot(xs, ys, color=plot.COLORS[0])
    ax1.set_xlabel("training step")
    ax1.set_ylabel(f"flow loss (mean of {every} steps)")
    ax1.set_title("Training loss")
    ax2 = fig.add_subplot(1, 3, 2)
    ax2.plot([p["step"] for p in progress], [p["accuracy"] for p in progress], marker="o")
    ax2.set_ylim(0, 1)
    ax2.set_xlabel("training step")
    ax2.set_ylabel("samples read as their digit (guidance 1)")
    ax2.set_title("Classifier accuracy on samples")
    ax3 = fig.add_subplot(1, 3, 3)
    per_class = len(images) // 10  # the samples come digit by digit
    first_ten = torch.cat([torch.arange(10) + per_class * d for d in range(10)])
    ax3.imshow(grid(images[first_ten], 10, 10), cmap="gray_r", vmin=0, vmax=1)
    ax3.set_axis_off()
    ax3.set_title("Guidance 1, 32 steps: one row per digit")
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_device_argument(parser)
    device = parser.parse_args().device
    started = time.perf_counter()

    ref = reference(WORK, device, PER_CLASS)
    print(f"Classifier: {ref.test_accuracy:.2%} on MNIST's 10,000 test images.")

    images, labels = load_mnist("train")
    images, labels = images.to(device), labels.to(device)
    seed_everything(SEED)
    model = DiT(MODEL).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / WARMUP))
    print(
        f"Device {device}. DiT with {count_parameters(model):,} parameters, "
        f"{STEPS} steps of {BATCH} images."
    )

    noise, noise_labels = eval_noise(PER_CLASS)
    progress_noise, progress_labels = eval_noise(PROGRESS_PER_CLASS)
    losses, progress, order, cursor = [], [], torch.randperm(len(images)), 0
    train_started = time.perf_counter()
    for step in range(1, STEPS + 1):
        if cursor + BATCH > len(order):
            order, cursor = torch.randperm(len(images)), 0
        idx = order[cursor : cursor + BATCH].to(device)
        cursor += BATCH
        y = drop_labels(labels[idx], P_DROP, MODEL.null_label)
        loss = flow_loss(model, images[idx], y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            decay = ema_decay(step)
            # ema = decay * ema + (1 - decay) * model, for every weight: the same as
            # e.lerp_(p, 1 - decay) for each pair (e, p), in one call.
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - decay)
        losses.append(loss.item())
        if step % EVAL_EVERY == 0 or step == STEPS:
            samples = generate(ema, progress_noise, progress_labels, SAMPLE_STEPS, 1.0, device)
            s = score(samples, progress_labels, ref)
            elapsed = time.perf_counter() - train_started
            progress.append(
                {
                    "step": step,
                    "accuracy": s["accuracy"],
                    "seconds": elapsed,
                    "mps_memory_gb": memory_gb(device),
                }
            )
            print(
                f"step {step:6d}: loss {sum(losses[-100:]) / len(losses[-100:]):.4f}, "
                f"accuracy of {len(progress_labels)} samples {s['accuracy']:.1%}, "
                f"{elapsed / 60:.1f} min"
            )
    train_seconds = time.perf_counter() - train_started
    save_dit(WORK / "dit.pt", model, ema, STEPS)

    sample_started = time.perf_counter()
    samples = generate(ema, noise, noise_labels, SAMPLE_STEPS, 1.0, device)
    sample_seconds = time.perf_counter() - sample_started
    final = score(samples, noise_labels, ref)
    print(
        f"\n{len(noise_labels)} samples at guidance 1, {SAMPLE_STEPS} steps, in "
        f"{sample_seconds:.1f} s: accuracy {final['accuracy']:.1%}, FD {final['fd']:.2f}, "
        f"diversity {final['diversity']:.2f} ({final['diversity_vs_real']:.0%} of real)."
    )
    print(
        f"Real test digits, the same number, against the other test images: accuracy "
        f"{ref.real['accuracy']:.1%}, FD {ref.real['fd']:.2f}, diversity "
        f"{ref.real['diversity']:.2f}."
    )

    passed = final["accuracy"] >= 0.8
    label = "not run at small size" if SMALL else ("passed" if passed else "FAILED")
    print(
        f"\nCheck {label}: at guidance 1 the classifier reads {final['accuracy']:.1%} of "
        f"the samples as the digit asked for (needs 80%; chance is 10%)."
    )

    figure(losses, progress, samples, OUT / "step2_dit_mnist.png")
    path = write_result(
        OUT / "step2_dit_mnist.json",
        {
            "step": "15-images step2",
            "device": device,
            "checks": {"guidance_1_samples_are_the_right_digit": bool(passed)},
            "guidance_1": final,
            "real": ref.real,
            "classifier_test_accuracy": ref.test_accuracy,
            "test_set_halves": ref.halves,
            "progress": progress,
            "loss_every_100_steps": [
                sum(losses[i : i + 100]) / len(losses[i : i + 100])
                for i in range(0, len(losses), 100)
            ],
            "train_seconds": train_seconds,
            "seconds_per_step": train_seconds / STEPS,
            "sample_seconds": sample_seconds,
            "mps_memory_gb": memory_gb(device),
            "seconds": time.perf_counter() - started,
            "settings": {
                "model": asdict(MODEL) | {"parameters": count_parameters(model)},
                "steps": STEPS,
                "batch": BATCH,
                "lr": LR,
                "warmup": WARMUP,
                "ema_decay": EMA_DECAY,
                "ema_warmup": "min(ema_decay, (1 + step) / (10 + step))",
                "label_drop": P_DROP,
                "sample_steps": SAMPLE_STEPS,
                "per_class": PER_CLASS,
                "seed": SEED,
            },
        },
    )
    print(f"Wrote {path}")
    return 0 if SMALL or passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
