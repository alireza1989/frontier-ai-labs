# Same as solution/step1.py: nothing to write in this file.
"""Step 1: rectified flow on two moons, sampled with 1, 2, 4, 8 and 32 Euler steps.

Run with ./run.sh step1 (CPU, about a minute). Writes step1_two_moons.json and .png.
--train-steps and --constant-lr change the training; such a run writes its files under
a name that says so (see the README for the run with 4,000 steps at a constant rate).

1. Data: 20,000 points of sklearn's two moons, with noise 0.05.
2. Model: an MLP that takes a point and the time t and returns a velocity, trained with
   the rectified-flow loss in flow.py for 20,000 steps, its learning rate falling to
   zero along a cosine.
3. Samples: 2,000 noise points, the same ones for every step count, moved to t = 1 in
   1, 2, 4, 8 and 32 Euler steps.

Each set of samples is scored by its distance to the noise-free moons (data.py). A
sample counts as on the moons if it is within 0.15 of one, three times the noise. At
t = 0 the noise says nothing about which data point it will become, so the best
velocity there points at the mean of the data; one Euler step therefore lands every
sample near that mean, which lies between the moons.
"""

from __future__ import annotations

import argparse
import math
import os
import time

import torch
from torch import nn

from flab import plot, results_dir, seed_everything, write_result

from .data import distance_to_moons, moons
from .flow import euler_sample, flow_loss

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"

NOISE = 0.05
N_DATA = 20_000
TRAIN_STEPS = 200 if SMALL else 20_000
BATCH = 512
LR = 1e-3
N_SAMPLES = 500 if SMALL else 2000
STEP_COUNTS = (1, 2, 4, 8, 32)
NEAR = 0.15  # "on the moons": within three times the noise of a noise-free moon
SEED = 0


class VelocityMLP(nn.Module):
    """Point (x, y) and time t in, velocity out. t enters as sines and cosines."""

    def __init__(self, hidden: int = 256, freqs: int = 8):
        super().__init__()
        self.freqs = freqs
        self.net = nn.Sequential(
            nn.Linear(2 + 1 + 2 * freqs, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        k = torch.arange(1, self.freqs + 1, device=t.device) * math.pi
        tk = t[:, None] * k
        return self.net(torch.cat([x, t[:, None], tk.sin(), tk.cos()], dim=1))


def describe(points: torch.Tensor, data_mean: torch.Tensor) -> dict:
    dist = distance_to_moons(points)
    return {
        "mean_distance_to_moons": float(dist.mean()),
        "on_moons": float((dist < NEAR).float().mean()),
        "median_distance_to_data_mean": float((points - data_mean).norm(dim=1).median()),
    }


def figure(data, samples, rows, path):
    import matplotlib.pyplot as plt

    plot.use_style()
    fig, axes = plt.subplots(1, len(samples) + 1, figsize=(3 * (len(samples) + 1), 3.2))
    panels = [("data", data, plot.INK_SECONDARY)] + [
        (f"{n} step{'s' if n > 1 else ''}", s, plot.COLORS[0]) for n, s in samples.items()
    ]
    for ax, (title, pts, color) in zip(axes, panels, strict=True):
        ax.scatter(pts[:, 0], pts[:, 1], s=2, color=color, alpha=0.5, linewidths=0)
        key = "data" if title == "data" else int(title.split()[0])
        ax.set_title(f"{title}\n{rows[key]['on_moons']:.0%} on the moons", fontsize=10)
        ax.set_xlim(-1.6, 2.6)
        ax.set_ylim(-1.1, 1.6)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Rectified flow on two moons: the same {N_SAMPLES:,} noise points, Euler steps")
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train-steps", type=int, default=TRAIN_STEPS)
    parser.add_argument(
        "--constant-lr", action="store_true", help="keep the learning rate at LR throughout"
    )
    args = parser.parse_args()
    steps_total, schedule = args.train_steps, "constant" if args.constant_lr else "cosine"
    default = steps_total == TRAIN_STEPS and schedule == "cosine"
    name = "step1_two_moons" + ("" if default else f"_{steps_total}_steps_{schedule}_lr")

    started = time.perf_counter()
    seed_everything(SEED)
    data = moons(N_DATA, NOISE, seed=SEED)
    model = VelocityMLP()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            1.0 if schedule == "constant" else 0.5 * (1 + math.cos(math.pi * s / steps_total))
        ),
    )
    losses = []
    for _ in range(steps_total):
        batch = data[torch.randint(0, N_DATA, (BATCH,))]
        loss = flow_loss(model, batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
    train_seconds = time.perf_counter() - started
    window = steps_total // 10
    print(
        f"Trained {steps_total} steps ({schedule} learning rate) in {train_seconds:.0f} s. Loss "
        f"{sum(losses[:window]) / window:.3f} (first {window}) -> "
        f"{sum(losses[-window:]) / window:.3f} (last {window})."
    )

    model.eval()
    data_mean = data.mean(dim=0)
    x0 = torch.randn(N_SAMPLES, 2, generator=torch.Generator().manual_seed(SEED + 1))
    held_out = moons(N_SAMPLES, NOISE, seed=SEED + 1)
    rows = {"data": describe(held_out, data_mean)}
    samples = {}
    for n in STEP_COUNTS:
        samples[n] = euler_sample(model, x0, n)
        rows[n] = describe(samples[n], data_mean)

    print(f"\n{'':>8} {'on the moons':>13} {'mean distance':>14} {'from data mean':>15}")
    for key, row in rows.items():
        row_name = "data" if key == "data" else f"{key} step{'s' if key > 1 else ''}"
        print(
            f"{row_name:>8} {row['on_moons']:>13.1%} {row['mean_distance_to_moons']:>14.3f} "
            f"{row['median_distance_to_data_mean']:>15.3f}"
        )

    traces = rows[32]["on_moons"] >= 0.9
    blurs = (
        rows[1]["on_moons"] <= 0.25
        and rows[1]["median_distance_to_data_mean"]
        < 0.5 * rows["data"]["median_distance_to_data_mean"]
    )
    checks = {
        "32_steps_trace_the_moons": bool(traces),
        "1_step_lands_between_the_moons": bool(blurs),
    }
    label = "not run at small size" if SMALL else None
    print(
        f"\nCheck {label or ('passed' if traces else 'FAILED')}: with 32 steps "
        f"{rows[32]['on_moons']:.1%} of samples are within {NEAR} of a moon (needs 90%)."
    )
    print(
        f"Check {label or ('passed' if blurs else 'FAILED')}: with 1 step "
        f"{rows[1]['on_moons']:.1%} are on the moons (needs 25% or less), and their median "
        f"distance from the data mean is {rows[1]['median_distance_to_data_mean']:.3f}, "
        f"against {rows['data']['median_distance_to_data_mean']:.3f} for real points "
        f"(needs less than half)."
    )

    figure(held_out, samples, rows, OUT / f"{name}.png")
    path = write_result(
        OUT / f"{name}.json",
        {
            "step": "15-images step1",
            "checks": checks,
            "rows": {str(k): v for k, v in rows.items()},
            "data_mean": data_mean.tolist(),
            "loss_every_100_steps": [
                sum(losses[i : i + 100]) / len(losses[i : i + 100])
                for i in range(0, steps_total, 100)
            ],
            "train_seconds": train_seconds,
            "seconds": time.perf_counter() - started,
            "settings": {
                "noise": NOISE,
                "n_data": N_DATA,
                "train_steps": steps_total,
                "batch": BATCH,
                "lr": LR,
                "lr_schedule": schedule,
                "n_samples": N_SAMPLES,
                "step_counts": list(STEP_COUNTS),
                "near": NEAR,
                "seed": SEED,
                "parameters": sum(p.numel() for p in model.parameters()),
                "device": "cpu",
            },
        },
    )
    print(f"Wrote {path}")
    return 0 if SMALL or (traces and blurs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
