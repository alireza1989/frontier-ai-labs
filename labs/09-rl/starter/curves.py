# Same as solution/curves.py: nothing to write in this file.
"""The checks of steps 6 to 10, as plain functions of a run's per-step log (metrics.jsonl).

Each function takes the rows the loop logged and returns numbers and a verdict, so the tests can
check them on made-up curves and the step files only load, call and plot.
"""

from __future__ import annotations

import math
import statistics

PARTS = ("sync", "generate", "grade", "train")


def smooth(values: list[float], window: int = 10) -> list[float]:
    """Trailing moving average: point i is the mean of the last `window` values up to i."""
    out, total = [], 0.0
    for i, v in enumerate(values):
        total += v
        if i >= window:
            total -= values[i - window]
        out.append(total / min(i + 1, window))
    return out


def rises(rows: list[dict], early: tuple[int, int] = (0, 10), later: tuple[int, int] = (30, 50)):
    """Step 6's check: is the mean training reward of steps 30 to 49 above that of steps 0 to 9
    by more than twice the standard error of the difference? Each step's mean reward counts as
    one observation. Returns the two means, the difference, its standard error and the verdict
    (None when the run has too few steps)."""
    r = [x["reward_mean"] for x in rows]
    a, b = r[early[0] : early[1]], r[later[0] : later[1]]
    if len(a) < 2 or len(b) < 2:
        return {"verdict": None, "reason": "too few steps"}
    se = math.sqrt(statistics.variance(a) / len(a) + statistics.variance(b) / len(b))
    diff = statistics.mean(b) - statistics.mean(a)
    return {
        "early_steps": list(early),
        "later_steps": list(later),
        "early_mean": statistics.mean(a),
        "later_mean": statistics.mean(b),
        "difference": diff,
        "standard_error": se,
        "verdict": diff > 2 * se,
    }


def profile(rows: list[dict], skip_first: int = 1, tolerance: float = 0.05) -> dict:
    """Step 7: mean seconds per step of each part, of checkpointing, and of the whole step,
    over the steps after the first `skip_first` (the first steps include warm-up).

    The check: in a synchronous run the four parts plus checkpointing should add up to the
    measured step time; `unaccounted` is what is left (thread hand-offs, logging). The verdict is
    True if it is within `tolerance` of the step time."""
    rows = rows[skip_first:]
    if not rows:
        return {"verdict": None, "reason": "too few steps"}
    mean = {p: statistics.mean(r["seconds"][p] for r in rows) for p in PARTS}
    ckpt = statistics.mean(r["checkpoint_seconds"] for r in rows)
    step = statistics.mean(r["step_seconds"] for r in rows)
    known = sum(mean.values()) + ckpt
    return {
        "steps": len(rows),
        "seconds_per_step": mean,
        "checkpoint": ckpt,
        "step": step,
        "four_parts": sum(mean.values()),
        "unaccounted": step - known,
        "unaccounted_share": (step - known) / step,
        "largest_part": max(mean, key=mean.get),
        "generate_share": mean["generate"] / step,
        "mean_turns": statistics.mean(r["mean_turns"] for r in rows),
        "synchronous": all(r["lag"] == 0 for r in rows),
        "verdict": abs(step - known) <= tolerance * step,
    }


def sync_vs_async(runs: dict[str, list[dict]], steps: int, last: int = 20) -> dict:
    """Step 8: for each run, over its first `steps` steps: the wall-clock time they took, the
    mean step time, the actual lag, the mean reward of the last `last` of them, and the mean
    reward of the `last` steps before the time the fastest run finished (reward per hour)."""
    cut = {n: r[:steps] for n, r in runs.items()}
    finish = {n: r[-1]["elapsed_seconds"] for n, r in cut.items() if r}
    t_common = min(finish.values())
    out = {"steps": steps, "common_time_seconds": t_common, "runs": {}}
    for name, rows in cut.items():
        before = [x for x in rows if x["elapsed_seconds"] <= t_common][-last:]
        out["runs"][name] = {
            "steps": len(rows),
            "wall_seconds": finish[name],
            "mean_step_seconds": statistics.mean(x["step_seconds"] for x in rows),
            "mean_lag": statistics.mean(x["lag"] for x in rows),
            "reward_last_steps": statistics.mean(x["reward_mean"] for x in rows[-last:]),
            "reward_at_common_time": statistics.mean(x["reward_mean"] for x in before)
            if before
            else None,
            "steps_by_common_time": len([x for x in rows if x["elapsed_seconds"] <= t_common]),
        }
    return out


def kl_spikes(rows: list[dict], factor: float = 10.0) -> dict:
    """Step 9: the mismatch KL's median and maximum, and the steps where it is more than
    `factor` times the median (spikes)."""
    kl = [x["mismatch_kl"] for x in rows]
    med = statistics.median(kl)
    spikes = [x["step"] for x in rows if med > 0 and x["mismatch_kl"] > factor * med]
    return {"median": med, "max": max(kl), "mean": statistics.mean(kl), "spike_steps": spikes}


def collapses(rows: list[dict], drop: float = 0.2, window: int = 10) -> list[int]:
    """Step 9: steps where the smoothed reward is more than `drop` below its best so far
    (the first step of each such stretch)."""
    sm = smooth([x["reward_mean"] for x in rows], window)
    best, out, inside = -math.inf, [], False
    for row, v in zip(rows, sm, strict=True):
        best = max(best, v)
        low = best - v > drop
        if low and not inside:
            out.append(row["step"])
        inside = low
    return out


def aligned(spikes: list[int], drops: list[int], within: int = 10) -> list[list[int]]:
    """Pairs (spike step, collapse step) where a collapse starts within `within` steps after a
    spike, the pattern the brief says points to the mismatch rather than the task."""
    return [[s, d] for s in spikes for d in drops if 0 <= d - s <= within]
