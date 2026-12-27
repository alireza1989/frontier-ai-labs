# Same as solution/shared.py: nothing to write in this file.
"""Sizes, paths and the evaluation summary that the steps share."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from . import policies, rollout, stats

SMALL = os.environ.get("FLAB_SMALL") == "1"
LAB = Path(__file__).resolve().parents[1]
WORK = LAB / "outputs" / ("work-small" if SMALL else "work")  # trained weights, ignored by git
STEPS = 20 if SMALL else 2000
N_EPISODES = 3 if SMALL else 50
MAX_STEPS = 40 if SMALL else 300  # PushT's own limit is 300 steps, 30 seconds
FIRST_SEED = 1000  # episode i of every evaluation starts from seed FIRST_SEED + i
STEP_MS = 100  # PushT runs at 10 frames per second


def seeds(n: int = N_EPISODES) -> list[int]:
    return [FIRST_SEED + i for i in range(n)]


def summarise(episodes: list[rollout.Episode]) -> dict:
    """Success rate with intervals, coverage, smoothness and inference time of `episodes`."""
    n = len(episodes)
    k = sum(e.success for e in episodes)
    lo, hi = stats.wilson_interval(k, n)
    reward = [e.max_reward for e in episodes]
    r_lo, r_hi = stats.mean_interval(reward)
    smooth = [stats.smoothness(e.actions) for e in episodes]
    s_lo, s_hi = stats.mean_interval(smooth)
    inf = sum(e.inferences for e in episodes)
    return {
        "episodes": n,
        "successes": k,
        "success_rate": k / n,
        "success_wilson_95": [lo, hi],
        "success_normal_95": list(stats.normal_interval(k, n)),
        "mean_max_reward": float(np.mean(reward)),
        "mean_max_reward_95": [r_lo, r_hi],
        "smoothness": float(np.mean(smooth)),
        "smoothness_95": [s_lo, s_hi],
        "inferences_per_episode": inf / n,
        "ms_per_inference": 1000 * sum(e.inference_seconds for e in episodes) / max(inf, 1),
        "hold_steps_per_episode": float(np.mean([e.hold_steps for e in episodes])),
        "per_episode": [
            {"success": e.success, "max_reward": e.max_reward, "steps": e.steps} for e in episodes
        ],
    }


def evaluate_checkpoint(checkpoint: Path, **kwargs) -> dict:
    """Load the policy at `checkpoint` and evaluate it on the shared seeds (kwargs: `execute`)."""
    policy, pre, post = policies.load_policy(checkpoint)
    predict = policies.make_predict(policy, pre, post)
    env = rollout.make_env(MAX_STEPS)
    try:
        episodes = rollout.evaluate(env, predict, seeds(), max_steps=MAX_STEPS, **kwargs)
    finally:
        env.close()
    return summarise(episodes)


def show(name: str, s: dict) -> None:
    lo, hi = s["success_wilson_95"]
    print(
        f"{name:28} success {s['successes']:2}/{s['episodes']} = {100 * s['success_rate']:.0f}% "
        f"(95% Wilson {100 * lo:.0f} to {100 * hi:.0f}%), "
        f"coverage reward {s['mean_max_reward']:.3f}, "
        f"smoothness {s['smoothness']:.0f}, {s['ms_per_inference']:.0f} ms per inference",
        flush=True,
    )
