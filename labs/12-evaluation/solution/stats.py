"""Noise band, pass^k and the reading of Harbor's job folders.

A Harbor job folder holds one folder per trial, and each has a result.json. This module reads
those into a table of rewards by (task, attempt), then computes the numbers steps 2 to 4 need.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

# Two-sided 95% critical values of Student's t, by degrees of freedom (n - 1 runs).
T975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    12: 2.179,
    15: 2.131,
    20: 2.086,
    30: 2.042,
}


def t_critical(df: int) -> float:
    """The 95% two-sided t value for `df` degrees of freedom (the next table entry below, or
    1.96 beyond 30). Rounds df down to a tabulated value, which makes the interval a bit wider."""
    if df < 1:
        raise ValueError("need at least two runs")
    if df > 30:
        return 1.96
    return T975[max(k for k in T975 if k <= df)]


def noise_band(scores: list[float]) -> dict:
    """Mean, sample standard deviation and the 95% interval of the mean of `scores`, one score
    per repeated run: mean +- t * sd / sqrt(n), with t for n - 1 degrees of freedom."""
    # BEGIN SOLUTION
    n = len(scores)
    mean = sum(scores) / n
    sd = math.sqrt(sum((s - mean) ** 2 for s in scores) / (n - 1))
    half = t_critical(n - 1) * sd / math.sqrt(n)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "half_width": half,
        "lo": mean - half,
        "hi": mean + half,
    }
    # END SOLUTION


def outside_band(new_scores: list[float], band: dict) -> bool:
    """Is the mean of `new_scores` outside the baseline's interval? Inside means the change is not
    an effect, whichever way it goes. Note: the band is the 95% interval of the baseline's mean,
    the brief's check. It narrows as runs are added, and it is narrower than the spread of one
    run, so a single repeat can land outside it by chance."""
    mean = sum(new_scores) / len(new_scores)
    return not (band["lo"] <= mean <= band["hi"])


def pass_hat_k(passes: list[list[bool]], k: int) -> float:
    """pass^k from repeated runs: the chance that a task passes on k tries in a row.

    `passes[run][task]` is whether that run solved that task. For a task solved c times out of n
    runs, the chance that k distinct runs drawn at random all solved it is C(c, k) / C(n, k); the
    score is the average of that over tasks. It can only fall as k grows, and pass^1 is the mean
    pass rate.
    """
    # BEGIN SOLUTION
    n, tasks = len(passes), len(passes[0])
    if not 1 <= k <= n:
        raise ValueError("k must be between 1 and the number of runs")
    total = 0.0
    for t in range(tasks):
        c = sum(run[t] for run in passes)
        total += math.comb(c, k) / math.comb(n, k)
    return total / tasks
    # END SOLUTION


def flipping_tasks(passes: list[list[bool]]) -> list[int]:
    """Indexes of the tasks that pass in some runs and fail in others."""
    return [t for t in range(len(passes[0])) if 0 < sum(run[t] for run in passes) < len(passes)]


def read_job(job_dir: Path | str) -> dict[str, dict]:
    """Rewards of one Harbor job: {trial name: {"task": ..., "reward": ..., "cost_usd": ...,
    "input_tokens": ..., "output_tokens": ...}}. A trial with no verifier reward (it crashed)
    counts as 0 and is marked errored."""
    out = {}
    for path in sorted(Path(job_dir).glob("*/result.json")):
        r = json.loads(path.read_text())
        if "task_name" not in r:
            continue
        rewards = (r.get("verifier_result") or {}).get("rewards") or {}
        agent = r.get("agent_result") or {}
        out[r["trial_name"]] = {
            "task": r["task_name"],
            "reward": float(rewards.get("reward", 0.0)),
            "errored": not rewards,
            "cost_usd": agent.get("cost_usd"),
            "input_tokens": agent.get("n_input_tokens"),
            "output_tokens": agent.get("n_output_tokens"),
        }
    return out


def pass_matrix(jobs: list[dict[str, dict]]) -> tuple[list[str], list[list[bool]]]:
    """Tasks (sorted) and passes[run][task] from several jobs, one job per run. Only tasks that
    appear in every job are kept. A task that appears more than once in a job (several samples)
    counts as passed if its first trial passed."""
    per_run = []
    for job in jobs:
        first: dict[str, bool] = {}
        for trial in sorted(job):
            first.setdefault(job[trial]["task"], job[trial]["reward"] >= 1.0)
        per_run.append(first)
    tasks = sorted(set.intersection(*(set(r) for r in per_run)))
    return tasks, [[run[t] for t in tasks] for run in per_run]
