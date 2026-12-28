"""Step 3: pass rates per task from several samples, and the tasks to keep.

A task's pass rate needs repeats: one sample cannot tell 30% from 70%. GRPO learns nothing from a
group of samples that all pass or all fail, so the tasks worth training on are those the small
model solves between 20% and 80% of the time.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from . import session


def sample_task(client, model, task, dbs, k, **kw) -> list[dict]:
    return [session.run_episode(client, model, task, dbs, **kw) for _ in range(k)]


def run_all(client, model, tasks, dbs, k=4, workers=4, **kw) -> list[dict]:
    with ThreadPoolExecutor(workers) as pool:
        batches = pool.map(lambda t: sample_task(client, model, t, dbs, k, **kw), tasks)
    return [row for batch in batches for row in batch]


def pass_rates(rows: list[dict]) -> dict[str, float]:
    """Per task: the share of its samples with a full-credit answer (reward at least 0.9)."""
    # BEGIN SOLUTION
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["id"]].append(r["reward"] >= 0.9)
    return {t: sum(v) / len(v) for t, v in by_task.items()}
    # END SOLUTION


def keep(rates: dict[str, float], low: float = 0.2, high: float = 0.8) -> list[str]:
    """Task ids whose pass rate is between `low` and `high`, both included."""
    # BEGIN SOLUTION
    return sorted(t for t, p in rates.items() if low <= p <= high)
    # END SOLUTION


def by_level(rates: dict[str, float], tasks: list[dict]) -> dict[str, dict]:
    levels = {t["id"]: t["level"] for t in tasks}
    out: dict[str, dict] = defaultdict(lambda: {"tasks": 0, "mean_pass": 0.0, "kept": 0})
    for tid, p in rates.items():
        o = out[levels[tid]]
        o["tasks"] += 1
        o["mean_pass"] += p
        o["kept"] += 0.2 <= p <= 0.8
    for o in out.values():
        o["mean_pass"] /= o["tasks"]
    return dict(out)
