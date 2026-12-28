"""Step 4: the ablation table from Harbor job folders.

One row per variant: pass rate, cost and tokens per task and per solved task, and wall-clock time.
Cost is divided by solved tasks, not attempted ones, as the brief says. The ingredient that buys
the most per dollar is the one with the largest gain in pass rate over the baseline per extra
dollar spent per task; a variant that costs less than the baseline and scores no worse is "free".
"""

from __future__ import annotations

import json
from pathlib import Path


def read_trials(job_dir: Path | str) -> list[dict]:
    rows = []
    for path in sorted(Path(job_dir).glob("*/result.json")):
        r = json.loads(path.read_text())
        if "task_name" not in r:
            continue
        rewards = (r.get("verifier_result") or {}).get("rewards") or {}
        agent = r.get("agent_result") or {}
        start, end = (
            (r.get("agent_execution") or {}).get("started_at"),
            (r.get("agent_execution") or {}).get("finished_at"),
        )
        seconds = None
        if start and end:
            from datetime import datetime

            seconds = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
        rows.append(
            {
                "task": r["task_name"],
                "solved": float(rewards.get("reward", 0)) >= 1.0,
                "cost_usd": agent.get("cost_usd") or 0.0,
                "tokens": (agent.get("n_input_tokens") or 0) + (agent.get("n_output_tokens") or 0),
                "seconds": seconds,
            }
        )
    return rows


def summarise(trials: list[dict]) -> dict:
    n, solved = len(trials), sum(t["solved"] for t in trials)
    cost, tokens = sum(t["cost_usd"] for t in trials), sum(t["tokens"] for t in trials)
    secs = [t["seconds"] for t in trials if t["seconds"] is not None]
    return {
        "tasks": n,
        "solved": solved,
        "pass_rate": solved / n if n else 0.0,
        "cost_per_task_usd": cost / n if n else 0.0,
        "cost_per_solved_usd": cost / solved if solved else None,
        "tokens_per_task": tokens / n if n else 0.0,
        "tokens_per_solved": tokens / solved if solved else None,
        "seconds_per_task": sum(secs) / len(secs) if secs else None,
    }


def best_per_dollar(table: dict[str, dict], baseline: str = "baseline") -> str | None:
    """The variant with the largest pass-rate gain over `baseline` per extra dollar per task."""
    # BEGIN SOLUTION
    base = table[baseline]
    best, best_score = None, 0.0
    for name, row in table.items():
        if name == baseline:
            continue
        gain = row["pass_rate"] - base["pass_rate"]
        extra = row["cost_per_task_usd"] - base["cost_per_task_usd"]
        if gain <= 0:
            continue
        score = float("inf") if extra <= 0 else gain / extra
        if score > best_score:
            best, best_score = name, score
    return best
    # END SOLUTION
