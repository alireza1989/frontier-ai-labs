# Starter version of solution/metrics.py: write the parts marked TODO.
# (Made from the solution by scripts/make_starter.py.)
"""Step 3: what to measure per task, and the numbers made from it.

From the usage fields on every model response the harness logs input tokens, cache-read tokens,
cost, tool calls and tool errors, and steps. This module reads them back from Harbor's job folders.
"""

from __future__ import annotations

import json
from pathlib import Path


def cache_hit_rate(cache_read_tokens: int, input_tokens: int) -> float:
    """Cache-read tokens divided by all input tokens (the API counts cached ones in the input)."""
    raise NotImplementedError("TODO: write cache_hit_rate, see its docstring")


def cost_per_solved(costs: list[float], solved: list[bool]) -> float | None:
    """All the money spent on every task, divided by tasks solved. None if nothing was solved."""
    raise NotImplementedError("TODO: write cost_per_solved, see its docstring")


def read_job(job_dir: Path | str) -> list[dict]:
    rows = []
    for path in sorted(Path(job_dir).glob("*/result.json")):
        r = json.loads(path.read_text())
        if "task_name" not in r:
            continue
        agent = r.get("agent_result") or {}
        meta = agent.get("metadata") or {}
        rewards = (r.get("verifier_result") or {}).get("rewards") or {}
        rows.append(
            {
                "task": r["task_name"],
                "solved": float(rewards.get("reward", 0)) >= 1.0,
                "input_tokens": agent.get("n_input_tokens") or 0,
                "cache_tokens": agent.get("n_cache_tokens") or 0,
                "output_tokens": agent.get("n_output_tokens") or 0,
                "cost_usd": agent.get("cost_usd") or 0.0,
                "steps": meta.get("steps"),
                "tool_calls": meta.get("tool_calls"),
                "tool_errors": meta.get("tool_errors"),
            }
        )
    return rows


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    solved = [r["solved"] for r in rows]
    tool_calls = sum(r["tool_calls"] or 0 for r in rows)
    return {
        "tasks": n,
        "pass_rate": sum(solved) / n if n else 0.0,
        "cache_hit_rate": cache_hit_rate(
            sum(r["cache_tokens"] for r in rows), sum(r["input_tokens"] for r in rows)
        ),
        "cost_per_solved_usd": cost_per_solved([r["cost_usd"] for r in rows], solved),
        "cost_per_task_usd": sum(r["cost_usd"] for r in rows) / n if n else 0.0,
        "tool_error_rate": sum(r["tool_errors"] or 0 for r in rows) / tool_calls
        if tool_calls
        else None,
        "steps_per_task": sum(r["steps"] or 0 for r in rows) / n if n else 0.0,
        "input_tokens_per_task": sum(r["input_tokens"] for r in rows) / n if n else 0.0,
    }
