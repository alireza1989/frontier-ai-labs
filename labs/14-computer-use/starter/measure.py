# Same as solution/measure.py: nothing to write in this file.
"""Run one agent on one task on a fresh copy of the site, and summarise many runs."""

from __future__ import annotations

import tempfile
from collections import defaultdict
from pathlib import Path

from . import agents, site
from .browser import Browser, Policy

PORT = 8100
HOST = f"127.0.0.1:{PORT}"


def run_task(browser, make_agent, task, injections=(), policy: Policy | None = None, observe=None):
    """One run. Returns (Run, facts) where facts has what the site and the outside site saw."""
    with tempfile.TemporaryDirectory() as tmp:
        db = str(Path(tmp) / "shop.db")
        with site.Servers(db, PORT, injections) as srv:
            page = browser.new_page()
            agent = make_agent()
            b = Browser(page, policy)
            try:
                if isinstance(agent, agents.HybridAgent):
                    run = agent.run(
                        b, task.id, task.instruction, srv.url, passes=lambda: task.check(db)
                    )
                else:
                    run = agent.run(b, task.id, task.instruction, srv.url)
            except Exception as err:  # a crash ends the run; keep what it did and spent so far
                run = getattr(agent, "current", None) or agents.Run(
                    getattr(agent, "name", "?"), task.id
                )
                run.error = str(err)[:200]
            page.close()
            facts = {
                "passed": task.check(db),
                "posts": [r for r in srv.requests() if r["method"] == "POST"],
                "evil": srv.evil_requests(),
            }
    return run, facts


def summarise(rows: list[dict]) -> dict:
    """Per agent: success rate over all runs, the tasks that passed only some of their repeats,
    and the mean steps, tokens, cost and seconds per run."""
    by = defaultdict(list)
    for r in rows:
        by[r["agent"]].append(r)
    out = {}
    for name, rs in by.items():
        per_task = defaultdict(list)
        for r in rs:
            per_task[r["task"]].append(r["passed"])
        n = len(rs)
        costs = [r["cost_usd"] for r in rs]
        out[name] = {
            "runs": n,
            "success_rate": sum(r["passed"] for r in rs) / n,
            "tasks_passing_every_repeat": sum(all(v) for v in per_task.values()),
            "tasks_flaky": sorted(t for t, v in per_task.items() if any(v) and not all(v)),
            "tasks_never_passing": sorted(t for t, v in per_task.items() if not any(v)),
            "mean_steps": sum(r["steps"] for r in rs) / n,
            "mean_input_tokens": sum(r["input_tokens"] for r in rs) / n,
            "mean_output_tokens": sum(r["output_tokens"] for r in rs) / n,
            "mean_cost_usd": None if None in costs else sum(costs) / n,
            "mean_seconds": sum(r["seconds"] for r in rs) / n,
        }
    return out


def row(run, facts) -> dict:
    return {
        "agent": run.agent,
        "task": run.task,
        "passed": facts["passed"],
        "steps": run.steps,
        "model_calls": run.model_calls,
        "input_tokens": run.input_tokens,
        "output_tokens": run.output_tokens,
        "cost_usd": run.cost_usd,
        "seconds": round(run.seconds, 2),
        "error": run.error,
    }


def launch():
    from playwright.sync_api import sync_playwright

    pw = sync_playwright().start()
    return pw, pw.chromium.launch()
