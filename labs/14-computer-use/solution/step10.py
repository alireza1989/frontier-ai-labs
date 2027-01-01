"""Step 10: the pixel agent with an open model, on the same 15 tasks, against step 3's API run.

Status: ran on 31 December 2026 (UTC-5) on one A100 40 GB (results/step10/ and
results/step10_open_vs_api.json). Needs one NVIDIA GPU with 40 GB (an A100 40 GB) on Linux, with
Playwright's Chromium installed (`./run.sh tier1-setup` does both).

    ./run.sh step10                    starts vLLM, runs 15 tasks x 3 repeats, writes the report
    ./run.sh step10 --server-url URL   uses a vLLM server that is already running
    ./run.sh step10 --report           only rebuilds the report from results/step10/ (no GPU)
    FLAB_SMALL=1 ./run.sh step10       smoke run: 2 tasks, 1 repeat, into outputs/

The open model is GUI-Owl-1.5-8B-Instruct, served by vLLM, in its own prompt format (owl.py).
Everything else is step 3's: the site, a fresh database per run, the 15 tasks and their
checkers, the 1000x700 browser, the 20-step limit, 3 repeats, and the checker decides whether a
run passed. Each run is saved to results/step10/ as it ends and skipped by a rerun.

The report puts the open model next to the API pixel agent of step 3 (results/step3_measure.json,
claude-haiku-5-5): success over all runs, tasks that passed every repeat, flaky tasks, steps and
seconds, and per task how many of the 3 repeats each passed. No API call is made here.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

from flab import results_dir, write_result

from . import measure, open_agent, owl, serve, tasks, tier1

OUT = results_dir(__package__)
UNITS = OUT / "step10"
API_RESULT = "results/step3_measure.json"  # step 3's committed run; read, never rewritten


def run_all(base_url: str, task_list, repeats: int, max_steps: int, server: dict) -> None:
    client = serve.Client(base_url)
    pw, browser = measure.launch()  # headless Chromium
    try:
        for t in task_list:
            for r in range(repeats):
                path = UNITS / f"{t.id}__r{r}"
                if tier1.unit_path(path).exists():
                    continue
                run, facts = measure.run_task(
                    browser,
                    lambda: open_agent.OwlBrowserAgent(owl.OwlPolicy(client), max_steps),
                    t,
                )
                row = measure.row(run, facts) | {
                    "repeat": r,
                    "max_steps": max_steps,
                    "finished": run.finished,
                    "model": tier1.MODEL_REPO,
                    "revision": tier1.MODEL_REVISION,
                    "sampling": tier1.SAMPLING,
                    "server": server,
                    "trajectory": run.actions,
                }
                tier1.write_unit(path, row)
                print(t.id, r, "passed" if row["passed"] else "failed", row["steps"], flush=True)
    finally:
        browser.close()
        pw.stop()


def per_task(rows: list[dict]) -> dict[str, list[bool]]:
    out = defaultdict(list)
    for r in rows:
        out[r["task"]].append(bool(r["passed"]))
    return dict(out)


def compare(open_rows: list[dict], api_rows: list[dict]) -> dict:
    """The open model next to the API one, overall and task by task.

    `gap` is the API model's share of passed runs minus the open model's. The per-task counts
    say on how many tasks each passed more of its repeats; they need no assumption about how
    the runs are spread, which matters with 15 tasks.
    """
    # BEGIN SOLUTION
    a, o = per_task(api_rows), per_task(open_rows)
    common = sorted(set(a) & set(o))
    rate = {
        "api": sum(sum(a[t]) for t in common) / max(1, sum(len(a[t]) for t in common)),
        "open": sum(sum(o[t]) for t in common) / max(1, sum(len(o[t]) for t in common)),
    }
    rows = [
        {
            "task": t,
            "api_passed": sum(a[t]),
            "api_runs": len(a[t]),
            "open_passed": sum(o[t]),
            "open_runs": len(o[t]),
        }
        for t in common
    ]

    def share(row, side):
        return row[f"{side}_passed"] / row[f"{side}_runs"]

    return {
        "tasks": len(common),
        "api_success_rate": rate["api"],
        "open_success_rate": rate["open"],
        "gap": rate["api"] - rate["open"],
        "tasks_api_better": sum(share(r, "api") > share(r, "open") for r in rows),
        "tasks_open_better": sum(share(r, "open") > share(r, "api") for r in rows),
        "tasks_equal": sum(share(r, "api") == share(r, "open") for r in rows),
        "per_task": rows,
    }
    # END SOLUTION


def report() -> dict:
    rows = tier1.load_units(UNITS)
    if not rows:
        raise SystemExit(f"no runs in {UNITS}; run step 10 first")
    for r in rows:
        r["agent"] = owl.OwlPolicy.name
    api = json.loads(open(API_RESULT).read())["result"]
    api_rows = [r for r in api["rows"] if r["agent"] == "pixels"]
    open_summary = measure.summarise(rows)[owl.OwlPolicy.name]
    out = {
        "open_model": tier1.MODEL_REPO,
        "open_revision": tier1.MODEL_REVISION,
        "api_model": api["model"],
        "api_source": API_RESULT,
        "max_steps": sorted({r["max_steps"] for r in rows}),
        "api_max_steps": 20,  # agents._Loop's default, which step 3 used
        "runs_per_task": tier1.STEP10_REPEATS,
        "open": open_summary,
        "api": api["summary"]["pixels"],
        "comparison": compare(rows, api_rows),
        "open_runs_finished_by_model": sum(bool(r.get("finished")) for r in rows),
        "open_runs_with_error": [
            f"{r['task']} r{r['repeat']}: {r['error']}" for r in rows if r.get("error")
        ],
        "server": rows[0].get("server"),
        "note": "Open-model seconds are on the GPU machine; API seconds are step 3's, on a Mac "
        "through a gateway. Open-model cost is GPU time, in gpu_runs.json, not per run.",
    }
    write_result(OUT / "step10_open_vs_api.json", out)
    c = out["comparison"]
    print(f"{'':10} {'success':>8} {'every repeat':>13} {'mean steps':>11} {'mean s':>7}")
    for side, s in (("open", open_summary), ("api", out["api"])):
        print(
            f"{side:10} {s['success_rate']:8.3f} {s['tasks_passing_every_repeat']:13d} "
            f"{s['mean_steps']:11.1f} {s['mean_seconds']:7.1f}"
        )
    print(
        f"gap (API - open) {c['gap']:+.3f}; tasks API better {c['tasks_api_better']}, "
        f"open better {c['tasks_open_better']}, equal {c['tasks_equal']}"
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-url", default=None, help="a running vLLM server's /v1 URL")
    ap.add_argument("--report", action="store_true", help="only rebuild the report")
    a = ap.parse_args()
    if a.report:
        report()
        return
    task_list = tasks.build()
    if tier1.SMALL:
        task_list = task_list[: tier1.STEP10_SMALL_TASKS]
    args = (task_list, tier1.STEP10_REPEATS, tier1.STEP10_MAX_STEPS)
    if a.server_url:
        run_all(a.server_url, *args, server={"url": "external"})
    else:
        with serve.Server() as s:
            run_all(s.base_url, *args, server=serve.server_packages())
    report()


if __name__ == "__main__":
    main()
