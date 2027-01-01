# Same as solution/step3.py: nothing to write in this file.
"""Step 3: instrument everything. Cache hit rate and cost per solved task from the runs of step 2.

Run with ./run.sh step3           (free; reads outputs/jobs/noise-default-1..3)
         ./run.sh step3 --audit   (free; reads every Harbor job under outputs/ and writes
                                  results/step3_job_audit.json: errors, minutes, tool use, and
                                  cost from the agent's own logs next to the cost Harbor recorded)

Status: ran on 30 December 2026 on the three default runs of step 2; the audit ran on 31 December
2026 over every job of steps 2, 4, 7 and 8. The harness logs tokens, cache-read tokens (from the
API's usage fields), cost, tool calls, tool errors and steps for every task (harbor_agent.py and
metrics.py). A trial that Harbor stops (its agent time limit, or a command that runs past 120
seconds) ends before the agent hands its totals to Harbor, so Harbor records no tokens or cost
for it. The audit takes those trials' cost from the agent's trajectory.jsonl instead. Until 31
December 2026 that log left out the explore helper's replies (their cost is in Harbor's record),
so for a trial Harbor did record, the audit keeps Harbor's number.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

from flab import results_dir, write_result

from . import bench
from .metrics import read_job, summarise

OUT = results_dir(__package__)
STEP_OF_JOB = {
    "noise": "step2",
    "ladder": "step4",
    "search": "step7",
    "sealed": "step8",
    "private": "step8",
    "step9": "step9",
}


def read_log(trial: Path) -> list[dict]:
    """The agent's own log of a trial: one JSON event per line."""
    log = trial / "agent" / "trajectory.jsonl"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]


def logged_cost(events: list[dict]) -> float:
    """The cost of every model reply in the log (the explore helper's too, in logs written after
    31 December 2026; older logs left them out)."""
    return sum(e.get("cost_usd") or 0.0 for e in events if e.get("event") == "model_reply")


def implied_prices(replies: list[tuple[int, int, float]]) -> dict:
    """The input and output prices (dollars per million tokens) that the logged replies were
    charged at, by least squares on cost = tokens_in * p_in + tokens_out * p_out, and the largest
    difference from that formula. It checks that the harness charged the prices it was given."""
    sxx = sum(i * i for i, _, _ in replies)
    syy = sum(o * o for _, o, _ in replies)
    sxy = sum(i * o for i, o, _ in replies)
    sxc = sum(i * c for i, _, c in replies)
    syc = sum(o * c for _, o, c in replies)
    det = sxx * syy - sxy * sxy
    if not det:
        return {"replies": len(replies)}
    p_in, p_out = (sxc * syy - syc * sxy) / det, (syc * sxx - sxc * sxy) / det
    worst = max(abs(c - i * p_in - o * p_out) for i, o, c in replies)
    return {
        "usd_per_million_in": round(p_in * 1e6, 6),
        "usd_per_million_out": round(p_out * 1e6, 6),
        "replies": len(replies),
        "largest_difference_usd": worst,
    }


def audit_job(job_dir: Path, replies: dict | None = None) -> dict:
    """One Harbor job: solved tasks, errors by type, wall time, tool use, and cost.

    `cost_usd` is Harbor's record for each trial that has one and the agent's log for the rest.
    Each reply's (tokens in, tokens out, cost) is added to `replies[model]` for implied_prices."""
    job = json.loads((job_dir / "result.json").read_text())
    trials, solved, unrecorded = 0, 0, []
    recorded, from_logs, cost = 0.0, 0.0, 0.0
    errors: dict[str, list[str]] = {}
    tools: dict[str, int] = {}
    for path in sorted(job_dir.glob("*/result.json")):
        r = json.loads(path.read_text())
        if "task_name" not in r:
            continue
        trials += 1
        task = r["task_name"].split("/")[-1]
        rewards = (r.get("verifier_result") or {}).get("rewards") or {}
        solved += float(rewards.get("reward", 0)) >= 1.0
        if r.get("exception_info"):
            errors.setdefault(r["exception_info"]["exception_type"], []).append(task)
        events = read_log(path.parent)
        for e in events:  # the main agent's tool calls, not the explore helper's
            if e.get("event") == "tool_result" and e.get("who") != "explore":
                tools[e.get("tool", "bash")] = tools.get(e.get("tool", "bash"), 0) + 1
        model = ((r.get("agent_info") or {}).get("model_info") or {}).get("name", "unknown")
        if replies is not None:
            replies.setdefault(model.split("/")[-1], []).extend(
                (e["input_tokens"], e["output_tokens"], e["cost_usd"])
                for e in events
                if e.get("event") == "model_reply" and "cost_usd" in e
            )
        harbor = (r.get("agent_result") or {}).get("cost_usd")
        logs = logged_cost(events)
        if harbor is None:
            unrecorded.append(task)
        recorded += harbor or 0.0
        from_logs += logs
        cost += logs if harbor is None else harbor
    start, end = job.get("started_at"), job.get("finished_at")
    minutes = (
        (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() / 60
        if start and end
        else None
    )
    return {
        "trials": trials,
        "solved": solved,
        "minutes": minutes,
        "errors": errors,
        "tool_calls": tools,
        "trials_with_no_recorded_usage": unrecorded,
        "cost_usd_recorded_by_harbor": recorded,
        "cost_usd_from_agent_logs": from_logs,
        "cost_usd": cost,
        "cost_per_solved_usd": cost / solved if solved else None,
    }


def audit() -> None:
    jobs, replies = {}, {}
    for job_file in sorted(bench.OUTPUTS.glob("*/*/result.json")):
        if "n_total_trials" in json.loads(job_file.read_text()):
            folder = job_file.parent
            jobs[f"{folder.parent.name}/{folder.name}"] = audit_job(folder, replies)
    keys = ("cost_usd_recorded_by_harbor", "cost_usd_from_agent_logs", "cost_usd")
    by_folder: dict[str, dict] = {}
    by_step: dict[str, dict] = {}  # only the jobs that count, in outputs/jobs
    for name, row in jobs.items():
        folder, job = name.split("/")
        groups = [by_folder.setdefault(folder, dict.fromkeys(keys, 0.0))]
        if folder == "jobs":
            step = STEP_OF_JOB.get(job.split("-")[0], "other")
            groups.append(by_step.setdefault(step, dict.fromkeys(keys, 0.0)))
        for t in groups:
            for k in keys:
                t[k] += row[k]
    for name, row in jobs.items():
        print(
            name, row["solved"], round(row["cost_usd"], 4), row["tool_calls"], list(row["errors"])
        )
    result = {
        "what": "every Harbor job folder under outputs/, read back after the runs. Harbor stores "
        "no usage for a trial that ends in an error, so cost_usd takes Harbor's record where it "
        "has one and otherwise sums the cost of each model reply in the agent's trajectory.jsonl. "
        "cost_usd_from_agent_logs is the log alone, which left out the explore helper's replies "
        "in these runs. tool_calls counts the main agent's tool results by tool. Minutes are the "
        "job's wall time from Harbor's job result. implied_prices fits the prices that the logged "
        "replies were charged at, per model.",
        "implied_prices": {m: implied_prices(r) for m, r in sorted(replies.items())},
        "jobs": jobs,
        "totals_by_folder": by_folder,
        "totals_by_step": by_step,
    }
    print(f"wrote {write_result(OUT / 'step3_job_audit.json', result)}")


def main() -> None:
    if "--audit" in sys.argv:
        audit()
        return
    runs = []
    for i in range(1, 4):
        folder = bench.JOBS / f"noise-default-{i}"
        if not any(folder.glob("*/result.json")):
            print("needs the runs of step 2. Not run.")
            return
        runs.append(summarise(read_job(folder)))
    for r in runs:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    result = {"model": os.environ.get("FLAB_API_MODEL"), "runs": runs}
    print(f"wrote {write_result(OUT / 'step3_instrumented.json', result)}")


if __name__ == "__main__":
    main()
