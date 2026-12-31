# Same as solution/step3.py: nothing to write in this file.
"""Step 3: instrument everything. Cache hit rate and cost per solved task from the runs of step 2.

Run with ./run.sh step3           (free; reads outputs/jobs/noise-default-1..3)
         ./run.sh step3 --audit   (free; reads every Harbor job under outputs/ and writes
                                  results/step3_job_audit.json: errors, minutes, and cost from the
                                  agent's own logs next to the cost Harbor recorded)

Status: ran on 30 December 2026 on the three default runs of step 2; the audit ran on 31 December
2026 over every job of steps 2, 4, 7 and 8. The harness logs tokens, cache-read tokens (from the
API's usage fields), cost, tool calls, tool errors and steps for every task (harbor_agent.py and
metrics.py). A trial that Harbor stops (its agent time limit, or a command that runs past 120
seconds) ends before the agent hands its totals to Harbor, so Harbor records no tokens or cost
for it; the audit adds those trials' cost back from the agent's trajectory.jsonl.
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
STEP_OF_JOB = {"noise": "step2", "ladder": "step4", "search": "step7", "sealed": "step8"}


def logged_cost(trial: Path) -> float:
    """The cost of every model reply in the agent's own log, including the explore sub-agent's."""
    log = trial / "agent" / "trajectory.jsonl"
    if not log.exists():
        return 0.0
    events = (json.loads(line) for line in log.read_text().splitlines() if line.strip())
    return sum(e.get("cost_usd") or 0.0 for e in events if e.get("event") == "model_reply")


def audit_job(job_dir: Path) -> dict:
    """One Harbor job: solved tasks, errors by type, wall time, and cost two ways."""
    job = json.loads((job_dir / "result.json").read_text())
    trials, solved, unrecorded, recorded, from_logs = 0, 0, [], 0.0, 0.0
    errors: dict[str, list[str]] = {}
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
        cost = (r.get("agent_result") or {}).get("cost_usd")
        if cost is None:
            unrecorded.append(task)
        recorded += cost or 0.0
        from_logs += logged_cost(path.parent)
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
        "trials_with_no_recorded_usage": unrecorded,
        "cost_usd_recorded_by_harbor": recorded,
        "cost_usd_from_agent_logs": from_logs,
        "cost_per_solved_usd_from_agent_logs": from_logs / solved if solved else None,
    }


def audit() -> None:
    jobs = {}
    for job_file in sorted(bench.OUTPUTS.glob("*/*/result.json")):
        if "n_total_trials" in json.loads(job_file.read_text()):
            folder = job_file.parent
            jobs[f"{folder.parent.name}/{folder.name}"] = audit_job(folder)
    by_folder: dict[str, dict] = {}
    by_step: dict[str, dict] = {}  # only the jobs that count, in outputs/jobs
    for name, row in jobs.items():
        folder, job = name.split("/")
        groups = [by_folder.setdefault(folder, {"recorded_usd": 0.0, "from_agent_logs_usd": 0.0})]
        if folder == "jobs":
            step = STEP_OF_JOB.get(job.split("-")[0], "other")
            groups.append(
                by_step.setdefault(step, {"recorded_usd": 0.0, "from_agent_logs_usd": 0.0})
            )
        for t in groups:
            t["recorded_usd"] += row["cost_usd_recorded_by_harbor"]
            t["from_agent_logs_usd"] += row["cost_usd_from_agent_logs"]
    for name, row in jobs.items():
        print(name, row["solved"], round(row["cost_usd_from_agent_logs"], 4), list(row["errors"]))
    result = {
        "what": "every Harbor job folder under outputs/, read back after the runs. Harbor stores "
        "no usage for a trial that ends in an error, so cost_usd_from_agent_logs sums the cost of "
        "each model reply in the agent's trajectory.jsonl instead. Minutes are the job's wall "
        "time from Harbor's job result.",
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
