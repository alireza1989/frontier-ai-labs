"""The run stage's Harbor jobs, with lab 11's harness and lab 12's way of reading a job.

    tb_subset  download Terminal-Bench 2 (lab 11's bench.download_dataset) and draw a seeded
               subset of the tasks with 1 CPU, 2 GB and no GPU (bench.pick_subset)
    jobs       for one model: every suite, `repeats` times, as Harbor jobs with lab 11's loop
               agent (solution.harbor_agent:LoopAgent, lab 10's loop as lab 11 extended it) at
               the configured rung; one job is one attempt at every task of a suite

The model is any OpenAI-compatible endpoint: the capstone's own server (vLLM, or mlx_lm in
--small) at OPENAI_BASE_URL, or the API model with the provider's key from the environment.
Rewards come from each trial's result.json, read by lab 12's stats.read_job; the agent's own time
per trial from its metadata. For the API model a trial costs what Harbor recorded, or, for a
trial Harbor recorded nothing for, what lab 11's step 3 audit counts: the replies in the agent's
log (_costs.py). Before each job, the driver stops if the money spent plus the job's trials at
the estimate per trial would pass the cap. For local models the cost of a trial is its share of
the job's wall time at the GPU's price per hour. Job folders are named with a digest of the
model, so a rerun with a retrained model does not reuse the last model's trials.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import _costs
import _spec

spec = _spec.load()
from solution import bench  # noqa: E402
from solution.step3 import logged_cost, read_log  # noqa: E402

stats = _spec.lab_module("12-evaluation/solution/stats.py", "lab12_stats")
bench.JOBS = Path("jobs").resolve()
bench.DATASET_DIR = Path("terminal-bench-2").resolve()

if spec["action"] == "tb_subset":
    folder = bench.download_dataset()
    _spec.finish(spec, {"path": str(folder), "tasks": bench.pick_subset(folder, spec["n"])})
    raise SystemExit(0)


def seconds_of(job: Path) -> dict[str, float]:
    """The agent's own seconds per trial (LoopAgent's metadata), by trial name."""
    out = {}
    for path in job.glob("*/result.json"):
        r = json.loads(path.read_text())
        meta = (r.get("agent_result") or {}).get("metadata") or {}
        if "trial_name" in r:
            out[r["trial_name"]] = float(meta.get("seconds") or 0.0)
    return out


def job_seconds(folder: Path) -> float | None:
    """The job's time by Harbor's own record: the union of its trials' started_at to finished_at
    intervals, overlaps merged (lab 11's step9.job_hours). Not the job's own started_at, because
    Harbor keeps the first started_at when a job is resumed, which would count the downtime
    between a run and its resumption. None if no trial has both times."""
    from datetime import datetime

    spans = []
    for path in folder.glob("*/result.json"):
        r = json.loads(path.read_text())
        if r.get("started_at") and r.get("finished_at"):
            spans.append(
                tuple(
                    datetime.fromisoformat(r[k].rstrip("Z")) for k in ("started_at", "finished_at")
                )
            )
    if not spans:
        return None
    total, cur_start, cur_end = 0.0, None, None
    for start, end in sorted(spans):
        if cur_end is None or start > cur_end:
            if cur_end is not None:
                total += (cur_end - cur_start).total_seconds()
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    return total + (cur_end - cur_start).total_seconds()


def run_job(name: str, suite: dict) -> tuple[Path, float]:
    """One Harbor job (lab 11's job_command, with the step cap added); reused if complete.

    The wall time that the GPU cost is shared over is Harbor's record of the job, so a reused
    job is charged the same as when it ran (the time measured here is the fallback). A reused
    job with no record stops the run rather than being charged nothing."""
    folder = bench.JOBS / name
    if len(list(folder.glob("*/result.json"))) >= len(suite["tasks"]):
        print(f"{name}: results already there, not running again")
        wall = job_seconds(folder)
        if wall is None:
            raise SystemExit(
                f"{name}: no trial records its start and end, so its GPU time is unknown"
            )
        return folder, wall
    cmd = bench.job_command(
        bench.LOOP_AGENT, suite["tasks"], spec["harbor_model"], name, spec["variant"],
        concurrent=spec["concurrent"], path=suite["path"],
    )  # fmt: skip
    cmd += ["--ak", f"max_steps={spec['max_steps']}"]
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True, env={**os.environ, "PYTHONPATH": spec["lab_dir"]})
    return folder, job_seconds(folder) or time.perf_counter() - t0


if spec.get("base_url"):  # the capstone's own server; it needs no key
    os.environ["OPENAI_BASE_URL"] = spec["base_url"]
    os.environ.setdefault("OPENAI_API_KEY", "local")
os.environ["FLAB_PRICE_IN"] = str(spec["price_in"])
os.environ["FLAB_PRICE_OUT"] = str(spec["price_out"])

records, jobs, spent, stopped = [], [], 0.0, None
for suite_name, suite in spec["suites"].items():
    for attempt in range(spec["repeats"]):
        if not _costs.may_start(spent, len(suite["tasks"]), spec["usd_per_trial"], spec["max_usd"]):
            stopped = (
                f"stopped before {suite_name} attempt {attempt}: ${spent:.4f} spent, and "
                f"{len(suite['tasks'])} more trials at ${spec['usd_per_trial']:.4f} would pass "
                f"the cap of ${spec['max_usd']}"
            )
            break
        name = f"{spec['job_prefix']}-{suite_name}-a{attempt}"
        folder, wall = run_job(name, suite)
        trials = stats.read_job(folder)
        secs = seconds_of(folder)
        share = wall * spec["gpu_usd_per_hour"] / 3600 / max(len(trials), 1)
        for trial, t in trials.items():
            logged = logged_cost(read_log(folder / trial)) if spec["kind"] == "api" else 0.0
            cost, source = _costs.trial_cost(
                spec["kind"], t["cost_usd"], t["errored"], logged, spec["usd_per_trial"], share
            )
            records.append(
                {
                    "model": spec["label"],
                    "suite": suite_name,
                    "task": t["task"],
                    "attempt": attempt,
                    "reward": t["reward"],
                    "errored": t["errored"],
                    "cost_usd": cost,
                    "cost_source": source,
                    "seconds": secs.get(trial, 0.0),
                }
            )
            spent += cost if spec["kind"] == "api" else 0.0
        jobs.append({"job": name, "trials": len(trials), "wall_seconds": wall})
    if stopped:
        break
_spec.finish(
    spec,
    {
        "harbor_model": spec["harbor_model"],
        "records": records,
        "jobs": jobs,
        "api_usd": spent,
        "stopped": stopped,
    },
)
print(f"{spec['label']}: {len(records)} trials in {len(jobs)} jobs")
