"""The run stage's Harbor jobs, with lab 11's harness and lab 12's way of reading a job.

    tb_subset  download Terminal-Bench 2 (lab 11's bench.download_dataset) and draw a seeded
               subset of the tasks with 1 CPU, 2 GB and no GPU (bench.pick_subset)
    jobs       for one model: every suite, `repeats` times, as Harbor jobs with lab 11's loop
               agent (solution.harbor_agent:LoopAgent, lab 10's loop as lab 11 extended it) at
               the configured rung; one job is one attempt at every task of a suite

The model is any OpenAI-compatible endpoint: the capstone's own server (vLLM, or mlx_lm in
--small) at OPENAI_BASE_URL, or the API model with the provider's key from the environment.
Rewards and dollar costs come from each trial's result.json, read by lab 12's stats.read_job;
the agent's own time per trial from its metadata. For the API model, jobs stop once the money
spent reaches the cap (checked after each job). For local models the cost of a trial is its
share of the job's wall time at the GPU's price per hour.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import _spec

spec = _spec.load()
from solution import bench  # noqa: E402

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


def run_job(name: str, suite: dict) -> tuple[Path, float]:
    """One Harbor job (lab 11's job_command, with the step cap added); reused if complete."""
    folder = bench.JOBS / name
    if len(list(folder.glob("*/result.json"))) >= len(suite["tasks"]):
        print(f"{name}: results already there, not running again")
        return folder, 0.0
    cmd = bench.job_command(
        bench.LOOP_AGENT, suite["tasks"], spec["harbor_model"], name, spec["variant"],
        concurrent=spec["concurrent"], path=suite["path"],
    )  # fmt: skip
    cmd += ["--ak", f"max_steps={spec['max_steps']}"]
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True, env={**os.environ, "PYTHONPATH": spec["lab_dir"]})
    return folder, time.perf_counter() - t0


if spec.get("base_url"):  # the capstone's own server; it needs no key
    os.environ["OPENAI_BASE_URL"] = spec["base_url"]
    os.environ.setdefault("OPENAI_API_KEY", "local")
os.environ["FLAB_PRICE_IN"] = str(spec["price_in"])
os.environ["FLAB_PRICE_OUT"] = str(spec["price_out"])

records, jobs, spent, stopped = [], [], 0.0, None
for suite_name, suite in spec["suites"].items():
    for attempt in range(spec["repeats"]):
        if spec["max_usd"] is not None and spent >= spec["max_usd"]:
            stopped = f"the cap of ${spec['max_usd']} was reached after ${spent:.4f}"
            break
        name = f"{spec['label']}-{suite_name}-a{attempt}"
        folder, wall = run_job(name, suite)
        trials = stats.read_job(folder)
        secs = seconds_of(folder)
        share = wall * spec["gpu_usd_per_hour"] / 3600 / max(len(trials), 1)
        for trial, t in trials.items():
            cost = t["cost_usd"] if spec["kind"] == "api" else share
            records.append(
                {
                    "model": spec["label"],
                    "suite": suite_name,
                    "task": t["task"],
                    "attempt": attempt,
                    "reward": t["reward"],
                    "errored": t["errored"],
                    "cost_usd": cost or 0.0,
                    "seconds": secs.get(trial, 0.0),
                }
            )
            spent += (t["cost_usd"] or 0.0) if spec["kind"] == "api" else 0.0
        jobs.append({"job": name, "trials": len(trials), "wall_seconds": wall})
    if stopped:
        break
_spec.finish(spec, {"records": records, "jobs": jobs, "api_usd": spent, "stopped": stopped})
print(f"{spec['label']}: {len(records)} trials in {len(jobs)} jobs")
