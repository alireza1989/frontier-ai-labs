# Same as solution/bench.py: nothing to write in this file.
"""Steps 1 to 4: run Terminal-Bench 2 through Harbor with mini-SWE-agent, repeat, and compare.

These steps call a paid model API, so each of them needs `--yes` and does nothing paid without it.
Without `--yes`, step 1 still picks the 30 tasks and records versions and limits (free), and
steps 2 to 4 say what they need.

The model is chosen with FLAB_API_MODEL (Harbor's provider/model form, for example
anthropic/claude-haiku-5-5) and the key is read from the provider's own environment variable.
FLAB_TRIAL_COST_LIMIT, if set, caps what one trial may spend, in dollars.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import tomllib
from importlib import metadata
from pathlib import Path

from .shared import LAB, OUTPUTS

DATASET = "terminal-bench/terminal-bench-2"
AGENT = "mini-swe-agent"
JOBS = OUTPUTS / "jobs"
DATASET_DIR = OUTPUTS / "terminal-bench-2"
SUBSET_FILE = LAB / "tasks30.json"
N_TASKS, SUBSET_SEED = 30, 0
REPEATS = 5
HALVED_RUNS = 3


def download_dataset() -> Path:
    """Download the dataset (free, about 50 MB) next to the jobs, unless it is already there."""
    if not DATASET_DIR.exists():
        DATASET_DIR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["harbor", "dataset", "download", DATASET, "-o", str(DATASET_DIR.parent)], check=True
        )
    return DATASET_DIR


def task_limits(task_dir: Path) -> dict:
    env = tomllib.loads((task_dir / "task.toml").read_text())
    return {k: env.get("environment", {}).get(k) for k in ("cpus", "memory_mb", "storage_mb")} | {
        "difficulty": env.get("metadata", {}).get("difficulty"),
        "agent_timeout_sec": env.get("agent", {}).get("timeout_sec"),
    }


def pick_subset(dataset_dir: Path, n: int = N_TASKS, seed: int = SUBSET_SEED) -> list[str]:
    """`n` task names, drawn with a fixed seed from the tasks that have 1 CPU and 2,048 MB, so that
    halving the memory (step 3) is a change for every task in the subset."""
    ok = sorted(
        d.name
        for d in dataset_dir.iterdir()
        if d.is_dir() and (lim := task_limits(d))["cpus"] == 1 and lim["memory_mb"] == 2048
    )
    return sorted(random.Random(seed).sample(ok, n))


def versions() -> dict:
    return {p: metadata.version(p) for p in ("harbor", "mini-swe-agent")}


def job_command(
    tasks: list[str],
    model: str,
    name: str,
    samples: int = 1,
    memory_mb: int | None = None,
    concurrent: int = 4,
) -> list[str]:
    """The `harbor run` command for one job over `tasks`."""
    cmd = [
        "harbor",
        "run",
        "-p",
        str(DATASET_DIR),
        "-a",
        AGENT,
        "-m",
        model,
        "-k",
        str(samples),
        "-n",
        str(concurrent),
        "-o",
        str(JOBS),
        "--job-name",
        name,
        "-y",
        "-q",
    ]
    for t in tasks:
        cmd += ["-i", t]
    if memory_mb is not None:
        cmd += ["--override-memory-mb", str(memory_mb)]
    # FLAB_TRIAL_COST_LIMIT (dollars): mini-swe-agent stops a trial once it has spent this much,
    # checked after each model call, so a trial can go a little over. Harbor 0.31.0 passes
    # --cost-limit 0 by default (harbor/agents/installed/mini_swe_agent.py), which turns the limit
    # off, and the steps add up the cost only after a job ends.
    if limit := os.environ.get("FLAB_TRIAL_COST_LIMIT"):
        cmd += ["--ak", f"cost_limit={limit}"]
    return cmd


def need_api() -> str:
    model = os.environ.get("FLAB_API_MODEL")
    if not model:
        raise SystemExit(
            "set FLAB_API_MODEL, for example anthropic/<model id>, and the provider's key"
        )
    return model


def run_job(name: str, tasks: list[str], model: str, **kw) -> Path:
    """Run one job unless its folder already has results; return the folder."""
    folder = JOBS / name
    if len(list(folder.glob("*/result.json"))) >= len(tasks) * kw.get("samples", 1):
        print(f"{name}: results already there, not running again")
        return folder
    subprocess.run(job_command(tasks, model, name, **kw), check=True)
    return folder


def subset() -> list[str]:
    """The 30 tasks: read from tasks30.json, which step 1 writes the first time."""
    return json.loads(SUBSET_FILE.read_text())["tasks"]
