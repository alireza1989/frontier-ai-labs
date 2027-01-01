# Same as solution/bench.py: nothing to write in this file.
"""Run Terminal-Bench 2 through Harbor with this lab's agent and with mini-SWE-agent.

Paid calls need `--yes` and FLAB_API_MODEL (Harbor's provider/model form). The key is read from
the provider's own environment variable. See lab 12's bench.py: this is the same helper, with a
20-task subset and the loop agent added.
"""

from __future__ import annotations

import os
import random
import subprocess
import tomllib
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
OUTPUTS = LAB / "outputs"
DATASET = "terminal-bench/terminal-bench-2"
DATASET_DIR = OUTPUTS / "terminal-bench-2"
JOBS = OUTPUTS / "jobs"
SUBSET_FILE = LAB / "tasks20.json"
N_TASKS, SEED = 20, 0
LOOP_AGENT = "solution.harbor_agent:LoopAgent"
MINI = "mini-swe-agent"


def download_dataset() -> Path:
    if not DATASET_DIR.exists():
        DATASET_DIR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["harbor", "dataset", "download", DATASET, "-o", str(DATASET_DIR.parent)], check=True
        )
    return DATASET_DIR


def pick_subset(dataset_dir: Path, n: int = N_TASKS, seed: int = SEED) -> list[str]:
    """`n` tasks drawn with a fixed seed from those with 1 CPU, 2,048 MB and no GPU."""
    ok = []
    for d in sorted(dataset_dir.iterdir()):
        if not d.is_dir():
            continue
        env = tomllib.loads((d / "task.toml").read_text()).get("environment", {})
        if env.get("cpus") == 1 and env.get("memory_mb") == 2048 and not env.get("gpus"):
            ok.append(d.name)
    return sorted(random.Random(seed).sample(ok, n))


def job_command(
    agent: str,
    tasks: list[str],
    model: str,
    name: str,
    variant: str | None = None,
    concurrent: int = 4,
) -> list[str]:
    cmd = [
        "harbor",
        "run",
        "-p",
        str(DATASET_DIR),
        "-a",
        agent,
        "-m",
        model,
        "-n",
        str(concurrent),
        "-o",
        str(JOBS),
        "--job-name",
        name,
        "-y",
        "-q",
    ]
    if variant:
        cmd += ["--ak", f"variant={variant}"]
    for t in tasks:
        cmd += ["-i", t]
    return cmd


def need_api() -> str:
    model = os.environ.get("FLAB_API_MODEL")
    if not model:
        raise SystemExit("set FLAB_API_MODEL (provider/model) and the provider's API key")
    return model


def run_job(
    agent: str, name: str, tasks: list[str], model: str, variant: str | None = None
) -> Path:
    folder = JOBS / name
    if any(folder.glob("*/result.json")):
        print(f"{name}: results already there, not running again")
        return folder
    subprocess.run(
        job_command(agent, tasks, model, name, variant),
        check=True,
        # the lab folder first, so Harbor can import this lab's agent; any PYTHONPATH already set
        # is kept after it
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(filter(None, [str(LAB), os.environ.get("PYTHONPATH")])),
        },
    )
    return folder
