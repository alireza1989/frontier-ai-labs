# Same as solution/bench.py: nothing to write in this file.
"""Run Terminal-Bench 2 through Harbor with this lab's harness (the lab 10 agent, extended).

Paid calls need `--yes` and FLAB_API_MODEL (Harbor's provider/model form). The key is read from
the provider's own environment variable. This is lab 10's helper with a 60-task pool for the
dev/sealed split.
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
SPLIT_FILE = LAB / "splits.json"
N_TASKS, SEED = 60, 0
LOOP_AGENT = "solution.harbor_agent:LoopAgent"


def download_dataset() -> Path:
    if not DATASET_DIR.exists():
        DATASET_DIR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["harbor", "dataset", "download", DATASET, "-o", str(DATASET_DIR.parent)], check=True
        )
    return DATASET_DIR


def eligible(dataset_dir: Path) -> list[str]:
    """The tasks with 1 CPU, 2,048 MB and no GPU, so one memory override fits all of them."""
    ok = []
    for d in sorted(dataset_dir.iterdir()):
        if not d.is_dir():
            continue
        env = tomllib.loads((d / "task.toml").read_text()).get("environment", {})
        if env.get("cpus") == 1 and env.get("memory_mb") == 2048 and not env.get("gpus"):
            ok.append(d.name)
    return ok


def pick_subset(dataset_dir: Path, n: int = N_TASKS, seed: int = SEED) -> list[str]:
    """`n` tasks drawn with a fixed seed from the eligible ones."""
    return sorted(random.Random(seed).sample(eligible(dataset_dir), n))


def job_command(
    agent: str,
    tasks: list[str],
    model: str,
    name: str,
    variant: str | None = None,
    concurrent: int = 4,
    memory_mb: int | None = None,
    path: str | None = None,
    settings_file: str | None = None,
) -> list[str]:
    cmd = [
        "harbor",
        "run",
        "-p",
        path or str(DATASET_DIR),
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
    if settings_file:
        cmd += ["--ak", f"settings_file={settings_file}"]
    if memory_mb is not None:
        cmd += ["--override-memory-mb", str(memory_mb)]
    for t in tasks:
        cmd += ["-i", t]
    return cmd


def need_api() -> str:
    model = os.environ.get("FLAB_API_MODEL")
    if not model:
        raise SystemExit("set FLAB_API_MODEL (provider/model) and the provider's API key")
    if not (os.environ.get("FLAB_PRICE_IN") and os.environ.get("FLAB_PRICE_OUT")):
        raise SystemExit(
            "set FLAB_PRICE_IN and FLAB_PRICE_OUT (dollars per million tokens), or cost reads $0"
        )
    return model


def prices() -> tuple[float, float]:
    """Dollars per million input and output tokens, from FLAB_PRICE_IN and FLAB_PRICE_OUT.
    Call need_api() first: it refuses to go on without them."""
    return float(os.environ["FLAB_PRICE_IN"]), float(os.environ["FLAB_PRICE_OUT"])


def run_job(
    agent: str,
    name: str,
    tasks: list[str],
    model: str,
    variant: str | None = None,
    memory_mb: int | None = None,
    path: str | None = None,
    settings_file: str | None = None,
) -> Path:
    folder = JOBS / name
    if len(list(folder.glob("*/result.json"))) >= len(tasks):
        print(f"{name}: results already there, not running again")
        return folder
    subprocess.run(
        job_command(
            agent,
            tasks,
            model,
            name,
            variant,
            memory_mb=memory_mb,
            path=path,
            settings_file=settings_file,
        ),
        check=True,
        env={**os.environ, "PYTHONPATH": str(LAB)},
    )
    return folder
