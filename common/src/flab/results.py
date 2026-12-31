"""Write result files that say when, where and with what a number was measured.

Every number in a lab README must come from a run whose result file is committed
under that lab's `results/` folder. `write_result()` saves your numbers as JSON,
together with the date, hardware, OS, Python version, git commit and the version
of every installed package.

These files are committed to a public repo, so nothing here records who ran the
code or on which machine: no hostname, no user name, no home-directory paths.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any


def _run(cmd: list[str]) -> str | None:
    """Run a command and return its output, or None if it fails or prints nothing."""
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def cpu_name() -> str:
    """The CPU model, such as "Apple M1 Pro". On Apple silicon the GPU is on the same chip."""
    if sys.platform == "darwin":
        name = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        if name:
            return name
    elif sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def ram_gib() -> float | None:
    """Total memory in GiB, or None if it cannot be read."""
    if sys.platform == "darwin":
        out = _run(["sysctl", "-n", "hw.memsize"])
        return round(int(out) / 2**30, 1) if out else None
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        return None


def nvidia_gpus() -> list[str]:
    """One "name, memory" line per NVIDIA GPU, from nvidia-smi. Empty if there is none."""
    if shutil.which("nvidia-smi") is None:
        return []
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    return out.splitlines() if out else []


def git_commit() -> str | None:
    """The current commit, with "-dirty" if tracked files have uncommitted changes.

    A copy of the repo without `.git` (what gpu/gcp.sh copies to a rented machine) has the
    commit in a file named COMMIT at its root instead; that is used when git has nothing.
    """
    commit = _run(["git", "rev-parse", "HEAD"])
    if commit and _run(["git", "status", "--porcelain", "--untracked-files=no"]):
        commit += "-dirty"
    if commit is None:
        marker = Path(__file__).resolve().parents[3] / "COMMIT"
        if marker.is_file():
            commit = marker.read_text().strip() or None
    return commit


def installed_packages() -> dict[str, str]:
    """Name and version of every package installed in this Python environment."""
    packages = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            packages[name.lower().replace("_", "-")] = dist.version
    return dict(sorted(packages.items()))


def env_info() -> dict[str, Any]:
    """Everything a reader needs to know about where a result came from."""
    return {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "hardware": {
            "machine": platform.machine(),
            "cpu": cpu_name(),
            "cpu_count": os.cpu_count(),
            "ram_gib": ram_gib(),
            "nvidia_gpus": nvidia_gpus(),
        },
        "os": platform.platform(),
        "python": platform.python_version(),
        "git_commit": git_commit(),
        "packages": installed_packages(),
    }


def results_dir(package: str | None) -> Path:
    """The folder a lab step writes its result files to.

    The path is relative to the current directory; each lab's run.sh changes into the lab
    folder before it runs a step, so the files land in that lab.

    `package` is the step's `__package__`: "solution" or "starter". Only a full-size run
    of the solution writes to `results/`, the folder that is committed. Starter code, and
    any run with FLAB_SMALL=1 (what scripts/run_all.sh sets), writes to
    `outputs/<package>/` or `outputs/<package>-small/`, which git ignores, so trying
    things out never overwrites a committed result.
    """
    small = os.environ.get("FLAB_SMALL") == "1"
    if package == "solution" and not small:
        return Path("results")
    return Path("outputs") / f"{package or 'script'}{'-small' if small else ''}"


def write_result(path: str | Path, result: dict[str, Any]) -> Path:
    """Write `result` and the environment it was measured in to a JSON file.

    The file has two keys: "result" (your numbers, unchanged) and "environment"
    (from `env_info()`). Parent folders are created if needed. Returns the path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"result": result, "environment": env_info()}
    path.write_text(json.dumps(record, indent=2, default=str) + "\n")
    return path
