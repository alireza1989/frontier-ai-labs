# Same as solution/step5.py: nothing to write in this file.
"""Step 5: write 20 private tasks in Harbor's format, each with an oracle solution.

Run with ./run.sh step5           writes tasks/ and cheats/, checks them without Docker
         ./run.sh step5 --docker   also runs `harbor run -p tasks/ -a oracle` (needs Docker)

The tasks are three families (7 SQL queries, 7 log summaries, 6 data-cleaning scripts); see
taskgen.py. The brief asks for tasks "from your own work". These are not: they are made-up
data of the same three kinds, so the repo has no private data in it. A reader should replace
them with their own.

The check without Docker runs each task's tests on its oracle files in a temp folder. The check
with Docker is the brief's: the oracle must score 1 on every task.
"""

from __future__ import annotations

import json
import subprocess
import sys

from flab import results_dir, write_result

from . import bench, stats, taskgen

OUT = results_dir(__package__)


def local_check(tasks, solutions: str) -> dict:
    import tempfile
    from pathlib import Path

    out = {}
    with tempfile.TemporaryDirectory() as d:
        for t in tasks:
            files = t.oracle if solutions == "oracle" else t.cheat
            ok, tail = taskgen.run_local(t, files, Path(d) / t.name)
            out[t.name] = ok
    return out


def docker_run(folder: str, name: str) -> dict[str, float]:
    jobs = bench.JOBS
    subprocess.run(
        [
            "harbor",
            "run",
            "-p",
            str(taskgen.LAB / folder),
            "-a",
            "oracle",
            "-o",
            str(jobs),
            "--job-name",
            name,
            "-y",
            "-q",
            "-n",
            "4",
        ],
        check=True,
    )
    return {t["task"]: t["reward"] for t in stats.read_job(jobs / name).values()}


def main() -> None:
    tasks = taskgen.build_tasks()
    names = taskgen.write_all(tasks)
    print(f"wrote {len(names)} tasks to tasks/ and cheats/")
    oracle = local_check(tasks, "oracle")
    print(f"oracle passes without Docker: {sum(oracle.values())} of {len(oracle)}")
    result = {
        "tasks": names,
        "families": {f: sum(t.family == f for t in tasks) for f in ("sql", "log", "clean")},
        "oracle_passes_local": oracle,
        "docker_oracle_rewards": "not run yet",
    }
    old = OUT / "step5_tasks.json"
    if "--docker" not in sys.argv and old.exists():
        kept = json.loads(old.read_text())["result"].get("docker_oracle_rewards")
        if isinstance(kept, dict):  # a local re-run must not erase the Docker result
            result["docker_oracle_rewards"] = kept
    if "--docker" in sys.argv:
        rewards = docker_run("tasks", "oracle")
        result["docker_oracle_rewards"] = rewards
        print(
            f"oracle in Docker: {sum(r >= 1 for r in rewards.values())} of {len(rewards)} score 1"
        )
    print(f"wrote {write_result(OUT / 'step5_tasks.json', result)}")


if __name__ == "__main__":
    main()
