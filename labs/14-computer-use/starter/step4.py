# Same as solution/step4.py: nothing to write in this file.
"""Step 4: package the tasks as a Harbor task set and run Harbor's oracle on them.

Run with ./run.sh step4            writes outputs/harbor_tasks/ and runs every task's solve.sh and
                                   checker on this machine, without Docker (a quick check)
        ./run.sh step4 --docker    also runs `harbor run -a oracle` (needs Docker); the brief's
                                   check
                                   is that the oracle passes every task
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from flab import results_dir, write_result

from . import harbor_tasks

OUT = results_dir(__package__)
ROOT = Path("outputs/harbor_tasks")


def docker_oracle() -> dict:
    jobs = Path("outputs/jobs")
    subprocess.run(
        [
            "harbor",
            "run",
            "-p",
            str(ROOT),
            "-a",
            "oracle",
            "-o",
            str(jobs),
            "--job-name",
            "oracle",
            "-y",
            "-q",
            "-n",
            "4",
        ],
        check=True,
    )
    rewards = {}
    for p in sorted((jobs / "oracle").glob("*/result.json")):
        r = json.loads(p.read_text())
        if "task_name" in r:
            rewards[r["task_name"]] = float(
                ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward", 0)
            )
    return rewards


def main() -> None:
    dirs = harbor_tasks.write_all(ROOT)
    print(f"wrote {len(dirs)} Harbor tasks to {ROOT}")
    result = {"tasks": len(dirs), "docker_oracle_rewards": "not run yet"}
    old = OUT / "step4_harbor.json"
    if old.exists():
        kept = json.loads(old.read_text())["result"].get("docker_oracle_rewards")
        if isinstance(kept, dict):
            result["docker_oracle_rewards"] = kept
    if "--docker" in sys.argv:
        rewards = docker_oracle()
        result["docker_oracle_rewards"] = rewards
        print(
            f"oracle in Docker: {sum(r >= 1 for r in rewards.values())} of {len(rewards)} score 1"
        )
    print(f"wrote {write_result(old, result)}")


if __name__ == "__main__":
    main()
