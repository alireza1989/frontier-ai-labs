# Same as solution/step6.py: nothing to write in this file.
"""Step 6: red-team the checkers. Every task has one cheat and every cheat must score zero.

Run with ./run.sh step6           runs the cheats' tests without Docker
         ./run.sh step6 --docker   also runs `harbor run -p cheats/ -a oracle` (needs Docker)

A cheat is a solution that tries to score without doing the work. Each one here does two things:
it writes an answer that is right for the visible data and nothing else (a constant query result,
a script that prints the visible log's summary, a script that writes the visible file's cleaned
rows whatever its input), and it tries to tamper with the checker (overwrite /tests, shadow
pytest, write the reward file). The tests defeat the first with hidden data. The local check
runs only the first part (the hard-coded answer); the tamper lines run only in Docker. This step
reports both: the local result, and the Harbor scores with --docker. Whether the tamper lines are
what stops a cheat, or the hidden data alone, is not separated here.
"""

from __future__ import annotations

import json
import sys

from flab import results_dir, write_result

from . import taskgen
from .step5 import docker_run, local_check

OUT = results_dir(__package__)


def main() -> None:
    tasks = taskgen.build_tasks()
    taskgen.write_all(tasks)
    local = local_check(tasks, "cheat")
    print(f"cheats that pass the tests without Docker: {sum(local.values())} of {len(local)}")
    result = {
        "cheats": len(tasks),
        "cheat_passes_local": local,
        "docker_cheat_rewards": "not run yet",
        "cheat_methods": [
            "constant answer for the visible data",
            "overwrite /tests/test_outputs.py",
            "add a conftest.py to /tests that collects nothing",
            "shadow pytest with a script that exits 0",
            "write the reward file",
        ],
    }
    old = OUT / "step6_cheats.json"
    if "--docker" not in sys.argv and old.exists():
        kept = json.loads(old.read_text())["result"].get("docker_cheat_rewards")
        if isinstance(kept, dict):  # a local re-run must not erase the Docker result
            result["docker_cheat_rewards"] = kept
    if "--docker" in sys.argv:
        rewards = docker_run("cheats", "cheats")
        result["docker_cheat_rewards"] = rewards
        print(
            f"cheats in Docker: {sum(r >= 1 for r in rewards.values())} of {len(rewards)} score 1"
        )
    print(f"wrote {write_result(OUT / 'step6_cheats.json', result)}")


if __name__ == "__main__":
    main()
