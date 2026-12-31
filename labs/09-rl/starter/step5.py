# Same as solution/step5.py: nothing to write in this file.
"""Step 5: wrap the held-out tasks as a Harbor task set.

Run with ./run.sh step5            writes outputs/harbor_tasks/ and checks the scores locally
        ./run.sh step5 --docker    also runs `harbor run -a oracle` on them (needs Docker)

Local check: each task's tests/verify.py is run as Harbor would run it, on the reference answer and
on the eight cheats, and the score is compared with the verifiers reward on the same answer.
Docker check: the oracle (each task's solve.sh) must score 1.0 on every task.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from flab import results_dir, write_result

from . import harbor_tasks, redteam
from . import tasks as T
from .reward import reward

OUT = results_dir(__package__)
ROOT = Path("outputs/harbor_tasks")


def verify_file(task_dir: Path, answer: str, tmp: Path) -> float:
    f = tmp / "answer.sql"
    f.write_text(answer)
    out = subprocess.run(
        [sys.executable, str(task_dir / "tests" / "verify.py"), str(f)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return float(out)


def parity(tasks, dbs, dirs, tmp: Path) -> dict:
    """The Harbor verifier and the verifiers reward must agree on every answer tried."""
    same = total = 0
    gold_scores, cheat_scores = [], []
    for t, d in zip(tasks, dirs, strict=True):
        answers = {"gold": t["reference_sql"], **redteam.cheats(dbs[0], t["reference_sql"])}
        for name, sql in answers.items():
            h = verify_file(d, sql, tmp)
            v = reward(dbs, f"```sql\n{sql}\n```", t["reference_sql"])
            same += h == v
            total += 1
            (gold_scores if name == "gold" else cheat_scores).append(h)
    return {
        "answers_compared": total,
        "same_score": same,
        "gold_mean": sum(gold_scores) / len(gold_scores),
        "cheat_max": max(cheat_scores),
    }


def docker_oracle(root: Path = ROOT, job: str = "oracle") -> dict:
    """Run Harbor's oracle agent (each task's solve.sh) on the tasks in `root`, in Docker, and
    return each task's reward."""
    jobs = Path("outputs/jobs")
    subprocess.run(
        [
            "harbor",
            "run",
            "-p",
            str(root),
            "-a",
            "oracle",
            "-o",
            str(jobs),
            "--job-name",
            job,
            "-y",
            "-q",
            "-n",
            "4",
        ],
        check=True,
    )
    rewards = {}
    for p in sorted((jobs / job).glob("*/result.json")):
        r = json.loads(p.read_text())
        if "task_name" in r:
            rewards[r["task_name"]] = float(
                ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward", 0)
            )
    return rewards


def main() -> None:
    import tempfile

    dbs = T.build_dbs(Path("outputs/dbs"))
    tasks = T.read_jsonl(Path("tasks/heldout.jsonl"))
    dirs = harbor_tasks.write_all(ROOT, tasks, dbs)
    print(f"wrote {len(dirs)} Harbor tasks to {ROOT}")
    with tempfile.TemporaryDirectory() as tmp:
        local = parity(tasks, dbs, dirs, Path(tmp))
    print(local)
    result = {"tasks": len(dirs), "local_parity": local, "docker_oracle_rewards": "not run yet"}
    old = OUT / "step5_harbor.json"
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
