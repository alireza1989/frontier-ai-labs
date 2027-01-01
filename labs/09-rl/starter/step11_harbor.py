# Same as solution/step11_harbor.py: nothing to write in this file.
"""Step 11, second part: score the models' greedy answers in Harbor, in Docker.

Run with ./run.sh step11-harbor on a laptop with Docker, after fetching step 11's results from
the GPU machine (it needs results/step11_answers.json, not a GPU).

For each model, the 60 held-out tasks are written in Harbor's format (as in step 5) with a
solve.sh that writes that model's greedy reply to /app/answer.sql, and Harbor's oracle agent
replays them, so Harbor's own run and verifier score the model's answers. The check: each
answer passes in Harbor (reward at least 0.9) exactly when it passed with the training reward
in step 11. Harbor's verifier scores a reply without a ```sql fence as if it had one, so the
reward itself can be 1.0 in Harbor where training gave 0.9; whether the query is right is the
same. Writes step11_harbor.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from flab import write_result

from . import harbor_tasks, rlconfig, step5
from . import tasks as T


def agreement(local: dict[str, dict], harbor: dict[str, float]) -> dict:
    """Pass or fail (reward at least 0.9) in Harbor against the training reward, task by task.
    Harbor names a task me/sql-<id>."""
    same, missing = 0, []
    for tid, r in local.items():
        h = harbor.get(f"me/sql-{tid}")
        if h is None:
            missing.append(tid)
            continue
        same += (h >= 0.9) == (r["reward"] >= 0.9)
    scored = len(local) - len(missing)
    return {
        "tasks": len(local),
        "scored_in_harbor": scored,
        "same_pass_or_fail": same,
        "missing": missing,
        "harbor_pass_rate": sum(v >= 0.9 for v in harbor.values()) / max(len(harbor), 1),
        "training_reward_pass_rate": sum(r["reward"] >= 0.9 for r in local.values()) / len(local),
        "verdict": scored == len(local) and same == scored,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true", help="score the answers of step11 --smoke")
    a = ap.parse_args()
    out = rlconfig.results(__package__, a.smoke)
    answers_path = out / "step11_answers.json"
    if not answers_path.exists():
        raise SystemExit(f"{answers_path} is missing: run step 11 and fetch its results first")
    answers = json.loads(answers_path.read_text())
    dbs = T.build_dbs(Path("outputs/dbs"))
    by_id = {t["id"]: t for t in T.read_jsonl(Path("tasks/heldout.jsonl"))}
    per_model = {}
    for model, replies in answers.items():
        root = Path("outputs") / ("harbor_step11" + ("_smoke" if a.smoke else "")) / model
        tasks = [by_id[tid] for tid in replies]
        harbor_tasks.write_all(root, tasks, dbs, {tid: r["reply"] for tid, r in replies.items()})
        rewards = step5.docker_oracle(root, f"step11{'-smoke' if a.smoke else ''}-{model}")
        per_model[model] = {**agreement(replies, rewards), "harbor_rewards": rewards}
        print(model, {k: v for k, v in per_model[model].items() if k != "harbor_rewards"})
    result = {"per_model": per_model, "check": all(m["verdict"] for m in per_model.values())}
    print(f"wrote {write_result(out / 'step11_harbor.json', result)}")


if __name__ == "__main__":
    main()
