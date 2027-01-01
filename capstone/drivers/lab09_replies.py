"""The run stage's reply check: score each local model's SQL trials the way lab 09's training did.

In Harbor a SQL task passes only if the agent writes its query to /app/answer.sql with the bash
tool. Lab 09 trained the model to answer in one reply, with the query in a ```sql block, and
scored that reply directly (reward.reward). This reads the last reply of every SQL trial in the
given Harbor jobs (the agent's trajectory.jsonl) and scores it with lab 09's own reward on lab 09's
databases, so the two ways of scoring the same reply can be set side by side. It changes nothing
in runs.json; the check is a reading aid, not a result of the harness.
"""

from __future__ import annotations

import json
from pathlib import Path

import _spec


def last_reply(trial: Path) -> str:
    text = ""
    path = trial / "agent" / "trajectory.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            event = json.loads(line)
            if event.get("event") == "model_reply" and event.get("who") == "agent":
                text = event.get("text") or ""
    return text


def main(spec: dict) -> None:
    from solution import reward
    from solution import tasks as T

    held_out = {t["id"]: t for t in T.read_jsonl(Path(spec["lab_dir"]) / "tasks" / "heldout.jsonl")}
    dbs = T.build_dbs(Path("dbs"))
    out = {}
    for label, jobs in spec["jobs"].items():
        rows = []
        for job in jobs:
            for path in sorted(Path(job).glob("*/result.json")):
                r = json.loads(path.read_text())
                task_id = r["task_name"].split("/")[-1].removeprefix("sql-")
                reply = last_reply(path.parent)
                rewards = (r.get("verifier_result") or {}).get("rewards") or {}
                rows.append(
                    {
                        "task": task_id,
                        "harbor_reward": rewards.get("reward"),
                        "lab09_reward": reward.reward(
                            dbs, reply, held_out[task_id]["reference_sql"]
                        ),
                        "has_sql_block": "```sql" in reply.lower(),
                    }
                )
        n = len(rows)
        out[label] = {
            "trials": n,
            "harbor_passed": sum((x["harbor_reward"] or 0) >= 1 for x in rows),
            "lab09_reward_1": sum(x["lab09_reward"] >= 1 for x in rows),
            "lab09_reward_above_0": sum(x["lab09_reward"] > 0 for x in rows),
            "replies_with_sql_block": sum(x["has_sql_block"] for x in rows),
            "rows": rows,
        }
        print(
            f"{label}: {n} SQL trials, Harbor passed {out[label]['harbor_passed']}, lab 09's "
            f"reward would give full marks to {out[label]['lab09_reward_1']}"
        )
    _spec.finish(spec, out)


if __name__ == "__main__":
    main(_spec.load())
