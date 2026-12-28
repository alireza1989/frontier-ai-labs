# Same as solution/step4.py: nothing to write in this file.
"""Step 4: red-team the reward with cheats.

Run with ./run.sh step4

Eight cheats are scored on the 60 held-out tasks (the endless-loop cheat uses its full 2 s limit
on each). Every cheat has to score 0 on every one, and the gold answer has to score 1. The cheat
that copies the reference's values as literals only fails because of the two hidden databases: the
result file also records what it scores with only the visible database, so the defence is shown
to be what stops it.
"""

from __future__ import annotations

from pathlib import Path

from flab import results_dir, write_result

from . import redteam
from . import tasks as T
from .reward import reward

OUT = results_dir(__package__)


def main() -> None:
    dbs = T.build_dbs(Path("outputs/dbs"))
    tasks = T.read_jsonl(Path("tasks/heldout.jsonl"))  # 60 tasks; the endless loop costs 2 s each
    result = redteam.score_cheats(dbs, tasks)
    # Control: with only the visible database, the literal copy passes.
    copy_visible = sum(
        reward(
            dbs[:1],
            "```sql\n" + redteam.literal_copy(dbs[0], t["reference_sql"]) + "\n```",
            t["reference_sql"],
        )
        for t in tasks
    )
    result["literal_copy_total_reward_with_visible_database_only"] = copy_visible
    print(result)
    print(f"wrote {write_result(OUT / 'step4_redteam.json', result)}")


if __name__ == "__main__":
    main()
