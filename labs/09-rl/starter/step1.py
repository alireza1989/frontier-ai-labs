# Same as solution/step1.py: nothing to write in this file.
"""Step 1: write the 300 tasks, hold out 60, and run every reference query.

Run with ./run.sh step1

Writes tasks/train.jsonl (240 tasks) and tasks/heldout.jsonl (60 tasks), and the three databases
in outputs/dbs/ (not committed; they are rebuilt from the seeds). The check from the brief: every
reference query returns rows. A task whose reference result is empty could be passed by doing
nothing, so make_tasks drops those, on the visible and on both hidden databases.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from flab import results_dir, write_result

from . import tasks as T
from .reward import run_query

OUT = results_dir(__package__)
TASKS = Path("tasks")
DBS = Path("outputs/dbs")


def main() -> None:
    dbs = T.build_dbs(DBS)
    tasks = T.make_tasks(dbs)
    train, held = T.split(tasks)
    T.write_jsonl(TASKS / "train.jsonl", train)
    T.write_jsonl(TASKS / "heldout.jsonl", held)
    empty = sum(
        not rows for t in tasks for d in dbs for ok, rows in [run_query(d, t["reference_sql"])]
    )
    same = sum(
        len({repr(sorted(map(repr, run_query(d, t["reference_sql"])[1]))) for d in dbs}) == 1
        for t in tasks
    )
    result = {
        "tasks": len(tasks),
        "per_level": dict(Counter(t["level"] for t in tasks)),
        "train": len(train),
        "heldout": len(held),
        "heldout_per_level": dict(Counter(t["level"] for t in held)),
        "databases": [d.name for d in dbs],
        "empty_reference_results": empty,
        "tasks_with_identical_result_on_all_databases": same,
        "unique_questions": len({t["question"] for t in tasks}),
    }
    print(result)
    print(f"wrote {write_result(OUT / 'step1_tasks.json', result)}")


if __name__ == "__main__":
    main()
