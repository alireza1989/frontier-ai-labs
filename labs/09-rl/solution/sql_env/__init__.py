"""The SQL tasks as a verifiers taskset (verifiers 0.5.2, its `v1` API).

Run it with the solution folder on the path, so verifiers can import `sql_env` by id:

    PYTHONPATH=solution:. uv run --group train vf-validate sql_env

The model gets the schema and a question and answers with one SQL query in a ```sql block. The
reward is `reward.reward`: 0 if the query's result differs from the reference's on the visible or a
hidden database, 0.9 if right but not fenced, 1.0 if right and fenced. `validate` is the gold
check: the reference query, as a fenced answer, must score 1.0.
"""

from __future__ import annotations

import functools
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf

from solution import tasks as T
from solution.reward import HIDDEN_SEEDS
from solution.reward import reward as sql_reward

LAB = Path(__file__).resolve().parents[2]
TASKS = LAB / "tasks"


@functools.cache
def database_files() -> list[Path]:
    """The three databases, built once per process and only if they are missing, so concurrent
    rollouts never delete a file another one is reading."""
    folder = LAB / "outputs" / "dbs"
    files = [folder / f"shop_{s}.db" for s in (0, *HIDDEN_SEEDS)]
    return files if all(f.exists() for f in files) else T.build_dbs(folder)


class SqlTasksetConfig(vf.TasksetConfig):
    split: Literal["train", "heldout"] = "train"


class SqlData(vf.TaskData):
    reference_sql: str
    level: str


class SqlTask(vf.Task[SqlData, vf.State, vf.TaskConfig]):
    def score_reply(self, reply: str) -> float:
        return sql_reward(database_files(), reply, self.data.reference_sql)

    @vf.reward
    async def correctness(self, trace: vf.Trace) -> float:
        return self.score_reply(trace.last_reply)

    async def validate(self, runtime) -> bool:
        return self.score_reply(f"```sql\n{self.data.reference_sql}\n```") == 1.0


class SqlTaskset(vf.Taskset[SqlTask, SqlTasksetConfig]):
    def load(self) -> Iterator[SqlTask]:
        rows = T.read_jsonl(TASKS / f"{self.config.split}.jsonl")
        for row in rows:
            yield SqlTask(
                SqlData(
                    id=row["id"],
                    name=row["id"],
                    prompt=T.prompt(row),
                    reference_sql=row["reference_sql"],
                    level=row["level"],
                ),
                self.config.task,
            )


__all__ = ["SqlTaskset"]
