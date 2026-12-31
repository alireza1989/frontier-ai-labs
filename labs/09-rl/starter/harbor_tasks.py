# Same as solution/harbor_tasks.py: nothing to write in this file.
"""Step 5: the held-out tasks as a Harbor task set.

Each task is a folder in Harbor's format (see https://harborframework.com/docs). The agent sees
/app/shop.db (the visible database) and writes its query to /app/answer.sql. The tests folder,
which Harbor adds only when it verifies, holds the two hidden databases, the reference query and
a copy of reward.py; `tests/verify.py` scores the answer with the same function the verifiers
environment uses, so the same answer gets the same score in both places.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from . import tasks as T

HERE = Path(__file__).parent

TASK_TOML = """schema_version = "1.4"
artifacts = []

[task]
name = "me/sql-{id}"
version = "1.0.0"
description = "Write /app/answer.sql"
authors = []
keywords = ["sql"]

[metadata]
level = "{level}"

[verifier]
timeout_sec = 120.0
collect = []

[verifier.env]

[agent]
timeout_sec = 600.0

[environment]
network_mode = "public"
build_timeout_sec = 600.0
os = "linux"
mcp_servers = []

[environment.env]

[solution.env]
"""

INSTRUCTION = """{prompt}

The database is at /app/shop.db. Write your query, and only the query, to /app/answer.sql.
"""

TEST_SH = """#!/bin/bash
# Scores /app/answer.sql with reward.py and writes the reward (0, 0.9 or 1.0).
mkdir -p /logs/verifier
python3 /tests/verify.py /app/answer.sql > /logs/verifier/reward.txt
"""

VERIFY = '''"""Score an answer file and print the reward (same as the verifiers environment)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from reward import reward  # noqa: E402

here = Path(__file__).parent
dbs = [here / "dbs" / n for n in ("shop_0.db", "shop_101.db", "shop_102.db")]
try:
    answer = Path(sys.argv[1]).read_text()
except OSError:
    answer = ""
# A bare query is scored as the fenced answer it stands for; a file that already has a fence is
# scored as it is.
if "```" not in answer:
    answer = "```sql\\n" + answer + "\\n```"
print(reward(dbs, answer, (here / "reference.sql").read_text()))
'''

DOCKERFILE = """FROM python:3.12-slim

WORKDIR /app

COPY shop.db /app/shop.db
"""


def write_task(root: Path, task: dict, dbs: list[Path], answer: str | None = None) -> Path:
    """One task folder. Its solution/solve.sh writes the reference query to /app/answer.sql, or
    `answer` (a model's reply, step 11) if one is given, so Harbor's oracle agent replays it."""
    d = root / f"sql-{task['id']}"
    shutil.rmtree(d, ignore_errors=True)
    for sub in ("environment", "solution", "tests/dbs"):
        (d / sub).mkdir(parents=True)
    (d / "task.toml").write_text(TASK_TOML.format(**task))
    (d / "instruction.md").write_text(INSTRUCTION.format(prompt=T.prompt(task)))
    (d / "environment" / "Dockerfile").write_text(DOCKERFILE)
    shutil.copy(dbs[0], d / "environment" / "shop.db")
    text = task["reference_sql"] if answer is None else answer
    (d / "solution" / "solve.sh").write_text(
        "#!/bin/bash\ncat > /app/answer.sql <<'FLAB_ANSWER_EOF'\n" + text + "\nFLAB_ANSWER_EOF\n"
    )
    (d / "tests" / "test.sh").write_text(TEST_SH)
    (d / "tests" / "verify.py").write_text(VERIFY)
    (d / "tests" / "reference.sql").write_text(task["reference_sql"])
    shutil.copy(HERE / "reward.py", d / "tests" / "reward.py")
    for db in dbs:
        shutil.copy(db, d / "tests" / "dbs" / db.name)
    return d


def write_all(
    root: Path, tasks: list[dict], dbs: list[Path], answers: dict[str, str] | None = None
) -> list[Path]:
    root.mkdir(parents=True, exist_ok=True)
    return [write_task(root, t, dbs, (answers or {}).get(t["id"])) for t in tasks]
