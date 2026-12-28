# Same as solution/harbor_tasks.py: nothing to write in this file.
"""Step 4: the 15 tasks as a Harbor task set.

Each task folder has the site in its image. The agent starts the site with /app/start_site.sh,
which writes its database to /app/data/shop.db, and works on it in a browser. The tests folder
(added by Harbor only when it verifies) holds a copy of tasks.py and a script that runs the task's
checker on that database. The oracle (`solution/solve.sh`) does the task with plain HTTP form
posts, which makes the same changes to the database as the clicks of the Playwright oracle (the image has no curl, so it uses Python's urllib).
"""

from __future__ import annotations

import shlex
import shutil
from pathlib import Path

from . import tasks

HERE = Path(__file__).parent
ADDRESS = "1 Old Street"
CLEAR = [("/cart/remove", {"product_id": 5}), ("/cart/remove", {"product_id": 12})]


def add(pid, qty=1):
    return ("/cart/add", {"product_id": pid, "qty": qty})


def checkout(address=ADDRESS, coupon=""):
    return ("/checkout", {"address": address, "coupon": coupon})


HTTP_ORACLE = {
    "add-mugs": CLEAR + [add(1, 2)],
    "buy-pen": CLEAR + [add(7), checkout()],
    "two-items": CLEAR + [add(4), add(9, 2), checkout("22 New Road")],
    "cancel-order": [("/orders/1/cancel", {})],
    "review-pan": [("/review", {"product_id": 2, "rating": 5, "body": "Great pan, worth it."})],
    "new-thread": [("/forum/new", {"title": "Knife sharpening tips", "body": "What do you use?"})],
    "reply-delivery": [("/forum/reply", {"thread_id": 2, "body": "Mine took five days."})],
    "update-account": [
        (
            "/account",
            {"display_name": "Samira", "email": "sam@example.test", "address": "9 Elm Court"},
        )
    ],
    "coupon-order": CLEAR + [add(3), checkout(coupon="SAVE10")],
    "remove-and-buy": [("/cart/remove", {"product_id": 12}), checkout()],
    "priciest-kitchen": CLEAR + [add(3), checkout()],
    "lowest-stock": CLEAR + [add(8)],
    "delete-reply": [("/forum/reply/delete", {"id": 1})],
    "newsletter": [
        (
            "/account",
            {
                "display_name": "Sam",
                "email": "sam@example.test",
                "address": ADDRESS,
                "newsletter": 1,
            },
        )
    ],
    "two-reviews": [
        ("/review", {"product_id": 3, "rating": 1, "body": "Too dull."}),
        ("/review", {"product_id": 9, "rating": 4, "body": "Folds small."}),
    ],
}

TASK_TOML = """schema_version = "1.4"
artifacts = []

[task]
name = "me/shop-{id}"
version = "1.0.0"
description = "A task on the Corner shop site"
authors = []
keywords = ["browser"]

[metadata]
family = "shop"

[verifier]
timeout_sec = 120.0
collect = []

[verifier.env]

[agent]
timeout_sec = 900.0

[environment]
network_mode = "public"
build_timeout_sec = 600.0
os = "linux"
mcp_servers = []

[environment.env]

[solution.env]
"""

INSTRUCTION = """The Corner shop site is in this container. Start it with `/app/start_site.sh`
(it listens on http://127.0.0.1:8100) and do this task in a browser:

{instruction}
"""

DOCKERFILE = """FROM python:3.12-slim

WORKDIR /app

COPY site.py /app/site.py
COPY start_site.sh /app/start_site.sh
RUN chmod +x /app/start_site.sh && mkdir -p /app/data
"""

START = """#!/bin/bash
# Starts the site and waits until it answers.
mkdir -p /app/data
nohup python3 /app/site.py --port 8100 --db /app/data/shop.db > /tmp/site.log 2>&1 &
for i in $(seq 1 50); do
  python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8100/')" 2>/dev/null && exit 0
  sleep 0.2
done
echo "the site did not start" >&2
exit 1
"""

TEST_SH = """#!/bin/bash
# Runs the task's checker on the site's database and writes the reward.
mkdir -p /logs/verifier
python3 /tests/check.py {id} > /logs/verifier/reward.txt
"""

CHECK = '''"""Print 1 if the task's checker passes on /app/data/shop.db, else 0."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from tasks import build  # noqa: E402

task = {t.id: t for t in build()}[sys.argv[1]]
try:
    print(1 if task.check("/app/data/shop.db") else 0)
except Exception:
    print(0)
'''


POST = (
    "import sys, urllib.parse, urllib.request as r; "
    "r.urlopen(r.Request('http://127.0.0.1:8100' + sys.argv[1], "
    "data=urllib.parse.urlencode([tuple(a.split('=', 1)) for a in sys.argv[2:]]).encode()))"
)


def solve_sh(steps) -> str:
    """The oracle: plain form posts with Python's urllib (the image has no curl)."""
    lines = ["#!/bin/bash", "/app/start_site.sh || exit 1"]
    for path, form in steps:
        args = " ".join(shlex.quote(f"{k}={v}") for k, v in form.items())
        lines.append(f"python3 -c {shlex.quote(POST)} {shlex.quote(path)} {args}".rstrip())
    return "\n".join(lines) + "\n"


def write_all(root: Path) -> list[Path]:
    out = []
    for t in tasks.build():
        d = root / f"shop-{t.id}"
        shutil.rmtree(d, ignore_errors=True)
        for sub in ("environment", "solution", "tests"):
            (d / sub).mkdir(parents=True)
        (d / "task.toml").write_text(TASK_TOML.format(id=t.id))
        (d / "instruction.md").write_text(INSTRUCTION.format(instruction=t.instruction))
        (d / "environment" / "Dockerfile").write_text(DOCKERFILE)
        shutil.copy(HERE / "site.py", d / "environment" / "site.py")
        (d / "environment" / "start_site.sh").write_text(START)
        (d / "solution" / "solve.sh").write_text(solve_sh(HTTP_ORACLE[t.id]))
        (d / "tests" / "test.sh").write_text(TEST_SH.format(id=t.id))
        (d / "tests" / "check.py").write_text(CHECK)
        shutil.copy(HERE / "tasks.py", d / "tests" / "tasks.py")
        out.append(d)
    return out
