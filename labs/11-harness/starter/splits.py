# Same as solution/splits.py: nothing to write in this file.
"""Step 1: split 60 Terminal-Bench 2 tasks into 30 for development and 30 sealed.

The sealed names go to sealed.json now and nothing runs on them until step 8. The private tasks
(10) are copied from lab 12's twenty, the first ten of each family in order, so this lab and that
one share them.
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]


def split(names: list[str], seed: int = 0, n: int = 60) -> tuple[list[str], list[str]]:
    """Draw `n` of the tasks with a fixed seed; the first half is dev, the second sealed."""
    pool = random.Random(seed).sample(sorted(names), n)
    return sorted(pool[: n // 2]), sorted(pool[n // 2 :])


def copy_private_tasks(
    source: Path, dest: Path, per_family: tuple[int, int, int] = (4, 3, 3)
) -> list[str]:
    """Copy tasks from lab 12's tasks/ folder: so many of the sql, log and clean families."""
    picked = []
    for prefix, k in zip(("sql-", "log-", "clean-"), per_family, strict=True):
        picked += sorted(p.name for p in source.iterdir() if p.name.startswith(prefix))[:k]
    for name in picked:
        if (dest / name).exists():
            shutil.rmtree(dest / name)
        shutil.copytree(source / name, dest / name)
    return picked


def write_splits(path: Path, dev: list[str], sealed: list[str]) -> None:
    path.write_text(json.dumps({"dev": dev, "sealed": sealed}, indent=1) + "\n")
