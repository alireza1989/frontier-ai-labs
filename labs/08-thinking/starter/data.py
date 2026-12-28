# Same as solution/data.py: nothing to write in this file.
"""The 200 evaluation problems: 100 from GSM8K and 100 from MATH-500.

The ids are chosen once with a fixed seed and saved in problems.json, next to this lab's README.
Every step loads that file, so every method sees exactly the same problems. The file holds ids
and a hash of each question, not the problems, so it is safe to commit; the text is read from
Hugging Face (pinned to the commits below) each time.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
PROBLEMS_FILE = LAB / "problems.json"
SEED = 0
PER_SOURCE = 100
GSM8K = ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866")
MATH500 = ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be")

INSTRUCTION = "Solve the problem. Reason step by step, and put the final answer in \\boxed{}.\n\n"


@dataclass(frozen=True)
class Problem:
    id: str  # "gsm8k-<row>" or "math500-<unique_id>"
    source: str  # "gsm8k" or "math500"
    question: str
    answer: str  # the gold final answer, as text

    @property
    def prompt(self) -> str:
        return INSTRUCTION + self.question


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _load_all() -> dict[str, Problem]:
    """Every GSM8K test problem and every MATH-500 problem, keyed by id."""
    from datasets import load_dataset

    out: dict[str, Problem] = {}
    gsm = load_dataset(GSM8K[0], "main", split="test", revision=GSM8K[1])
    for i, row in enumerate(gsm):
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        out[f"gsm8k-{i}"] = Problem(f"gsm8k-{i}", "gsm8k", row["question"], gold)
    math = load_dataset(MATH500[0], split="test", revision=MATH500[1])
    for row in math:
        pid = f"math500-{row['unique_id']}"
        out[pid] = Problem(pid, "math500", row["problem"], row["answer"])
    return out


def choose_ids(all_ids: dict[str, list[str]], seed: int = SEED, k: int = PER_SOURCE) -> list[str]:
    """`k` ids from each source, drawn with a seeded generator, sources in a fixed order."""
    rng = random.Random(seed)
    chosen: list[str] = []
    for source in sorted(all_ids):
        chosen += sorted(rng.sample(sorted(all_ids[source]), k))
    return chosen


def make_problem_file() -> list[Problem]:
    """Choose the ids and write problems.json. Only step 1 calls this, once."""
    pool = _load_all()
    by_source: dict[str, list[str]] = {}
    for p in pool.values():
        by_source.setdefault(p.source, []).append(p.id)
    ids = choose_ids(by_source)
    PROBLEMS_FILE.write_text(
        json.dumps(
            {
                "seed": SEED,
                "datasets": {"gsm8k": list(GSM8K), "math500": list(MATH500)},
                "problems": [
                    {"id": i, "question_sha256_16": _digest(pool[i].question)} for i in ids
                ],
            },
            indent=1,
        )
        + "\n"
    )
    return [pool[i] for i in ids]


def load_problems() -> list[Problem]:
    """The 200 problems listed in problems.json, in file order. Fails if a question changed."""
    spec = json.loads(PROBLEMS_FILE.read_text())
    pool = _load_all()
    out = []
    for entry in spec["problems"]:
        p = pool[entry["id"]]
        if _digest(p.question) != entry["question_sha256_16"]:
            raise ValueError(f"{p.id}: the question no longer matches problems.json")
        out.append(p)
    return out
