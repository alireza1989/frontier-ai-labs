# Same as solution/gsm8k.py: nothing to write in this file.
"""GSM8K for Tier 1: the problems, the one prompt every model gets, and the answer check.

Steps 5 to 8 ask every model the same question in the same words and read its answer with the
same function, so that accuracy differences come from decoding (the brief's check for step 6).
Each model wraps the message in its own chat template; nothing else differs.

The problems are the first N of GSM8K's test split, downloaded once from the Hugging Face Hub at
a pinned commit and kept in outputs/data/ (git ignores it). Only `load_problems` needs a package
outside the standard library (huggingface_hub and pyarrow, both in the Tier 1 environments), and
it imports them inside, so the CPU tests can import this file.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

REPO = "openai/gsm8k"
REVISION = "740312add88f781978c0658806c59bc2815b9866"
FILE = "main/test-00000-of-00001.parquet"
DATA_DIR = Path("outputs") / "data"

PROMPT = (
    "{question}\n"
    "Solve the problem step by step. "
    'End your reply with a line of the form "The answer is N", where N is a number.'
)

NUMBER = r"-?\d[\d,]*(?:\.\d+)?"
# "The answer is 18", "the answer is: $1,250.", "The answer is **42**"
ANSWER_IS = re.compile(r"answer is[^0-9\-]{0,20}(" + NUMBER + ")", re.IGNORECASE)
ANY_NUMBER = re.compile(NUMBER)


def prompt(question: str) -> str:
    """The user message for one problem. Every model gets exactly this text."""
    return PROMPT.format(question=question.strip())


def to_number(text: str) -> float | None:
    """ "1,250" -> 1250.0, "18." -> 18.0; None if it is not a number."""
    text = text.replace(",", "").rstrip(".")
    try:
        return float(text)
    except ValueError:
        return None


def extract_answer(reply: str) -> float | None:
    """The model's final answer: the number after the last "answer is", or else the last number
    in the reply. None if the reply has no number."""
    found = ANSWER_IS.findall(reply)
    if not found:
        found = ANY_NUMBER.findall(reply)
    return to_number(found[-1]) if found else None


def gold_answer(solution: str) -> float:
    """GSM8K's reference answer: the number after "####" at the end of the worked solution."""
    value = to_number(solution.split("####")[-1].strip())
    if value is None:
        raise ValueError(f"no number after #### in {solution!r}")
    return value


def is_correct(reply: str, gold: float) -> bool:
    answer = extract_answer(reply)
    return answer is not None and abs(answer - gold) < 1e-6


def fingerprint(problems: list[dict]) -> str:
    """A short hash of the prompt template, the answer patterns and the problems' questions.
    Every result file stores it, and the reports compare it with expected_fingerprint(n) for the
    n problems the file ran."""
    h = hashlib.sha256()
    for part in (PROMPT, ANSWER_IS.pattern, ANY_NUMBER.pattern, REVISION):
        h.update(part.encode())
    for p in problems:
        h.update(p["question"].encode())
    return h.hexdigest()[:16]


def expected_fingerprint(n: int) -> str:
    """The fingerprint the current code gives for the first `n` problems (the reports compare
    each result file's stored one with it)."""
    return fingerprint(load_problems(n))


def load_problems(n: int) -> list[dict]:
    """The first `n` problems of the test split: id, question, gold answer."""
    path = DATA_DIR / f"gsm8k_test_{REVISION[:8]}.json"
    if not path.exists():
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        local = hf_hub_download(REPO, FILE, repo_type="dataset", revision=REVISION)
        rows = pq.read_table(local).to_pylist()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps([{"question": r["question"], "answer": r["answer"]} for r in rows])
        )
    rows = json.loads(path.read_text())
    if n > len(rows):
        raise ValueError(f"asked for {n} problems; the test split has {len(rows)}")
    return [
        {"id": i, "question": r["question"], "gold": gold_answer(r["answer"])}
        for i, r in enumerate(rows[:n])
    ]
