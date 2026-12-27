# Same as solution/shared.py: nothing to write in this file.
"""Paths, sizes and prompts the steps share."""

from __future__ import annotations

import json
import os
from pathlib import Path

from . import handbook

SMALL = os.environ.get("FLAB_SMALL") == "1"
LAB = Path(__file__).resolve().parents[1]
DATA = LAB / "outputs" / ("data-small" if SMALL else "data")  # generated data, ignored by git
WORK = LAB / "outputs" / "work"  # trained weights, ignored by git
SEED = 0


def handbook_data() -> dict:
    """Facts, the training and test questions: built once, the same every time."""
    facts = handbook.build(SEED)
    train, test, test_ids = handbook.split(facts, SEED)
    return {"facts": facts, "train_qa": train, "test_qa": test, "test_ids": test_ids}


def question_prompt(tokenizer, question: str) -> str:
    """How a handbook question is put to the model: the question alone, in a chat turn."""
    from .modelio import chat_prompt

    return chat_prompt(tokenizer, question)


def score_handbook(
    model, tokenizer, qa: list[handbook.QA], max_tokens: int = 40
) -> tuple[float, list[str]]:
    """Share of `qa` answered correctly with no help, and the replies."""
    from .modelio import generate

    replies = generate(
        model, tokenizer, [question_prompt(tokenizer, q.question) for q in qa], max_tokens
    )
    right = [handbook.is_correct(r, q.answer) for r, q in zip(replies, qa, strict=True)]
    return sum(right) / len(right), replies


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))
