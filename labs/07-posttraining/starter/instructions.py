# Same as solution/instructions.py: nothing to write in this file.
"""Scorers for step 1's instruction-following prompts, in the style of IFEval.

Each prompt in prompts.json names one check with its arguments. A check takes the
model's answer and returns True if the answer followed the instruction. The checks
only look at form (case, length, bullets, JSON), so a script can score them the same
way before and after training; whether the content is any good is left to reading
the answers.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

PROMPTS_FILE = Path(__file__).resolve().parents[1] / "prompts.json"


def clean(answer: str) -> str:
    """The answer without an empty <think></think> block in front, and without outer spaces."""
    return re.sub(r"^\s*<think>\s*</think>", "", answer).strip()


def all_lowercase(answer: str) -> bool:
    return any(c.isalpha() for c in answer) and answer == answer.lower()


def all_uppercase(answer: str) -> bool:
    return any(c.isalpha() for c in answer) and answer == answer.upper()


def bullet_count(answer: str, n: int) -> bool:
    """Exactly n lines, every one a bullet starting with "- " (blank lines are ignored)."""
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    return len(lines) == n and all(line.startswith("- ") for line in lines)


def max_words(answer: str, n: int) -> bool:
    return 0 < len(answer.split()) < n


def json_keys(answer: str, keys: list[str]) -> bool:
    """The answer is a JSON object with exactly these keys (a ```json fence is allowed)."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", answer.strip())
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return False
    return isinstance(value, dict) and sorted(value) == sorted(keys)


def no_commas(answer: str) -> bool:
    return bool(answer) and "," not in answer


def ends_with(answer: str, phrase: str) -> bool:
    return answer.rstrip().endswith(phrase)


def paragraph_count(answer: str, n: int) -> bool:
    paragraphs = [p for p in re.split(r"\n\s*\n", answer.strip()) if p.strip()]
    return len(paragraphs) == n


def angle_title(answer: str) -> bool:
    return re.search(r"<<[^<>\n]+>>", answer) is not None


def keyword_count(answer: str, word: str, n: int) -> bool:
    return len(re.findall(rf"\b{re.escape(word)}\b", answer, flags=re.IGNORECASE)) >= n


CHECKS = {
    f.__name__: f
    for f in (
        all_lowercase,
        all_uppercase,
        bullet_count,
        max_words,
        json_keys,
        no_commas,
        ends_with,
        paragraph_count,
        angle_title,
        keyword_count,
    )
}


def load_prompts() -> list[dict]:
    return json.loads(PROMPTS_FILE.read_text())["prompts"]


def prompts_sha256() -> str:
    return hashlib.sha256(PROMPTS_FILE.read_bytes()).hexdigest()


def score(prompt: dict, answer: str) -> bool:
    return CHECKS[prompt["check"]](clean(answer), **prompt["args"])
