# Starter version of solution/judge.py: write the parts marked TODO.
# (Made from the solution by scripts/make_starter.py.)
"""Step 8: calibrate an LLM judge against hand labels, scoring every pair in both orders.

A pair is two agent outputs for the same task. The human label says which is better ("A" or "B",
or "tie"). The judge sees the pair twice, once as (A, B) and once as (B, A), and each time
answers "first" or "second". Mapped back to the original names, the two answers agree if the
judge picked the same output both times. If they don't, the judge's verdict depends on the order
alone, which is position bias.
"""

from __future__ import annotations

PROMPT = (
    "Below is a task and two attempts at it. Decide which attempt did the task better. Reply "
    "with one word, first or second.\n\nTask:\n{task}\n\nFirst attempt:\n{first}\n\n"
    "Second attempt:\n{second}"
)


def pick(reply: str) -> str | None:
    """'first', 'second' or None from the judge's reply."""
    text = reply.strip().lower()
    for word in ("first", "second"):
        if text.startswith(word):
            return word
    return None


def to_original(choice: str | None, swapped: bool) -> str | None:
    """Map the judge's 'first'/'second' back to 'A'/'B' for a pair shown as (A, B) or (B, A)."""
    if choice is None:
        return None
    return {"first": "B" if swapped else "A", "second": "A" if swapped else "B"}[choice]


def agreement(human: list[str], judged: list[str | None]) -> float:
    """Share of pairs where the judge's verdict equals the human label (ties and unparsed
    replies count as disagreement)."""
    raise NotImplementedError("TODO: write agreement, see its docstring")


def flip_rate(in_order: list[str | None], swapped: list[str | None]) -> float:
    """Share of pairs where the verdict changed when only the order changed."""
    raise NotImplementedError("TODO: write flip_rate, see its docstring")


def summarise(human: list[str], in_order: list[str | None], swapped: list[str | None]) -> dict:
    return {
        "pairs": len(human),
        "agreement_in_order": agreement(human, in_order),
        "agreement_swapped": agreement(human, swapped),
        "flip_rate": flip_rate(in_order, swapped),
    }
