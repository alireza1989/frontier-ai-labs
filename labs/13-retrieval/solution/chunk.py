"""Chunking: pages into pieces of about 400 tokens, each starting with the page title."""

from __future__ import annotations

import re
from collections.abc import Callable

MAX_TOKENS = 400


def split_long(paragraph: str, budget: int, count: Callable[[str], int]) -> list[str]:
    """Cut a paragraph that is over `budget` tokens into pieces of at most `budget`, on
    line breaks where there are any and otherwise on word boundaries."""
    pieces, current = [], ""
    for unit in re.split(r"(?<=\n)|(?<=\s)", paragraph):
        if current and count(current + unit) > budget:
            pieces.append(current.strip())
            current = ""
        current += unit
    if current.strip():
        pieces.append(current.strip())
    return pieces


def chunk_page(page: dict, count: Callable[[str], int], max_tokens: int = MAX_TOKENS) -> list[dict]:
    """Split one page into chunks of at most `max_tokens` tokens, title included.

    Each chunk's text is the page title, a blank line, then whole paragraphs packed
    together until the next one would not fit. A paragraph longer than the budget is
    split by `split_long`. `count(text)` returns a text's length in tokens. A chunk is
    {"id": "<page id>#<n>", "page": page id, "text": ...}.
    """
    # BEGIN SOLUTION
    title = page["title"]
    budget = max_tokens - count(title + "\n\n")
    paragraphs = []
    for paragraph in re.split(r"\n\n+", page["text"]):
        if paragraph.strip():
            if count(paragraph) > budget:
                paragraphs += split_long(paragraph, budget, count)
            else:
                paragraphs.append(paragraph.strip())
    bodies, current = [], ""
    for paragraph in paragraphs:
        joined = f"{current}\n\n{paragraph}" if current else paragraph
        if current and count(joined) > budget:
            bodies.append(current)
            current = paragraph
        else:
            current = joined
    if current:
        bodies.append(current)
    return [
        {"id": f"{page['id']}#{n}", "page": page["id"], "text": f"{title}\n\n{body}"}
        for n, body in enumerate(bodies)
    ]
    # END SOLUTION
