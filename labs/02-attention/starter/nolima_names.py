# Same as solution/nolima_names.py: nothing to write in this file.
"""How often names appear in NoLiMa's five long haystack books (a check for step 6's write-up).

Run with `uv run python -m solution.nolima_names` from the lab folder. It needs no GPU, only the
network once to download the books (about 6 MB, the same files step 6 uses). It counts whole-word
matches of each name in each book and writes the counts, not any book text, to
nolima_book_names.json in the results folder.

The names are the wrong answers step 6's README quotes for 32k and 128k ("Checker", "Rebecca",
"Lexy"), and NoLiMa's own needle characters for comparison.
"""

from __future__ import annotations

import re
import sys

from flab import write_result

from .longctx import NOLIMA_BOOKS, NOLIMA_REPO, NOLIMA_REVISION, nolima_data
from .tier1 import OUT

QUOTED = ["Checker", "Rebecca", "Lexy"]


def count_names(books: dict[int, list[str]], names: list[str]) -> dict[str, dict[int, int]]:
    """Whole-word matches of each name in each book's text."""
    texts = {b: "\n".join(lines) for b, lines in books.items()}
    return {
        name: {b: len(re.findall(rf"\b{re.escape(name)}\b", t)) for b, t in sorted(texts.items())}
        for name in names
    }


def main() -> int:
    needle_set, books = nolima_data()
    characters = sorted({c for exp in needle_set for c in exp.get("character_set") or []})
    counts = count_names(books, QUOTED + characters)
    for name, per_book in counts.items():
        print(f"{name:10} " + " ".join(f"{n:>5}" for n in per_book.values()))
    path = write_result(
        OUT / "nolima_book_names.json",
        {
            "what": "whole-word matches of each name in each of NoLiMa's rand_shuffle_long books",
            "dataset": NOLIMA_REPO,
            "revision": NOLIMA_REVISION,
            "books": NOLIMA_BOOKS,
            "quoted_wrong_answers": QUOTED,
            "needle_characters": characters,
            "counts": counts,
        },
    )
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
