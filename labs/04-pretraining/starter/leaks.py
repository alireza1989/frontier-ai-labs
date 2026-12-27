# Starter version of solution/leaks.py: write the parts marked TODO.
# (Made from the solution by scripts/make_starter.py.)
"""Find evaluation text inside a training corpus by looking for shared runs of 13 words.

The usual contamination check (GPT-3's paper used 13-grams): lower-case the text, keep only
letters and digits, cut it into every run of 13 consecutive words, and look for the same run
in the other text. Two pages that share a run of 13 words in a row almost certainly share a
sentence. It checks the text, not ids or urls.
"""

from __future__ import annotations

import re

import numpy as np

N = 13
_WORD = re.compile(r"[a-z0-9]+")


def normalise(text: str) -> list[str]:
    """Lower-cased words, with punctuation and spacing dropped."""
    return _WORD.findall(text.lower())


def shingles(text: str, n: int = N) -> list[int]:
    """A hash for every run of n consecutive words. A text shorter than n words has none."""
    raise NotImplementedError("TODO: write shingles, see its docstring")


class Index:
    """The shingles of a set of evaluation texts, each remembered with the text it came from."""

    def __init__(self, texts: list[str]):
        keys, owners = [], []
        for owner, text in enumerate(texts):
            hs = shingles(text)
            keys += hs
            owners += [owner] * len(hs)
        order = np.argsort(np.array(keys, dtype=np.int64), kind="stable")
        self.keys = np.array(keys, dtype=np.int64)[order]
        self.owners = np.array(owners, dtype=np.int64)[order]
        self.n_texts = len(texts)

    def matches(self, text: str) -> tuple[int, set[int]]:
        """(how many of its shingles are in the index, the evaluation texts they came from)."""
        hs = np.array(shingles(text), dtype=np.int64)
        if len(hs) == 0 or len(self.keys) == 0:
            return 0, set()
        left = np.searchsorted(self.keys, hs, side="left")
        right = np.searchsorted(self.keys, hs, side="right")
        hit = right > left
        owners: set[int] = set()
        for lo, hi in zip(left[hit], right[hit], strict=True):
            owners.update(self.owners[lo:hi].tolist())
        return int(hit.sum()), owners
