"""BM25 over the handbook: the memory baseline that every weight update has to beat.

One document per fact: its four statements, the same text that fine-tuning trains on.
With only the first wording, rank 1 was right for fewer held-out questions (73% when I
tried it), because the
question often asks "who is the manager of X" about a sentence that says "X reports to Y".
A question is matched to
documents by words, which works here because a question names the subject ("the desk
number of Leabrum Pealberg") and the invented names are rare words that BM25 weights highly.
"""

from __future__ import annotations

import math
import re
from collections import Counter

STOP = set("the a an of is are to in on for what which who how does do by at and or its as".split())


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.tf = [Counter(tokens(d)) for d in docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / len(docs)
        df = Counter(w for c in self.tf for w in c)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def score(self, query: str, i: int) -> float:
        # BEGIN SOLUTION
        tf, norm = self.tf[i], 1 - self.b + self.b * self.len[i] / self.avg
        return sum(
            self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + self.k1 * norm)
            for w in set(tokens(query))
            if w in tf
        )
        # END SOLUTION

    def top(self, query: str, k: int = 3) -> list[int]:
        """Indexes of the `k` best documents for `query`, best first."""
        scores = [(self.score(query, i), -i) for i in range(len(self.docs))]
        return [-j for _, j in sorted(scores, reverse=True)[:k]]
