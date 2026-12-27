"""The quality classifier: a fastText model that says whether a page is educational.

fastText (https://fasttext.cc/) learns a bag of words and word pairs and a linear layer on
top of it. It is small and fast, which matters because step 3 scores every document that
survives the pipeline. Labels are "educational or not" (an educational score of 3 or more on
a 0 to 5 scale, the cut FineWeb-Edu uses).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from pathlib import Path

LABEL = "__label__edu"
OTHER = "__label__other"
EDU_THRESHOLD = 3
MAX_WORDS = (
    400  # only the start of a page goes to the classifier; it is enough to tell and it is fast
)


def words(text: str, limit: int = MAX_WORDS) -> str:
    """The first `limit` words of a page, lower-cased, on one line (fastText reads lines)."""
    return " ".join(re.findall(r"\S+", text.lower())[:limit])


def to_label(score: float) -> int:
    """1 if the educational score is at least EDU_THRESHOLD, else 0."""
    return int(score >= EDU_THRESHOLD)


def write_training_file(path: Path, texts: Iterable[str], labels: Iterable[int]) -> None:
    with path.open("w") as f:
        for text, y in zip(texts, labels, strict=True):
            f.write(f"{LABEL if y else OTHER} {words(text)}\n")


def train(path: Path, threads: int = 2):
    import fasttext

    return fasttext.train_supervised(
        input=str(path),
        dim=50,
        lr=0.2,
        epoch=8,
        wordNgrams=2,
        minCount=3,
        bucket=500_000,
        thread=threads,
        verbose=0,
        seed=0,
    )


def edu_probability(model, text: str) -> float:
    """The model's probability that the page is educational."""
    labels, probs = model.predict(words(text), k=2)
    return float(dict(zip(labels, probs, strict=True)).get(LABEL, 0.0))


def select_top(scores: Sequence[float], share: float) -> list[int]:
    """Indices of the documents with the highest scores: the top `share` of them (0.2 keeps one
    in five), in their original order. Ties at the cut are broken by position."""
    # BEGIN SOLUTION
    n_keep = int(len(scores) * share + 1e-9)  # 1e-9: 100 * 0.29 is 28.999...
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return sorted(order[:n_keep])
    # END SOLUTION


def precision_at_share(scores: Sequence[float], labels: Sequence[int], share: float) -> float:
    """Of the top `share` of documents by score, the fraction whose label is educational."""
    top = select_top(scores, share)
    return sum(labels[i] for i in top) / max(len(top), 1)
