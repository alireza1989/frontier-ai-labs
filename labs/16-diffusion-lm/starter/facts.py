# Same as solution/facts.py: nothing to write in this file.
"""Step 4's synthetic facts: 100 pairs "A is B's mentor", with made-up names that each take one
reserved token id (ids 8192 and up, which the twins never saw in training).

Training only ever writes a fact with the mentor first: "A is B's mentor.", "A mentors B." or
"A is the mentor of B.". The tests ask the other way round. A test names one person and
asks the model to supply the other, and the candidates are the 100 names that can be the
answer, so guessing gets 1%.
"""

from __future__ import annotations

import random

import torch

from . import data

N_PAIRS = 100
FIRST_NAME_ID = data.BPE_VOCAB
SYLLABLES = [
    "ba",
    "ko",
    "ri",
    "zu",
    "me",
    "tal",
    "vo",
    "shi",
    "dun",
    "fel",
    "gra",
    "nox",
    "pi",
    "yan",
    "lu",
    "qua",
    "wen",
    "jor",
    "hex",
    "sa",
]


def name_strings() -> list[str]:
    """200 distinct made-up names, the i-th for id FIRST_NAME_ID + i, from a fixed seed."""
    rng = random.Random(7)
    names: list[str] = []
    while len(names) < 2 * N_PAIRS:
        n = "".join(rng.choice(SYLLABLES) for _ in range(rng.choice((2, 3)))).capitalize()
        if n not in names:
            names.append(n)
    return names


def pairs(seed: int = 0) -> list[tuple[int, int]]:
    """(mentor id, mentee id) for 100 pairs. Every name is in exactly one pair."""
    ids = list(range(FIRST_NAME_ID, FIRST_NAME_ID + 2 * N_PAIRS))
    random.Random(seed).shuffle(ids)
    return list(zip(ids[:N_PAIRS], ids[N_PAIRS:], strict=True))


class Words:
    """The word pieces of the templates, tokenised once."""

    def __init__(self, tokenizer):
        enc = lambda s: tokenizer.encode(s).ids  # noqa: E731
        self.is_, self.s_mentor, self.s_mentor_is = (
            enc(" is"),
            enc("'s mentor"),
            enc("'s mentor is"),
        )
        self.s_mentor_dot, self.mentors, self.dot = enc("'s mentor."), enc(" mentors"), enc(".")
        self.is_the_mentor_of = enc(" is the mentor of")
        self.the_mentor_of = enc("The mentor of")


def fact(w: Words, a: int, b: int, template: int) -> list[int]:
    """One training fact, BOS first, with the mentor `a` before the mentee `b`."""
    if template == 0:
        return [data.BOS, a, *w.is_, b, *w.s_mentor_dot]
    if template == 1:
        return [data.BOS, a, *w.mentors, b, *w.dot]
    return [data.BOS, a, *w.is_the_mentor_of, b, *w.dot]


def fact_windows(w: Words, facts: list[tuple[int, int]], n: int, seed: int) -> torch.Tensor:
    """`n` windows of 128 tokens, each a run of facts (random pair, random template) with the
    last one cut off at the end of the window."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        row: list[int] = []
        while len(row) < data.BLOCK:
            a, b = rng.choice(facts)
            row += fact(w, a, b, rng.randrange(3))
        rows.append(row[: data.BLOCK])
    return torch.tensor(rows, dtype=torch.long)


def queries(w: Words, a: int, b: int) -> dict[str, tuple[list[int], int]]:
    """The tests for one pair, keyed by name. Each is (tokens, answer): the tokens hold MASK
    where the answer goes, and the answer is `b` for "forward" and `a` for the others. The AR
    twin is given the tokens before the MASK; the diffusion twin gets all of them."""
    m = data.MASK
    return {
        # seen order: the mentor is named, the model supplies the mentee
        "forward": ([data.BOS, a, *w.is_, m, *w.s_mentor_dot], b),
        # the other way round, in word orders that training never used
        "reverse_1": ([data.BOS, b, *w.s_mentor_is, m, *w.dot], a),
        "reverse_2": ([data.BOS, *w.the_mentor_of, b, *w.is_, m, *w.dot], a),
        # training's own wording with the mentor hidden: only the diffusion twin can answer
        # it, because the AR twin would have to name the mentor before reading the mentee
        "masked_mentor": ([data.BOS, m, *w.is_, b, *w.s_mentor_dot], a),
    }
