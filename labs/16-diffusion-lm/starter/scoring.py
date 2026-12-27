# Same as solution/scoring.py: nothing to write in this file.
"""Scoring generated text with a model that is not one of the twins: GPT-2 small. Perplexity
under GPT-2 says how fluent text is, but a model that repeats itself scores well, so
every perplexity is reported next to the text's diversity, and next to the same numbers
for real held-out text."""

from __future__ import annotations

import math
from collections import Counter

import torch

GPT2 = ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e")


class Scorer:
    """GPT-2 small. `nll` gives the negative log-likelihood of every token of a text."""

    def __init__(self, device: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        name, rev = GPT2
        self.tok = AutoTokenizer.from_pretrained(name, revision=rev)
        self.model = AutoModelForCausalLM.from_pretrained(name, revision=rev).to(device).eval()
        self.device = device

    @torch.no_grad()
    def token_nll(self, text: str) -> tuple[list[float], list[tuple[int, int]]]:
        """GPT-2's negative log-likelihood (nats) of each token of `text` after the first,
        and each of those tokens' (start, end) character offsets. The first token is
        conditioned on <|endoftext|>."""
        enc = self.tok(text, return_offsets_mapping=True, return_tensors="pt")
        ids = enc["input_ids"].to(self.device)
        eot = torch.tensor([[self.tok.eos_token_id]], device=self.device)
        inp = torch.cat([eot, ids], dim=1)
        logits = self.model(inp).logits[0, :-1].float()
        nll = torch.nn.functional.cross_entropy(logits, ids[0], reduction="none")
        offsets = [tuple(o) for o in enc["offset_mapping"][0].tolist()]
        return nll.cpu().tolist(), offsets

    def perplexity(self, texts: list[str]) -> float:
        """exp of the mean nll per token over all the texts' tokens."""
        total, n = 0.0, 0
        for text in texts:
            nll, _ = self.token_nll(text)
            total += sum(nll)
            n += len(nll)
        return math.exp(total / max(1, n))


def mean_token_entropy(token_ids: list[int]) -> float:
    """Entropy (nats) of the distribution of tokens within one sequence. Repetitive text has a
    low value; for 127 tokens of ordinary English it is around 4.2."""
    counts = Counter(token_ids)
    n = len(token_ids)
    return -sum(c / n * math.log(c / n) for c in counts.values())


def distinct_ngrams(token_ids: list[int], n: int = 3) -> float:
    """The share of n-grams in a sequence that are different from each other (1.0 means no
    n-gram appears twice)."""
    grams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    return len(set(grams)) / max(1, len(grams))
