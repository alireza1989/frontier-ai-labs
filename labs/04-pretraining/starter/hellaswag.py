# Starter version of solution/hellaswag.py: write the parts marked TODO.
# (Made from the solution by scripts/make_starter.py.)
"""HellaSwag: pick the most likely ending of a short story, scored by the model's own probabilities.

Each example has a context and four endings. The model reads context + ending and we add up
the log-probability of the ending's tokens. The ending with the highest total ("acc") or the
highest average per token ("acc_norm", which is what the HellaSwag paper and nanoGPT report)
is the model's pick. Chance is 25%. https://github.com/rowanz/hellaswag
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def preprocess(text: str) -> str:
    """HellaSwag's own cleanup: the dataset keeps WikiHow markup such as "[header]"."""
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def load(path: Path, limit: int | None = None) -> list[dict]:
    table = pq.read_table(path).to_pylist()
    out = []
    for r in table[:limit]:
        ctx = r["activity_label"] + ": " + r["ctx_a"] + " " + r["ctx_b"].capitalize()
        out.append(
            {
                "ctx": preprocess(ctx),
                "endings": [preprocess(e) for e in r["endings"]],
                "label": int(r["label"]),
            }
        )
    return out


def pick(logprob_sums: list[float], n_tokens: list[int], normalise: bool = True) -> int:
    """Index of the chosen ending: the highest summed log-probability, or with `normalise`
    the highest log-probability per token (so a long ending is not punished for its length)."""
    raise NotImplementedError("TODO: write pick, see its docstring")


def ending_logprobs(model, sequences: list[list[int]], n_ending: list[int]) -> list[float]:
    """Summed log-probability of the last n_ending[i] tokens of each sequence."""
    import mlx.core as mx

    longest = max(len(s) for s in sequences)
    ids = np.zeros((len(sequences), longest), dtype=np.int32)
    for i, s in enumerate(sequences):
        ids[i, : len(s)] = s
    logits = model(mx.array(ids[:, :-1])).astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    picked = mx.take_along_axis(logp, mx.array(ids[:, 1:])[..., None], axis=-1)[..., 0]
    picked = np.array(picked)
    return [
        float(picked[i, len(s) - 1 - n : len(s) - 1].sum())
        for i, (s, n) in enumerate(zip(sequences, n_ending, strict=True))
    ]


def evaluate(model, tokenizer, examples: list[dict], batch_examples: int = 8) -> dict:
    right = right_norm = 0
    for start in range(0, len(examples), batch_examples):
        chunk = examples[start : start + batch_examples]
        seqs, n_end = [], []
        for ex in chunk:
            ctx = tokenizer.encode(ex["ctx"]).ids
            for e in ex["endings"]:
                end = tokenizer.encode(" " + e).ids
                seqs.append(ctx + end)
                n_end.append(len(end))
        sums = ending_logprobs(model, seqs, n_end)
        for k, ex in enumerate(chunk):
            s, n = sums[4 * k : 4 * k + 4], n_end[4 * k : 4 * k + 4]
            right += pick(s, n, normalise=False) == ex["label"]
            right_norm += pick(s, n, normalise=True) == ex["label"]
    n = len(examples)
    return {"examples": n, "acc": round(right / n, 4), "acc_norm": round(right_norm / n, 4)}
