"""Tier 2's evaluations, all on models that were only pretrained (nothing is fine-tuned):

- Loss by position: cross-entropy at each position of long held-out documents, up to four times
  the training length, to see where each model stops using (or starts being confused by) the
  text further back.
- Multi-query associative recall (MQAR, from Zoology, https://arxiv.org/abs/2312.04927): a list
  of key-value pairs of random words, then every key again in a random order, each followed by
  its value. The score is how often the model's most likely next token after a repeated key is
  that key's value. Nothing tells the model the rule; it has to pick it up from the sequence,
  which a pretrained model does by copying (what "induction heads" do).
- Needle (pass key) retrieval: a five-digit pass key hidden at some depth in repeated filler
  text, the prompt of Mohtashami and Jaggi (https://arxiv.org/abs/2305.16300), at lengths from
  half to eight times the training length. The score is exact: every token of the pass key must
  be the model's most likely next token, which is the same as greedy decoding writing it.

Scoring reads the logits only at the positions it needs, so a 16k-token prompt costs one
forward pass and a few rows of logits.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .tier2 import EOS
from .train import autocast

TASK = (
    "There is an important info hidden inside a lot of irrelevant text. Find it and memorize "
    "them. I will quiz you about the important information there."
)
FILLER = (
    " The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
)
QUESTION = " What is the pass key? The pass key is"


def word_pool(decode: Callable[[int], str], vocab: int) -> np.ndarray:
    """Token ids that decode to one lowercase English-looking word with a leading space and at
    least three letters (" house", " river"), the words MQAR draws its keys and values from."""
    return np.array([i for i in range(vocab) if re.fullmatch(r" [a-z]{3,}", decode(i))])


def split_pool(pool: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Disjoint key and value words: a seeded shuffle of the pool, cut in half."""
    shuffled = np.random.default_rng(seed).permutation(pool)
    half = len(shuffled) // 2
    return np.sort(shuffled[:half]), np.sort(shuffled[half:])


def mqar_example(
    rng: np.random.Generator, n_pairs: int, keys: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One MQAR sequence. Returns (ids, positions, targets).

    Draw n_pairs distinct keys and n_pairs distinct values (rng.choice without replacement).
    The sequence is <|endoftext|>, then k1 v1 k2 v2 ... (the pairs), then the same pairs again
    with the keys in a random order (rng.permutation), each key followed by its value. So its
    length is 1 + 4 * n_pairs. `positions` are the indices of the repeated keys (where the
    model's next-token prediction should be the value) and `targets` the values expected there.
    """
    # BEGIN SOLUTION
    k = rng.choice(keys, n_pairs, replace=False)
    v = rng.choice(values, n_pairs, replace=False)
    first = np.stack([k, v], axis=1).reshape(-1)
    q = rng.permutation(n_pairs)
    second = np.stack([k[q], v[q]], axis=1).reshape(-1)
    ids = np.concatenate([[EOS], first, second]).astype(np.int64)
    positions = 1 + 2 * n_pairs + 2 * np.arange(n_pairs)
    return ids, positions, v[q].astype(np.int64)
    # END SOLUTION


def passkey_prompt(
    encode: Callable[[str], list[int]], length: int, depth: float, key: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A pass-key prompt of at most `length` tokens, with the answer at the end. Returns
    (ids, positions, targets): the answer's tokens and the positions that predict them.

    The text is <|endoftext|>, TASK, n1 copies of FILLER, the needle
    " The pass key is {key}. Remember it. {key} is the pass key.", n2 copies of FILLER,
    QUESTION and the answer " {key}". n1 + n2 is as many copies as fit in `length`, and
    n1 = round(depth * (n1 + n2)), so depth 0 puts the needle first and depth 1 last.
    Build it from token lists (encode each piece once), not by encoding the whole text.
    """
    # BEGIN SOLUTION
    head = [EOS, *encode(TASK)]
    filler = encode(FILLER)
    needle = encode(f" The pass key is {key}. Remember it. {key} is the pass key.")
    tail = encode(QUESTION)
    answer = encode(f" {key}")
    fixed = len(head) + len(needle) + len(tail) + len(answer)
    copies = max(0, (length - fixed) // len(filler))
    n1 = round(depth * copies)
    ids = head + filler * n1 + needle + filler * (copies - n1) + tail + answer
    start = len(ids) - len(answer)
    positions = np.arange(start - 1, len(ids) - 1)
    return np.array(ids, dtype=np.int64), positions, np.array(answer, dtype=np.int64)
    # END SOLUTION


@torch.no_grad()
def predictions(model, ids: torch.Tensor, positions: torch.Tensor, device: str) -> torch.Tensor:
    """The most likely next token at each of `positions` (batch, n) for inputs ids (batch, T)."""
    with autocast(device):
        h = model.hidden(ids.to(device))
        rows = torch.gather(h, 1, positions.to(device)[..., None].expand(-1, -1, h.shape[-1]))
        return model.logits(rows).argmax(-1).cpu()


def mqar(model, device: str, keys, values, pairs: Sequence[int], examples: int, seed: int = 0):
    """MQAR accuracy for each number of pairs, over `examples` sequences each."""
    rows = []
    for n in pairs:
        rng = np.random.default_rng([seed, n])
        batch = max(1, 16384 // (1 + 4 * n))
        correct = total = 0
        first_half = second_half = 0
        for start in range(0, examples, batch):
            exs = [mqar_example(rng, n, keys, values) for _ in range(min(batch, examples - start))]
            ids = torch.from_numpy(np.stack([e[0] for e in exs]))
            pos = torch.from_numpy(np.stack([e[1] for e in exs]))
            tgt = torch.from_numpy(np.stack([e[2] for e in exs]))
            hit = predictions(model, ids, pos, device) == tgt
            correct += int(hit.sum())
            total += hit.numel()
            first_half += int(hit[:, : n // 2].sum())
            second_half += int(hit[:, n // 2 :].sum())
        rows.append(
            {
                "pairs": n,
                "sequence_tokens": 1 + 4 * n,
                "examples": examples,
                "queries": total,
                "accuracy": correct / total,
                # the first and second half of the queries: later ones have more examples before
                "accuracy_first_half_of_queries": first_half / (examples * (n // 2))
                if n > 1
                else None,
                "accuracy_second_half_of_queries": second_half / (examples * (n - n // 2)),
            }
        )
        print(f"    MQAR {n:5d} pairs ({1 + 4 * n:,} tokens): {correct / total:.3f}", flush=True)
    return rows


def needle(
    model,
    device: str,
    encode,
    lengths: Sequence[int],
    depths: Sequence[float],
    keys_per_cell: int,
    seed: int = 0,
):
    """Exact-match pass-key accuracy for each (length, depth)."""
    rows = []
    for L in lengths:
        for depth in depths:
            rng = np.random.default_rng([seed, L, int(depth * 1000)])
            keys = rng.integers(10_000, 100_000, size=keys_per_cell)
            prompts = [passkey_prompt(encode, L, depth, int(k)) for k in keys]
            hits = []
            batch = max(1, 32768 // L)
            for start in range(0, len(prompts), batch):
                group = prompts[start : start + batch]
                # Prompts of one length differ by a token or two (the key's tokens); pad on the
                # right, which doesn't change any earlier position under a causal mask.
                width = max(len(p[0]) for p in group)
                ids = torch.full((len(group), width), EOS, dtype=torch.long)
                for i, p in enumerate(group):
                    ids[i, : len(p[0])] = torch.from_numpy(p[0])
                n_ans = max(len(p[2]) for p in group)
                pos = torch.zeros(len(group), n_ans, dtype=torch.long)
                tgt = torch.full((len(group), n_ans), -1, dtype=torch.long)
                for i, p in enumerate(group):
                    pos[i, : len(p[1])] = torch.from_numpy(p[1])
                    pos[i, len(p[1]) :] = int(p[1][-1])
                    tgt[i, : len(p[2])] = torch.from_numpy(p[2])
                pred = predictions(model, ids, pos, device)
                ok = (pred == tgt) | (tgt == -1)
                hits.extend(bool(x) for x in ok.all(-1))
            rows.append(
                {
                    "length": L,
                    "prompt_tokens_max": max(len(p[0]) for p in prompts),
                    "depth": depth,
                    "keys": len(keys),
                    "accuracy": sum(hits) / len(hits),
                }
            )
        acc = np.mean([r["accuracy"] for r in rows if r["length"] == L])
        print(f"    needle {L:6,} tokens: {acc:.3f}", flush=True)
    return rows


@torch.no_grad()
def loss_by_position(model, docs: np.ndarray, device: str, bin_size: int, batch: int = 2):
    """Mean cross-entropy at each position of documents (n, T), averaged in bins of `bin_size`
    positions. Returns one value per bin."""
    n, T = docs.shape
    total = torch.zeros(T - 1, dtype=torch.float64)
    for start in range(0, n, batch):
        w = torch.from_numpy(docs[start : start + batch].astype(np.int64))
        x, y = w[:, :-1].to(device), w[:, 1:].to(device)
        with autocast(device):
            h = model.hidden(x)
            for i in range(len(w)):  # one document's logits at a time, to keep memory small
                logits = model.logits(h[i]).float()
                total += F.cross_entropy(logits, y[i], reduction="none").cpu().double()
    mean = total / n
    return [float(mean[i : i + bin_size].mean()) for i in range(0, T - 1, bin_size)]
