"""Activation steering: a direction from the difference of two means, added while generating.

The direction is found from examples. Run the model on answers of two kinds (verbose,
terse) and average its residual stream over the answer tokens. The difference of the
two averages points from "terse" toward "verbose". Adding a multiple of it to the
residual stream at one layer, at every position, while the model generates, pushes
the answers along that direction; a negative multiple pushes the other way.
"""

from __future__ import annotations

import re
from contextlib import contextmanager

import torch


@torch.no_grad()
def answer_activations(
    tok, model, prompts: list[str], answers: list[str], layer: int
) -> torch.Tensor:
    """Each answer's mean residual stream at `layer`, over the answer's tokens only.

    `prompts` end where the assistant's answer begins. The model reads prompt + answer,
    and the average is taken over the answer's positions. `layer` counts like
    hidden-state indices: 0 is the embeddings, l is the output of block l. Returns a
    float32 tensor of shape (n, d_model).
    """
    # BEGIN SOLUTION
    rows = []
    for prompt, answer in zip(prompts, answers, strict=True):
        n_prompt = len(tok(prompt).input_ids)
        ids = tok(prompt + answer, return_tensors="pt").to(model.device)
        states = model(**ids, output_hidden_states=True, use_cache=False).hidden_states[layer]
        rows.append(states[0, n_prompt:].float().mean(0).cpu())
    return torch.stack(rows)
    # END SOLUTION


def steering_vector(verbose: torch.Tensor, terse: torch.Tensor) -> torch.Tensor:
    """The mean of the verbose activations minus the mean of the terse ones."""
    # BEGIN SOLUTION
    return verbose.mean(0) - terse.mean(0)
    # END SOLUTION


@contextmanager
def steered(model, layer: int, vector: torch.Tensor, alpha: float):
    """While active, add alpha * vector to the output of block `layer` at every position.

    `layer` is a hidden-state index (1 to n_layers), so the hook sits on block layer - 1.
    The model's weights are untouched; leaving the block removes the hook.
    """
    # BEGIN SOLUTION
    shift = (alpha * vector).to(model.device)

    def hook(module, args, output):
        if isinstance(output, tuple):
            return (output[0] + shift.to(output[0].dtype), *output[1:])
        return output + shift.to(output.dtype)

    handle = model.model.layers[layer - 1].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
    # END SOLUTION


@torch.no_grad()
def generate(tok, model, prompts: list[str], max_new_tokens: int, batch_size: int = 20):
    """Greedy answers for each prompt. Returns (texts, number of new tokens, hit the cap)."""
    texts, lengths, capped = [], [], []
    for i in range(0, len(prompts), batch_size):
        batch = tok(prompts[i : i + batch_size], return_tensors="pt", padding=True).to(model.device)
        out = model.generate(
            **batch,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id,
        )[:, batch["input_ids"].shape[1] :]
        for row in out:
            ids = row.tolist()
            ended = tok.eos_token_id in ids or tok.convert_tokens_to_ids("<|im_end|>") in ids
            stop = min(
                (
                    ids.index(t)
                    for t in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"))
                    if t in ids
                ),
                default=len(ids),
            )
            texts.append(tok.decode(ids[:stop], skip_special_tokens=True))
            lengths.append(stop)
            capped.append(not ended)
    return texts, lengths, capped


def contains_answer(text: str, gold: str) -> bool:
    """True if any of the alternatives in `gold` (separated by |) appears as a whole word."""
    text = text.lower()
    return any(
        re.search(rf"(?<![\w.]){re.escape(g)}(?![\w])", text) for g in gold.lower().split("|")
    )


@torch.no_grad()
def mean_nll(tok, model, prompts: list[str], answers: list[str]) -> float:
    """Mean negative log-likelihood per answer token under `model`, given each prompt.

    Run it with no steering active: it scores how natural the steered text looks to the
    ordinary model. Higher means stranger text.
    """
    total, count = 0.0, 0
    for prompt, answer in zip(prompts, answers, strict=True):
        if not answer.strip():
            continue
        n_prompt = len(tok(prompt).input_ids)
        ids = tok(prompt + answer, return_tensors="pt").to(model.device)
        logits = model(**ids, use_cache=False).logits[0, n_prompt - 1 : -1].float()
        target = ids["input_ids"][0, n_prompt:]
        total += float(torch.nn.functional.cross_entropy(logits, target, reduction="sum"))
        count += len(target)
    return total / max(count, 1)


def repeated_share(text: str, n: int = 4) -> float:
    """The share of the text's word n-grams that are repeats of an earlier one."""
    words = text.split()
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0
