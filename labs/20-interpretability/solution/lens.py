"""TransformerLens hooks: a logit lens, activation patching and induction scores.

All three read or change a model's internal activations through hook points, using
TransformerLens's `HookedTransformer`. The functions take the model, so the tests can
run them on a tiny random model with no download.
"""

from __future__ import annotations

import random

import torch
from transformer_lens import HookedTransformer


def logit_lens(model: HookedTransformer, cache, position: int = -1) -> torch.Tensor:
    """Decode every layer's residual stream as if it were the last one.

    Returns logits of shape (n_layers + 1, batch, d_vocab). Row 0 is the embeddings
    (the input to layer 0); row l + 1 is the residual stream after layer l. Each row
    goes through the model's final layer norm and its unembedding, exactly as the last
    layer's output does, so the last row equals the model's own logits at `position`.
    """
    # BEGIN SOLUTION
    rows = [cache["resid_pre", 0][:, position]]
    rows += [cache["resid_post", layer][:, position] for layer in range(model.cfg.n_layers)]
    stream = torch.stack(rows)  # (n_layers + 1, batch, d_model)
    return model.unembed(model.ln_final(stream))
    # END SOLUTION


def logit_diff(logits: torch.Tensor, right: torch.Tensor, wrong: torch.Tensor) -> torch.Tensor:
    """At the last position, the logit of the right token minus the wrong one, per prompt."""
    batch = torch.arange(logits.shape[0])
    return logits[batch, -1, right] - logits[batch, -1, wrong]


def restored(patched: torch.Tensor, clean: torch.Tensor, corrupted: torch.Tensor) -> torch.Tensor:
    """How much of the clean run's behaviour a patch brought back.

    0 means the patched run behaves like the corrupted run, 1 like the clean run.
    All three are logit differences, averaged over prompts.
    """
    # BEGIN SOLUTION
    return (patched - corrupted) / (clean - corrupted)
    # END SOLUTION


@torch.no_grad()
def patch_residual(
    model: HookedTransformer,
    clean_cache,
    corrupted_tokens: torch.Tensor,
    right: torch.Tensor,
    wrong: torch.Tensor,
) -> torch.Tensor:
    """Denoising patch of the residual stream, one (layer, position) at a time.

    Run the corrupted prompts, but at one layer and one position replace the residual
    stream going into that layer with the clean run's. Returns the mean logit
    difference of each patched run, shape (n_layers, n_positions).
    """
    # BEGIN SOLUTION
    n_layers, n_pos = model.cfg.n_layers, corrupted_tokens.shape[1]
    out = torch.zeros(n_layers, n_pos)
    for layer in range(n_layers):
        name = f"blocks.{layer}.hook_resid_pre"
        for pos in range(n_pos):

            def hook(act, hook, pos=pos, name=name):
                act[:, pos] = clean_cache[name][:, pos]
                return act

            logits = model.run_with_hooks(corrupted_tokens, fwd_hooks=[(name, hook)])
            out[layer, pos] = logit_diff(logits, right, wrong).mean()
    return out
    # END SOLUTION


@torch.no_grad()
def patch_heads(
    model: HookedTransformer,
    clean_cache,
    corrupted_tokens: torch.Tensor,
    right: torch.Tensor,
    wrong: torch.Tensor,
) -> torch.Tensor:
    """Denoising patch of one attention head's output at the last position.

    Run the corrupted prompts, but replace the output of one head (before it is mixed
    by the output matrix) at the last position with the clean run's. Returns the mean
    logit difference of each patched run, shape (n_layers, n_heads).
    """
    # BEGIN SOLUTION
    out = torch.zeros(model.cfg.n_layers, model.cfg.n_heads)
    for layer in range(model.cfg.n_layers):
        name = f"blocks.{layer}.attn.hook_z"
        for head in range(model.cfg.n_heads):

            def hook(act, hook, head=head, name=name):
                act[:, -1, head] = clean_cache[name][:, -1, head]
                return act

            logits = model.run_with_hooks(corrupted_tokens, fwd_hooks=[(name, hook)])
            out[layer, head] = logit_diff(logits, right, wrong).mean()
    return out
    # END SOLUTION


def induction_score(pattern: torch.Tensor, seq_len: int) -> torch.Tensor:
    """How much each head attends to "the token after the earlier occurrence".

    `pattern` is attention of shape (batch, n_heads, query, key) on a prompt made of a
    start token and then the same `seq_len` tokens twice. A query in the second copy,
    at position q, holds a token whose earlier occurrence is at q - seq_len, so an
    induction head attends to the key at q - seq_len + 1. Returns, per head, the mean
    attention on that key over every query in the second copy. Shape (n_heads,).
    """
    # BEGIN SOLUTION
    queries = torch.arange(seq_len + 1, 2 * seq_len + 1)
    keys = queries - seq_len + 1
    return pattern[:, :, queries, keys].mean(dim=(0, 2))
    # END SOLUTION


@torch.no_grad()
def induction_scores(
    model: HookedTransformer, seq_len: int = 50, batch: int = 16, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score every head on a repeated random sequence.

    Each prompt is the start token, then `seq_len` random tokens, then the same
    tokens again. Returns the scores, shape (n_layers, n_heads), and the tokens.
    """
    gen = torch.Generator().manual_seed(seed)
    random_tokens = torch.randint(1000, model.cfg.d_vocab - 1000, (batch, seq_len), generator=gen)
    bos = torch.full((batch, 1), model.tokenizer.bos_token_id)
    tokens = torch.cat([bos, random_tokens, random_tokens], dim=1)
    _, cache = model.run_with_cache(tokens, names_filter=lambda n: n.endswith("hook_pattern"))
    scores = torch.stack(
        [induction_score(cache["pattern", layer], seq_len) for layer in range(model.cfg.n_layers)]
    )
    return scores, tokens


@torch.no_grad()
def repeat_loss(
    model: HookedTransformer, tokens: torch.Tensor, ablate: list[tuple[int, int]] = ()
) -> tuple[float, float]:
    """Mean loss on the first and the second copy of a repeated sequence.

    The prompts are the start token and then two copies of a sequence, as in
    `induction_scores`. `ablate` lists (layer, head) pairs whose output is set to zero.
    """
    seq_len = (tokens.shape[1] - 1) // 2
    hooks = []
    for layer, head in ablate:

        def hook(act, hook, head=head):
            act[:, :, head] = 0.0
            return act

        hooks.append((f"blocks.{layer}.attn.hook_z", hook))
    logits = model.run_with_hooks(tokens, fwd_hooks=hooks)
    loss = -logits.log_softmax(-1)[:, :-1].gather(-1, tokens[:, 1:, None])[..., 0]
    return float(loss[:, :seq_len].mean()), float(loss[:, seq_len:].mean())


NAMES = [" John", " Mary", " Tom", " James", " Sarah", " Alice", " Bob", " Carol", " David"]
NAMES += [" Emma", " Mark", " Anna", " Paul", " Laura", " Peter", " Susan", " Henry", " Kate"]
PLACES = [" store", " park", " school", " office", " garden", " market", " library", " beach"]
OBJECTS = [" drink", " book", " letter", " ring", " gift", " note", " key", " bag"]


def ioi_prompts(model: HookedTransformer, n: int, seed: int = 0) -> dict:
    """Indirect-object prompts and their corrupted twins.

    Clean:     "When A and B went to the P, B gave a O to"  (the next word should be A)
    Corrupted: "When A and B went to the P, C gave a O to"  (C is a third name)

    Every name, place and object is one token, so a clean prompt and its twin have the
    same length and the same positions line up. Returns tokens and the token ids of
    the right answer (A) and the wrong one (B).
    """
    rng = random.Random(seed)

    def one_token(words):
        return [w for w in words if len(model.to_tokens(w, prepend_bos=False)[0]) == 1]

    names, places, objects = one_token(NAMES), one_token(PLACES), one_token(OBJECTS)
    clean, corrupted, right, wrong = [], [], [], []
    for _ in range(n):
        a, b, c = rng.sample(names, 3)
        place, thing = rng.choice(places), rng.choice(objects)
        stem = f"When{a} and{b} went to the{place},"
        clean.append(f"{stem}{b} gave a{thing} to")
        corrupted.append(f"{stem}{c} gave a{thing} to")
        right.append(model.to_single_token(a))
        wrong.append(model.to_single_token(b))
    return {
        "clean": model.to_tokens(clean),
        "corrupted": model.to_tokens(corrupted),
        "right": torch.tensor(right),
        "wrong": torch.tensor(wrong),
        "clean_text": clean,
    }
