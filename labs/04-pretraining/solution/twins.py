"""Everything step 4 needs besides the model: the tokenizer, the token files, a batch sampler,
the learning-rate schedule, evaluation, checkpoints, and the "worth in tokens" arithmetic."""

from __future__ import annotations

import math
import random
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import orjson

EOT = "<|endoftext|>"
VOCAB = 16384


def lr_at(step: int, total: int, peak: float, warmup: int, floor_share: float = 0.1) -> float:
    """Learning rate at `step`: a linear rise over `warmup` steps (step 0 already gets
    peak / warmup), then a cosine fall from `peak` to `floor_share * peak` at step `total`."""
    # BEGIN SOLUTION
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    floor = peak * floor_share
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * progress))
    # END SOLUTION


def tokens_to_reach(tokens: list[int], losses: list[float], target: float) -> float | None:
    """The first number of training tokens at which a loss curve is at or below `target`,
    interpolating in between the two evaluations that straddle it. None if it never gets there."""
    # BEGIN SOLUTION
    for i, loss in enumerate(losses):
        if loss <= target:
            if i == 0:
                return float(tokens[0])
            t0, t1, l0, l1 = tokens[i - 1], tokens[i], losses[i - 1], loss
            return t0 + (t1 - t0) * (l0 - target) / (l0 - l1)
    return None
    # END SOLUTION


def block_order(n_tokens: int, block: int, seed: int) -> np.ndarray:
    """A seeded shuffle of the non-overlapping blocks of `block` tokens in a token file. One pass
    through it shows the model every token once, in a random order, the same order for any run
    with the same seed and size. (The last block is dropped: a target needs one more token.)"""
    return np.random.default_rng(seed).permutation((n_tokens - 1) // block)


def batch_at(tokens: np.ndarray, order: np.ndarray, step: int, batch: int, block: int):
    """The batch for training step `step`, as MLX arrays (inputs, targets): the targets are the
    inputs shifted by one token. Steps never share a block, and the batch depends only on the
    step, so a run that stops and resumes sees the same data as one that does not."""
    import mlx.core as mx

    ids = order[step * batch : (step + 1) * batch]
    window = np.stack([tokens[i * block : i * block + block + 1] for i in ids]).astype(np.int32)
    return mx.array(window[:, :-1]), mx.array(window[:, 1:])


def eval_loss(model, tokens: np.ndarray, block: int, max_tokens: int, batch: int = 8) -> float:
    """Mean cross-entropy (nats per token) on the first `max_tokens` tokens, in blocks."""
    import mlx.core as mx
    import mlx.nn as nn

    n_blocks = min(len(tokens) - 1, max_tokens) // block
    total = 0.0
    for start in range(0, n_blocks, batch):
        idx = range(start, min(start + batch, n_blocks))
        x = mx.array(
            np.stack([tokens[i * block : i * block + block] for i in idx]).astype(np.int32)
        )
        y = mx.array(
            np.stack([tokens[i * block + 1 : i * block + block + 1] for i in idx]).astype(np.int32)
        )
        logits = model(x).astype(mx.float32)
        total += float(nn.losses.cross_entropy(logits, y, reduction="sum").item())
    mx.clear_cache()
    return total / (n_blocks * block)


# ---- tokenizer and token files -------------------------------------------------------------


def train_tokenizer(texts: Iterator[str], path: Path, vocab: int = VOCAB) -> None:
    """A byte-level BPE (the GPT-2 kind) with `vocab` tokens, trained on `texts`."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab,
        special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer)
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(path))


def encode_docs(tokenizer, texts: list[str]) -> list[np.ndarray]:
    eot = tokenizer.token_to_id(EOT)
    return [np.array(e.ids + [eot], dtype=np.uint16) for e in tokenizer.encode_batch(texts)]


def build_token_file(
    tokenizer, docs: Iterator[dict], keep: float, n_tokens: int, n_held: int, seed: int, out: Path
) -> dict:
    """Tokenize a random share `keep` of the documents, shuffle them, hold out the last `n_held`
    documents for evaluation, and write the first `n_tokens` tokens of the rest to `out`.
    Returns counts. The same seed on both corpora means the same procedure for both."""
    rng = random.Random(seed)
    arrays: list[np.ndarray] = []
    batch: list[str] = []
    seen = 0
    for d in docs:
        seen += 1
        if rng.random() < keep:
            batch.append(d["text"])
        if len(batch) == 2000:
            arrays += encode_docs(tokenizer, batch)
            batch = []
    if batch:
        arrays += encode_docs(tokenizer, batch)
    order = list(range(len(arrays)))
    rng.shuffle(order)
    held = [arrays[i] for i in order[-n_held:]]
    train = [arrays[i] for i in order[:-n_held]]
    flat = np.concatenate(train)
    if len(flat) < n_tokens:
        raise SystemExit(
            f"{out.name}: only {len(flat):,} tokens, need {n_tokens:,}; raise the keep share"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    flat[:n_tokens].tofile(out)
    held_flat = np.concatenate(held)
    held_flat.tofile(out.with_name(out.stem.replace("_train", "_heldout") + ".bin"))
    return {
        "documents_seen": seen,
        "documents_tokenized": len(arrays),
        "tokens_available": int(len(flat)),
        "tokens_written": n_tokens,
        "heldout_documents": n_held,
        "heldout_tokens": int(len(held_flat)),
    }


# ---- checkpoints -----------------------------------------------------------------------------


def save_checkpoint(path: Path, model, opt, step: int, history: list[dict]) -> None:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    flat = {f"m.{k}": v for k, v in tree_flatten(model.parameters())}
    flat |= {f"o.{k}": v for k, v in tree_flatten(opt.state) if isinstance(v, mx.array)}
    flat["step"] = mx.array(step)
    mx.savez(str(path), **flat)
    path.with_suffix(".history.json").write_bytes(orjson.dumps(history))


def load_weights(path: Path, model) -> None:
    """Load only the model's weights from a checkpoint written by save_checkpoint."""
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    flat = dict(mx.load(str(path)).items())
    model.update(tree_unflatten([(k[2:], v) for k, v in flat.items() if k.startswith("m.")]))
    mx.eval(model.parameters())


def load_checkpoint(path: Path, model, opt) -> tuple[int, list[dict]]:
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    flat = dict(mx.load(str(path)).items())
    model.update(tree_unflatten([(k[2:], v) for k, v in flat.items() if k.startswith("m.")]))
    opt.state = tree_unflatten([(k[2:], v) for k, v in flat.items() if k.startswith("o.")])
    mx.eval(model.parameters(), opt.state)
    return int(flat["step"].item()), orjson.loads(path.with_suffix(".history.json").read_bytes())
