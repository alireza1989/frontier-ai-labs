# Same as solution/tokens.py: nothing to write in this file.
"""Tier 1's training text: TinyStories, tokenized once with GPT-2's tokenizer.

The model has Llama-3.2-1B's shape, including its 128,256-token vocabulary, so that its
memory and FLOPs are those of the published model. Llama 3's own tokenizer needs an
accepted licence on Hugging Face, so the text is tokenized with GPT-2's (50,257 tokens,
no login). Token ids above 50,256 never appear in the input; the output head still
scores all 128,256, so the compute is unchanged.

`python -m solution.tokens` downloads one TinyStories training file and the validation
file (the same pinned files as step 3), tokenizes the first stories of each and saves
them as uint16 arrays in outputs/tokens/. A second run finds the files and does nothing.

Every training step reads a fixed set of random windows: the starts depend only on the
seed and the step number (batch_starts), and each rank takes its own slice of them. So
every layout and every number of GPUs sees exactly the same batches, and a run that is
started again repeats the same steps.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from .data import REPO, REVISION, TRAIN_FILE, VAL_FILE

TOKENIZER_REPO = "openai-community/gpt2"
TOKENIZER_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"  # pinned
END_OF_TEXT = 50_256  # GPT-2's <|endoftext|>, put after every story
SMALL = os.environ.get("FLAB_SMALL") == "1"
TRAIN_TOKENS = 2_000_000 if SMALL else 60_000_000
VAL_TOKENS = 200_000 if SMALL else 2_000_000
TOKEN_DIR = Path("outputs/tokens-small" if SMALL else "outputs/tokens")


def token_paths(directory: Path = TOKEN_DIR) -> tuple[Path, Path]:
    return directory / "train.npy", directory / "validation.npy"


def tokenize_stories(stories, encode_batch, max_tokens: int, batch: int = 4096) -> np.ndarray:
    """Tokenize `stories` (an iterable of strings) in order until there are `max_tokens`.

    `encode_batch` maps a list of strings to a list of token-id lists. END_OF_TEXT goes
    after every story. Returns exactly `max_tokens` ids as uint16 (fewer if the stories
    run out).
    """
    chunks, total, pending = [], 0, []

    def flush():
        nonlocal total
        for ids in encode_batch(pending):
            chunks.append(np.asarray([*ids, END_OF_TEXT], dtype=np.uint16))
            total += len(ids) + 1
        pending.clear()

    for text in stories:
        pending.append(text)
        if len(pending) == batch:
            flush()
            if total >= max_tokens:
                break
    if pending and total < max_tokens:
        flush()
    out = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint16)
    return out[:max_tokens]


def _stories(filename: str):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, filename, repo_type="dataset", revision=REVISION)
    for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=1024):
        yield from batch.column(0).to_pylist()


def prepare(directory: Path = TOKEN_DIR) -> tuple[Path, Path]:
    """Download and tokenize, unless the token files are already there."""
    train_path, val_path = token_paths(directory)
    if train_path.exists() and val_path.exists():
        print(f"token files already in {directory}/")
        return train_path, val_path
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tok_file = hf_hub_download(TOKENIZER_REPO, "tokenizer.json", revision=TOKENIZER_REVISION)
    tokenizer = Tokenizer.from_file(tok_file)

    def encode_batch(texts):
        return [e.ids for e in tokenizer.encode_batch(texts)]

    directory.mkdir(parents=True, exist_ok=True)
    for path, filename, n in (
        (train_path, TRAIN_FILE, TRAIN_TOKENS),
        (val_path, VAL_FILE, VAL_TOKENS),
    ):
        ids = tokenize_stories(_stories(filename), encode_batch, n)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, ids)
        tmp.replace(path)  # only a finished file gets the real name
        print(f"{path}: {len(ids):,} tokens")
    return train_path, val_path


def batch_starts(step: int, n_tokens: int, seq: int, global_batch: int, seed: int) -> np.ndarray:
    """Start positions of the `global_batch` windows of step `step`.

    Each window is seq + 1 tokens: the first seq are the input, the last seq the targets.
    The starts depend only on (seed, step), never on the rank or the number of GPUs.
    """
    rng = np.random.default_rng([seed, step])
    return rng.integers(0, n_tokens - seq - 1, size=global_batch)


def windows(tokens: np.ndarray, starts: np.ndarray, seq: int):
    """Inputs and targets, int64 tensors of shape (len(starts), seq), on the CPU."""
    import torch

    idx = starts[:, None] + np.arange(seq + 1)
    chunk = torch.from_numpy(np.asarray(tokens[idx], dtype=np.int64))
    return chunk[:, :-1], chunk[:, 1:]


def validation_starts(n_tokens: int, seq: int, count: int) -> np.ndarray:
    """`count` evenly spaced windows over the validation tokens: the same in every run."""
    return np.linspace(0, n_tokens - seq - 1, count).astype(np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, default=TOKEN_DIR)
    prepare(parser.parse_args().dir)


if __name__ == "__main__":
    main()
