# Same as solution/data.py: nothing to write in this file.
"""TinyStories for step 1: download, a small BPE tokenizer, token arrays and batches.

The Parquet files come from the Hugging Face dataset page the course links, pinned to a
commit. Step 1 trains a byte-level BPE tokenizer of 4,096 tokens on the first stories,
because GPT-2's 50,257-token vocabulary would make the output layer of these small
models bigger than all their experts together. Tokens and tokenizer are cached in
outputs/data/, so only the first run downloads and tokenizes.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

REPO = "roneneldan/TinyStories"
REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"  # the commit I read on 2026-12-26
FILES = {
    "train": "data/train-00000-of-00004-2d5a1467fff1081b.parquet",  # 249 MB, a quarter of train
    "validation": "data/validation-00000-of-00001-869c898b519ad725.parquet",  # 10 MB
}
EOT = "<|endoftext|>"  # separates stories
CACHE = Path("outputs") / "data"


def stories(split: str) -> list[str]:
    """Every story in the split's Parquet file (downloaded on first use)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, FILES[split], repo_type="dataset", revision=REVISION)
    return pq.read_table(path, columns=["text"]).column("text").to_pylist()


def train_tokenizer(texts: list[str], vocab_size: int):
    """A byte-level BPE tokenizer (the kind GPT-2 uses) trained on texts, with EOT as its
    one special token, id 0."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer)
    return tok


def encode(tok, texts: list[str]) -> np.ndarray:
    """All texts as one uint16 array of token ids, each followed by EOT."""
    eot = tok.token_to_id(EOT)
    ids = []
    for enc in tok.encode_batch(texts):
        ids.extend(enc.ids)
        ids.append(eot)
    return np.asarray(ids, dtype=np.uint16)


def prepare(
    train_stories: int, val_stories: int, tokenizer_stories: int, vocab_size: int, small: bool
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Train and validation tokens, and a description of them for the result file.

    The tokenizer learns from the first tokenizer_stories training stories. The model
    trains on the first train_stories of the training file and is evaluated on the
    first val_stories of the validation file. A small run (FLAB_SMALL=1) takes both
    from the validation file only, to skip the 249 MB download: training stories from
    the front, validation stories from the back.
    """
    # Everything the cached files depend on is in their name, so a change of any of
    # these makes new files instead of reusing old ones.
    sizes = f"v{vocab_size}-t{tokenizer_stories}-{train_stories}-{val_stories}"
    tag = f"{'small-' if small else ''}{REVISION[:8]}-{sizes}"
    tok_path = CACHE / f"tinystories-bpe-{tag}.json"
    arrays = CACHE / f"tinystories-{tag}.npz"
    if tok_path.exists() and arrays.exists():
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tok_path))
        saved = np.load(arrays)
        train, val = saved["train"], saved["val"]
    else:
        if small:
            texts = stories("validation")
            train_texts, val_texts = texts[:train_stories], texts[-val_stories:]
        else:
            train_texts = stories("train")[:train_stories]
            val_texts = stories("validation")[:val_stories]
        tok = train_tokenizer(train_texts[:tokenizer_stories], vocab_size)
        train, val = encode(tok, train_texts), encode(tok, val_texts)
        CACHE.mkdir(parents=True, exist_ok=True)
        tok.save(str(tok_path))
        np.savez(arrays, train=train, val=val)
    info = {
        "dataset": REPO,
        "revision": REVISION,
        "files": [FILES["validation"]] if small else list(FILES.values()),
        "train_stories": train_stories,
        "val_stories": val_stories,
        "tokenizer_stories": tokenizer_stories,
        "vocab_size": tok.get_vocab_size(),
        "tokenizer_sha256": hashlib.sha256(tok.to_str().encode()).hexdigest(),
        "train_tokens": int(len(train)),
        "val_tokens": int(len(val)),
    }
    return train, val, info


def random_batch(
    tokens: np.ndarray, batch: int, context: int, gen: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """batch windows of context + 1 tokens at random offsets: (inputs, targets), the
    targets being the inputs shifted by one."""
    starts = torch.randint(0, len(tokens) - context - 1, (batch,), generator=gen).tolist()
    rows = np.stack([tokens[s : s + context + 1] for s in starts]).astype(np.int64)
    rows = torch.from_numpy(rows)
    return rows[:, :-1], rows[:, 1:]


def fixed_batches(
    tokens: np.ndarray, batch: int, context: int, count: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """The first count * batch windows that don't overlap, in order: the same validation
    batches every time."""
    if len(tokens) < count * batch * context + 1:
        raise ValueError(f"{len(tokens):,} tokens are too few for {count} batches")
    out = []
    for b in range(count):
        rows = [
            tokens[(b * batch + i) * context : (b * batch + i + 1) * context + 1]
            for i in range(batch)
        ]
        rows = torch.from_numpy(np.stack(rows).astype(np.int64))
        out.append((rows[:, :-1], rows[:, 1:]))
    return out
