# Same as solution/data.py: nothing to write in this file.
"""TinyStories, the tokenizer, and the token streams both twins train on.

Everything downloaded or built goes under outputs/data/, which git ignores. TinyStories is
pinned to the commit that was `main` on 27 December 2026.

Layout of the token data: one long stream of token ids in which every story starts with the
BOS token. A training example is 128 tokens read from the stream starting at a story's BOS,
so position 0 is always BOS and the rest is the story (and the start of the next ones, if
the story is shorter than 127 tokens).
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SMALL = os.environ.get("FLAB_SMALL") == "1"
DATA = ROOT / "outputs" / ("data-small" if SMALL else "data")

TINYSTORIES = ("roneneldan/TinyStories", "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64")
TRAIN_FILE = "data/train-00000-of-00004-2d5a1467fff1081b.parquet"
VALID_FILE = "data/validation-00000-of-00001-869c898b519ad725.parquet"

BOS, MASK = 0, 1  # token ids of the two special tokens
BPE_VOCAB = 8192  # tokens the tokenizer knows, the two specials included
RESERVED = 256  # ids after the tokenizer's that step 4 uses for made-up names
VOCAB = BPE_VOCAB + RESERVED  # the model's vocabulary
BLOCK = 128  # tokens in a training example: BOS and 127 more

N_STORIES = 600 if SMALL else 400_000  # stories encoded for training
N_TOKENIZER_STORIES = 300 if SMALL else 100_000
N_VALID_STORIES = 100 if SMALL else 4_000


def download() -> dict[str, Path]:
    """Fetch the two parquet files (about 260 MB). Returns their local paths."""
    from huggingface_hub import hf_hub_download

    repo, rev = TINYSTORIES
    return {
        name: Path(
            hf_hub_download(repo, f, repo_type="dataset", revision=rev, local_dir=DATA / "raw")
        )
        for name, f in (("train", TRAIN_FILE), ("valid", VALID_FILE))
    }


def stories(path: Path, limit: int | None = None) -> Iterator[str]:
    """Yield the text of the stories in a parquet file."""
    n = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=5000, columns=["text"]):
        for text in batch.column("text").to_pylist():
            yield text.strip()
            n += 1
            if limit is not None and n >= limit:
                return


def train_tokenizer(texts: Iterator[str], path: Path) -> None:
    """A byte-level BPE with BPE_VOCAB tokens. BOS is id 0 and MASK is id 1."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=BPE_VOCAB,
        special_tokens=["<|bos|>", "<|mask|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer)
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(path))


def encode_stream(tokenizer, texts: Iterator[str], batch: int = 2000) -> np.ndarray:
    """All stories as one uint16 stream, each starting with BOS."""
    out, buf = [], []

    def flush():
        for enc in tokenizer.encode_batch(buf):
            out.append(np.array([BOS, *enc.ids], dtype=np.uint16))
        buf.clear()

    for text in texts:
        buf.append(text)
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    return np.concatenate(out)


def story_starts(stream: np.ndarray) -> np.ndarray:
    """Positions of the BOS tokens, at which windows may start. The last ones, too close to
    the end for a full window, are dropped."""
    starts = np.flatnonzero(stream == BOS)
    return starts[starts + BLOCK <= len(stream)]


def clean_starts(stream: np.ndarray) -> np.ndarray:
    """Story starts whose first 128 tokens all belong to one story (no BOS after position 0).
    Infilling and generation are tested on these, so a window is one story's opening."""
    starts = story_starts(stream)
    bos = np.flatnonzero(stream == BOS)
    next_bos = np.searchsorted(bos, starts, side="right")
    following = np.where(next_bos < len(bos), bos[np.minimum(next_bos, len(bos) - 1)], 1 << 60)
    return starts[following - starts >= BLOCK]


def windows(stream: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """The 128-token windows at `starts`, as an int64 array of shape (len(starts), 128)."""
    return np.stack([stream[s : s + BLOCK] for s in starts]).astype(np.int64)


def prepare() -> dict:
    """Download, train the tokenizer, encode, and write the streams. Skips what exists."""
    paths = download()
    tok_path = DATA / "tokenizer.json"
    if not tok_path.exists():
        train_tokenizer(stories(paths["train"], N_TOKENIZER_STORIES), tok_path)
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    info = {}
    for name, limit in (("train", N_STORIES), ("valid", N_VALID_STORIES)):
        out = DATA / f"{name}.bin"
        if not out.exists():
            stream = encode_stream(tok, stories(paths[name], limit))
            stream.tofile(out)
        info[f"{name}_tokens"] = int(out.stat().st_size // 2)
    return info


def load_tokenizer():
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(DATA / "tokenizer.json"))


def load_stream(name: str) -> np.ndarray:
    return np.fromfile(DATA / f"{name}.bin", dtype=np.uint16)


def decode(tokenizer, ids) -> str:
    """Text of a token id sequence: BOS and MASK are dropped, and so are the reserved ids."""
    return tokenizer.decode([int(i) for i in ids if 1 < int(i) < BPE_VOCAB])
