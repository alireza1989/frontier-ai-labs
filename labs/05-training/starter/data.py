# Same as solution/data.py: nothing to write in this file.
"""TinyStories as bytes, and random training windows from it.

TinyStories (https://huggingface.co/datasets/roneneldan/TinyStories) is about two
million short stories written by GPT-3.5 and GPT-4 in simple English. Step 3 uses
the first stories of one training file and of the validation file, as UTF-8 bytes,
with a zero byte after each story to mark where it ends.
"""

from __future__ import annotations

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download

REPO = "roneneldan/TinyStories"
REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"  # pinned so the data can't change
TRAIN_FILE = "data/train-00000-of-00004-2d5a1467fff1081b.parquet"  # 249 MB
VAL_FILE = "data/validation-00000-of-00001-869c898b519ad725.parquet"  # 10 MB
END_OF_STORY = b"\0"


def load_bytes(split: str, max_bytes: int) -> np.ndarray:
    """The first stories of `split` ("train" or "validation") as a uint8 array.

    Downloads the parquet file once into the Hugging Face cache, then reads stories in
    order until there are at least `max_bytes` bytes.
    """
    filename = TRAIN_FILE if split == "train" else VAL_FILE
    path = hf_hub_download(REPO, filename, repo_type="dataset", revision=REVISION)
    chunks, total = [], 0
    for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=1024):
        for text in batch.column(0).to_pylist():
            data = text.encode("utf-8") + END_OF_STORY
            chunks.append(data)
            total += len(data)
        if total >= max_bytes:
            break
    return np.frombuffer(b"".join(chunks)[:max_bytes], dtype=np.uint8)


class Windows:
    """Random windows of `seq` + 1 bytes: inputs are the first `seq`, targets the last."""

    def __init__(self, data: np.ndarray, seq: int, batch: int, seed: int):
        if len(data) <= seq + 1:
            raise ValueError("not enough data for one window")
        self.data, self.seq, self.batch = torch.from_numpy(data.astype(np.int64)), seq, batch
        self.rng = np.random.default_rng(seed)

    def next(self, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        starts = self.rng.integers(0, len(self.data) - self.seq - 1, size=self.batch)
        chunk = torch.stack([self.data[s : s + self.seq + 1] for s in starts])
        return chunk[:, :-1].to(device), chunk[:, 1:].to(device)


def fixed_windows(data: np.ndarray, seq: int, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`count` evenly spaced windows, the same every time: the validation set."""
    starts = np.linspace(0, len(data) - seq - 1, count).astype(np.int64)
    chunk = torch.stack([torch.from_numpy(data[s : s + seq + 1].astype(np.int64)) for s in starts])
    return chunk[:, :-1], chunk[:, 1:]
