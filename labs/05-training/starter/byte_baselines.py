# Same as solution/byte_baselines.py: nothing to write in this file.
"""How well plain byte statistics predict TinyStories, to read step 3's loss curves against.

Two baselines, in nats per byte like step 3's losses:

- unigram: predict every byte from how often each byte occurs;
- bigram: predict each byte from the byte just before it.

Both are fitted on the training bytes step 3 trains on and scored on the validation bytes
it evaluates on. A model whose loss sits near the bigram baseline has learned which byte
tends to follow which, and nothing that needs a longer context.

Run with: uv run python -m solution.byte_baselines
Writes step3_byte_baselines.json.
"""

from __future__ import annotations

import numpy as np

from flab import results_dir, write_result

from .data import load_bytes
from .step3 import TRAIN_BYTES, VAL_BYTES

OUT = results_dir(__package__)


def cross_entropy(train: np.ndarray, test: np.ndarray, order: int) -> float:
    """Mean -log p(byte) on `test`, in nats, of an order-0 or order-1 byte model fitted on
    `train`. Every count starts at 1 (add-one smoothing), so no byte has probability 0."""
    train, test = train.astype(np.int64), test.astype(np.int64)
    if order == 0:
        counts = np.bincount(train, minlength=256) + 1.0
        return float(-np.log(counts[test] / counts.sum()).mean())
    if order == 1:
        counts = np.bincount(train[:-1] * 256 + train[1:], minlength=256 * 256)
        counts = counts.reshape(256, 256) + 1.0
        probs = counts / counts.sum(axis=1, keepdims=True)
        return float(-np.log(probs[test[:-1], test[1:]]).mean())
    raise ValueError("order must be 0 or 1")


def main() -> None:
    train = load_bytes("train", TRAIN_BYTES)
    val = load_bytes("validation", VAL_BYTES)
    result = {
        "train_bytes": len(train),
        "validation_bytes": len(val),
        "unigram_nats_per_byte": cross_entropy(train, val, 0),
        "bigram_nats_per_byte": cross_entropy(train, val, 1),
    }
    uni, bi = result["unigram_nats_per_byte"], result["bigram_nats_per_byte"]
    print(f"Fitted on {len(train):,} training bytes, scored on {len(val):,} validation bytes:")
    print(f"   unigram (byte frequencies alone):  {uni:.3f} nats per byte")
    print(f"   bigram (given the previous byte):  {bi:.3f} nats per byte")
    path = write_result(OUT / "step3_byte_baselines.json", {"step": "step3", **result})
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
