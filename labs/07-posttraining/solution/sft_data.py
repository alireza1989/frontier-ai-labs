"""Step 1's data: 2,000 human-written chat examples from No Robots, in mlx-lm's format.

No Robots (HuggingFaceH4/no_robots) has 10,000 instructions and answers written by
people rather than by a model, across ten categories such as generation, open QA,
brainstorming, rewriting and coding. Its licence is CC BY-NC 4.0, so this lab
downloads it and never commits it.
"""

from __future__ import annotations

import random
from pathlib import Path

DATASET = "HuggingFaceH4/no_robots"
REVISION = "e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b"
MAX_CHARS = 3000  # drops the longest examples, about 4% of the training split
ROLES = ("system", "user", "assistant")


def fetch(split: str) -> list[dict]:
    """The rows of one split ("train" or "test") at the pinned revision."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        DATASET, f"data/{split}-00000-of-00001.parquet", repo_type="dataset", revision=REVISION
    )
    return pq.read_table(path).to_pylist()


def to_record(row: dict) -> dict | None:
    """One No Robots row as an mlx-lm chat record, or None if it doesn't fit.

    mlx-lm's chat format is one JSON object per line: {"messages": [{"role": ...,
    "content": ...}, ...]}, rendered with the model's chat template. Keep only the
    "role" and "content" of each message. Return None if a role isn't one of ROLES,
    if the last message isn't the assistant's (there would be nothing to learn), or
    if the contents add up to more than MAX_CHARS characters.
    """
    # BEGIN SOLUTION
    messages = [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
    if not messages or messages[-1]["role"] != "assistant":
        return None
    if any(m["role"] not in ROLES for m in messages):
        return None
    if sum(len(m["content"]) for m in messages) > MAX_CHARS:
        return None
    return {"messages": messages}
    # END SOLUTION


def write_dataset(folder: Path, train: list[dict], valid: list[dict]) -> list[Path]:
    """Write the records where `mlx_lm.lora --train --data <folder>` looks for them.

    mlx-lm reads train.jsonl (required for training), valid.jsonl (for the
    validation loss) and test.jsonl (only with --test) from the folder, one JSON
    record per line. Write the first two and return their paths.
    """
    # BEGIN SOLUTION
    import json

    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, records in (("train", train), ("valid", valid)):
        path = folder / f"{name}.jsonl"
        with path.open("w") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        paths.append(path)
    return paths
    # END SOLUTION


def sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    """n records chosen at random (with a fixed seed) from the rows that fit."""
    records = [r for r in map(to_record, rows) if r is not None]
    if len(records) < n:
        raise ValueError(f"only {len(records)} usable rows, need {n}")
    return random.Random(seed).sample(records, n)
