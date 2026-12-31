# Same as solution/measure.py: nothing to write in this file.
"""What steps 5 to 8 share: the models and settings, throughput, result units and the crossover.

Standard library only, so the CPU tests and both Tier 1 environments can import it.

Throughput is measured the same way for every model (the brief's check for step 7): the tokens
generated, summed over every answer, divided by the seconds the batches took, from the prompt
text going in to the answer text coming out. A batch of B prompts goes in at once and the clock
stops when the last answer is back; the next batch starts after that. A token counts up to and
including the stop token, which is how vLLM counts `completion_tokens`.

Long steps write one result file per unit of work (a model, a setting and a batch size) under
results/stepN/ and skip units whose file is already there, so a run that a spot machine loses
halfway can carry on (fetch the files, commit them, set up a new machine, run the step again).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

DLLMS = ("llada", "dream")
AR = "qwen"
MODELS = (*DLLMS, AR)
LABELS = {
    "llada": "LLaDA-8B-Instruct",
    "dream": "Dream-v0-Instruct-7B",
    "qwen": "Qwen2.5-7B-Instruct (vLLM)",
}

AR_REPO = "Qwen/Qwen2.5-7B-Instruct"
AR_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"

GEN_LENGTH = 256  # the dLLMs' answer length, and the AR model's max_tokens
DEFAULT = {"block_length": 32, "threshold": 0.9, "cache": "dual"}  # Fast-dLLM's main setting
# Step 6's grid: the threshold at block 32, then the block size at threshold 0.9.
THRESHOLDS = (0.5, 0.7, 0.9, 0.95, 1.0)  # 1.0: in practice one token a pass
BLOCKS = (8, 16, 64)


def grid() -> list[dict]:
    """Step 6's eight dLLM settings (thresholds, then block sizes), all with the dual cache."""
    rows = [{"block_length": 32, "threshold": t, "cache": "dual"} for t in THRESHOLDS]
    rows += [{"block_length": b, "threshold": 0.9, "cache": "dual"} for b in BLOCKS]
    return rows


def label(setting: dict) -> str:
    """The same short name decode.Settings.label gives, without importing torch."""
    t = setting.get("threshold")
    rule = f"t{t:g}" if t is not None else f"s{setting.get('steps')}"
    return f"{setting['cache']}-b{setting['block_length']}-{rule}"


def summarize(records: list[dict], waves: list[dict]) -> dict:
    """Accuracy and throughput of a run. `waves` are the batches: size, seconds, tokens."""
    seconds = sum(w["seconds"] for w in waves)
    tokens = sum(w["tokens"] for w in waves)
    n = len(records)
    return {
        "problems": n,
        "accuracy": sum(r["correct"] for r in records) / n if n else None,
        "tokens": tokens,
        "seconds": seconds,
        "tokens_per_second": tokens / seconds if seconds else None,
        "mean_tokens": tokens / n if n else None,
        "truncated": sum(not r["stopped"] for r in records),
    }


def throughput(waves: list[dict]) -> float:
    """Generated tokens per second over all the batches: one function for every model."""
    seconds = sum(w["seconds"] for w in waves)
    return sum(w["tokens"] for w in waves) / seconds


def crossover(ar: dict[int, float], dllm: dict[int, float]) -> dict:
    """The smallest batch size at which the AR server's throughput is above the dLLM's.

    `ar` and `dllm` map batch size to tokens per second, at the batch sizes both have. Returns
    the batch size (None if the dLLM stays ahead at every size tried) and whether the dLLM was
    ahead at the smallest size (if not, there is no crossover to find: AR leads throughout)."""
    sizes = sorted(set(ar) & set(dllm))
    if not sizes:
        raise ValueError("no batch size measured for both")
    first = next((b for b in sizes if ar[b] > dllm[b]), None)
    return {
        "batch_sizes": sizes,
        "dllm_ahead_at_smallest": dllm[sizes[0]] >= ar[sizes[0]],
        "ar_overtakes_at": first,
    }


def unit_path(step_dir: Path, model: str, setting: str | None, batch: int) -> Path:
    name = f"{model}_{setting}_bs{batch}" if setting else f"{model}_bs{batch}"
    return step_dir / f"{name}.json"


def skip(path: Path) -> bool:
    """True if this unit's result file is already there (FLAB_FORCE=1 runs it again)."""
    if path.exists() and os.environ.get("FLAB_FORCE") != "1":
        print(f"skip {path} (exists; FLAB_FORCE=1 runs it again)")
        return True
    return False


def read_units(step_dir: Path) -> list[dict]:
    """Every unit's `result`, from the files a step wrote."""
    return [json.loads(p.read_text())["result"] for p in sorted(step_dir.glob("*.json"))]


def parse_prometheus(text: str, names: list[str]) -> dict[str, float]:
    """Sum each counter in `names` over its label sets, from Prometheus text (vLLM's /metrics)."""
    out = dict.fromkeys(names, 0.0)
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        metric = line.split("{", 1)[0].split(" ", 1)[0]
        if metric in out:
            out[metric] += float(line.rsplit(" ", 1)[1])
    return out
