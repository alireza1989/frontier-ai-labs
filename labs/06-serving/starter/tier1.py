# Same as solution/tier1.py: nothing to write in this file.
"""Settings the Tier 1 steps (5 to 8) share. They serve Qwen3-8B with vLLM and SGLang on a
rented NVIDIA GPU and measure them with the load generator in loadgen.py.

The client side (this package, numpy, matplotlib) runs in the lab's main environment. Each
engine runs in its own environment, tier1/vllm/ and tier1/sglang/, because vLLM 0.36.0 and
SGLang 1.0.1 pin different builds of torch (see engines.py).

FLAB_SMALL=1 shrinks every trace and sweep so a whole step finishes in minutes on one L4.
Those runs write to outputs/solution-small/, never to results/.
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

from flab import results_dir

SMALL = os.environ.get("FLAB_SMALL") == "1"
OUT = results_dir(__package__)

# The model of the cost model, at the commit roofline.QWEN3_8B was read from. Both engines
# download the same files into the shared Hugging Face cache.
MODEL_REPO = "Qwen/Qwen3-8B"
MODEL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
SERVED_NAME = "qwen3-8b"

# Qwen3-8B handles 32,768 tokens natively (its model card). On a 24 GB L4 the weights leave
# room for about 25,000 tokens of KV cache, so the dry run caps requests at 8,192.
MAX_MODEL_LEN = 8192 if SMALL else 32768
# Tokens per engine step for chunked prefill. 8,192 is the default of both engines on an
# H100 (vLLM's arg_utils.py and SGLang's memory_hook.py, links in engines.py), set explicitly
# so both engines use it. The dry run on a 24 GB L4 uses 4,096, SGLang's own default there:
# SGLang sets aside about 1.5 MB of memory per chunk token for activations before it sizes
# the KV cache, and with 8,192 that left too little on an L4 (see engines.py).
CHUNK = 4096 if SMALL else 8192

# The targets goodput is counted against, the same as in step 2's simulator.
TTFT_SLO = 1.0
TPOT_SLO = 0.05

# The price the GPU actually cost, for the cost per million tokens in step 8. The default is
# Google Cloud's spot price for one H100 (a3-highgpu-1g) in us-central1 on 29 December 2026,
# from gpu/README.md. Set FLAB_GPU_PRICE to what you paid.
GPU_PRICE = float(os.environ.get("FLAB_GPU_PRICE", "6.59"))


def gzipped(path: Path) -> Path:
    """Where a result file lives after compressing: the per-run files of steps 5 to 7 are
    committed as .json.gz to keep the repo small."""
    return path.with_name(path.name + ".gz")


def stored(path: Path) -> bool:
    """True when a result file exists, plain or gzipped."""
    return path.is_file() or gzipped(path).is_file()


def done(path: Path) -> bool:
    """True when a measurement's result file exists, so a rerun after a spot VM was taken
    back skips it. Delete the file to measure again."""
    if stored(path):
        print(f"  {path} exists, skipping")
        return True
    return False


def load(path: Path) -> dict:
    """The "result" part of a result file, read from `path` or from its .json.gz copy."""
    if not path.is_file() and gzipped(path).is_file():
        with gzip.open(gzipped(path), "rt") as f:
            return json.load(f)["result"]
    return json.loads(path.read_text())["result"]


def gpu_name() -> str:
    """The first NVIDIA GPU's name from nvidia-smi, or "" when there is none."""
    from flab.results import nvidia_gpus

    gpus = nvidia_gpus()
    return gpus[0].split(",")[0].strip() if gpus else ""
