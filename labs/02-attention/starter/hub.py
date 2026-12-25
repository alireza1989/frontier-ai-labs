# Same as solution/hub.py: nothing to write in this file.
"""Read model configs and parameter counts from the Hugging Face Hub.

Each model is pinned to the commit I read on 2026-12-25, so the numbers don't change
if a model's repo is updated. To read the newest version instead, set the revision to
"main".
"""

from __future__ import annotations

import json

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import GatedRepoError

# (repo id, commit), in the order the course lists them.
MODELS = [
    ("meta-llama/Llama-3.1-8B", "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"),
    ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    ("deepseek-ai/DeepSeek-V3", "e815299b0bcbac849fa540c768ef21845365c9eb"),
    ("Qwen/Qwen3-Next-80B-A3B-Instruct", "9c7f2fbe84465e40164a94cc16cd30b6999b0cc7"),
    ("moonshotai/Kimi-Linear-48B-A3B-Instruct", "e1df551a447157d4658b573f9a695d57658590e9"),
]

GATED_HELP = (
    "{repo} is gated. Accept its licence on https://huggingface.co/{repo}, "
    "then run `uv run hf auth login` and run this step again."
)


class GatedModel(Exception):
    """The config can't be read until you accept the model's licence and log in."""


def load_config(repo: str, revision: str) -> dict:
    """Download a model's config.json (a few KB) and return it as a dict.

    hf_hub_download caches the file under ~/.cache/huggingface, so a second run
    reads it from disk.
    """
    try:
        path = hf_hub_download(repo, "config.json", revision=revision)
    except GatedRepoError as err:
        raise GatedModel(GATED_HELP.format(repo=repo)) from err
    with open(path) as f:
        return json.load(f)


def param_count(repo: str, revision: str) -> int:
    """Number of parameters in the model's safetensors files, as the Hub reports it.

    The Hub counts the tensors in the published checkpoint, so for DeepSeek-V3 and
    Qwen3-Next this includes their multi-token-prediction layers. It needs no login, even
    for gated models.
    """
    info = HfApi().model_info(repo, revision=revision, expand=["safetensors"])
    return info.safetensors.total
