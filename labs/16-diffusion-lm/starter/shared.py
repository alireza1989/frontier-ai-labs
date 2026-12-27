# Same as solution/shared.py: nothing to write in this file.
"""What the four steps share: the settings, where checkpoints live, and loading the twins."""

from __future__ import annotations

import os
from pathlib import Path

import torch

from . import data
from .model import Config
from .train import load_model

SMALL = os.environ.get("FLAB_SMALL") == "1"
SEED = 0
STEPS = 20 if SMALL else 5000
BATCH = 16 if SMALL else 64
PEAK_LR = 1e-3
WARMUP = 5 if SMALL else 200
EVAL_EVERY = 10 if SMALL else 500
KINDS = ("ar", "mdlm")
GPT2_DEVICE_NOTE = "GPT-2 small scores the samples"


def config() -> Config:
    if SMALL:
        return Config(layers=2, width=64, heads=4)
    return Config()  # 6 layers, width 512, 8 heads: 23.3 M parameters with the tied embedding


def work_dir(package: str | None) -> Path:
    """Checkpoints passed from step to step: outputs/work/<package>[-small]/, gitignored."""
    return Path("outputs") / "work" / f"{package or 'script'}{'-small' if SMALL else ''}"


def load_twins(package: str | None, device: str) -> dict[str, torch.nn.Module]:
    """Both trained twins, from the checkpoints step 1 wrote."""
    out = {}
    for kind in KINDS:
        path = work_dir(package) / f"{kind}.pt"
        if not path.exists():
            raise SystemExit(f"{path} is missing. Run step 1 first.")
        out[kind] = load_model(path, device)
    return out


def held_out_windows(n: int, clean: bool = False) -> torch.Tensor:
    """The first `n` windows of the validation stream that start a story. With `clean`, only
    those whose 128 tokens all belong to one story."""
    stream = data.load_stream("valid")
    starts = data.clean_starts(stream) if clean else data.story_starts(stream)
    return torch.from_numpy(data.windows(stream, starts[:n]))
