"""Seed every random number generator a lab might use, so a run can be repeated."""

from __future__ import annotations

import importlib.util
import os
import random


def _installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def seed_everything(seed: int) -> int:
    """Seed Python's `random`, and NumPy, PyTorch and MLX if they are installed.

    `torch.manual_seed` seeds the CPU, every CUDA device and MPS in one call (see
    `_manual_seed_impl` in torch/random.py). PYTHONHASHSEED is set too, but it only
    affects Python processes started after this call.

    The same seed does not promise bit-identical results on a GPU: some GPU kernels
    are nondeterministic. Returns the seed so you can log it.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if _installed("numpy"):
        import numpy as np

        np.random.seed(seed)
    if _installed("torch"):
        import torch

        torch.manual_seed(seed)
    if _installed("mlx"):
        import mlx.core as mx

        mx.random.seed(seed)
    return seed
