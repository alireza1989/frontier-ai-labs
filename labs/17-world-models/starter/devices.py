# Same as solution/devices.py: nothing to write in this file.
"""Pick the device, and free memory between batches on a Mac with 16 GB."""

from __future__ import annotations

import argparse

import torch


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def add_device_argument(parser: argparse.ArgumentParser) -> None:
    # cuda works in the code but hasn't been run: on Linux, uv sync installs a CPU-only torch.
    parser.add_argument(
        "--device",
        default=default_device(),
        choices=["cpu", "mps", "cuda"],
        help="where to train (default: the best one here)",
    )


def free_memory(device: str) -> None:
    """Hand cached memory back. On Apple silicon the GPU shares the 16 GB with everything else."""
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()
