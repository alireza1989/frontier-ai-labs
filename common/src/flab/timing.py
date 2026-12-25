"""Time a function the way GPU code needs: warm up first, and wait for the device.

GPUs and MLX run work asynchronously. A call returns as soon as the work is queued,
so a plain timer around it measures how long it took to queue the work, not to run it.
`sync()` waits until the device has finished, and `time_fn()` calls it after every
timed call, before the clock stops.

The first few calls of a function are often slower than the rest (compilation, caches,
memory allocation), so `time_fn()` runs it a few times untimed before measuring.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

DEVICES = ("cpu", "cuda", "mps", "mlx")


def sync(device: str = "cpu") -> None:
    """Block until all queued work on `device` has finished.

    `device` is "cpu" (nothing to wait for), "cuda" or "cuda:N", "mps" (PyTorch on
    Apple silicon) or "mlx". torch and mlx are imported only when they are needed,
    so this module works without either installed.
    """
    if device == "cpu":
        return
    if device == "cuda" or device.startswith("cuda:"):
        import torch

        torch.cuda.synchronize(device)
    elif device == "mps":
        import torch

        torch.mps.synchronize()
    elif device == "mlx":
        import mlx.core as mx

        mx.synchronize()
    else:
        raise ValueError(f"unknown device {device!r}; expected one of {DEVICES} or 'cuda:N'")


@dataclass(frozen=True)
class Timing:
    """Wall-clock times of the timed calls, in seconds."""

    times_s: tuple[float, ...]

    @property
    def median_s(self) -> float:
        return statistics.median(self.times_s)

    @property
    def mean_s(self) -> float:
        return statistics.fmean(self.times_s)

    @property
    def stdev_s(self) -> float:
        return statistics.stdev(self.times_s) if len(self.times_s) > 1 else 0.0

    @property
    def min_s(self) -> float:
        return min(self.times_s)

    def summary(self) -> dict[str, float | int]:
        """The numbers worth writing to a result file."""
        return {
            "median_s": self.median_s,
            "mean_s": self.mean_s,
            "stdev_s": self.stdev_s,
            "min_s": self.min_s,
            "repeats": len(self.times_s),
        }


def time_fn(
    fn: Callable[[], Any], *, warmup: int = 3, repeats: int = 10, device: str = "cpu"
) -> Timing:
    """Call `fn()` `warmup` times untimed, then `repeats` times timed.

    Report the median: one slow call (another process, a page fault) moves it less
    than it moves the mean.

    For MLX, `fn` must call `mx.eval(...)` on its outputs. MLX is lazy: without
    `mx.eval` it builds the computation graph and does no work at all.
    """
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    for _ in range(warmup):
        fn()
    sync(device)

    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        sync(device)
        times.append(time.perf_counter() - start)
    return Timing(tuple(times))
