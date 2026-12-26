# Same as solution/data.py: nothing to write in this file.
"""The two datasets: two moons in 2D (step 1) and MNIST digits (steps 2 to 4)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

MNIST = "ylecun/mnist"
MNIST_REVISION = "77f3279092a1c1579b2250db8eafed0ad422088c"  # the commit I read on 2026-12-26
CACHE = Path("outputs") / "data"  # decoded tensors, so later runs skip the PNG decoding

# sklearn's make_moons draws points on two half circles of radius 1: the upper half of
# one centred at (0, 0) and the lower half of one centred at (1, 0.5), then adds noise.
ARCS = (((0.0, 0.0), 0.0, math.pi), ((1.0, 0.5), math.pi, 2 * math.pi))  # centre, angles


def moons(n: int, noise: float, seed: int) -> torch.Tensor:
    """n points of sklearn's two-moons dataset, as a float32 tensor of shape (n, 2)."""
    from sklearn.datasets import make_moons

    points, _ = make_moons(n_samples=n, noise=noise, random_state=seed)
    return torch.tensor(points, dtype=torch.float32)


def distance_to_moons(points: torch.Tensor) -> torch.Tensor:
    """Distance from each point (rows of an (n, 2) tensor) to the nearer noise-free moon.

    For each half circle: if the point's angle around the centre lies within the arc,
    the distance is | |p - centre| - 1 |; otherwise it is the distance to the nearer end.
    """
    best = None
    for (cx, cy), start, end in ARCS:
        d = points - torch.tensor([cx, cy])
        angle = torch.atan2(d[:, 1], d[:, 0]) % (2 * math.pi)
        on_arc = (angle >= start) & (angle <= end)
        to_circle = (d.norm(dim=1) - 1).abs()
        ends = torch.tensor([[math.cos(a), math.sin(a)] for a in (start, end)])
        to_ends = torch.cdist(d, ends).min(dim=1).values
        dist = torch.where(on_arc, to_circle, to_ends)
        best = dist if best is None else torch.minimum(best, dist)
    return best


def load_mnist(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    """MNIST images as float32 in [-1, 1], shape (n, 1, 28, 28), and int64 labels.

    The first call downloads the Parquet files (about 18 MB for both splits) and decodes
    the PNGs; it caches the result in outputs/data/.
    """
    path = CACHE / f"mnist-{split}.pt"
    if path.exists():
        images, labels = torch.load(path)
    else:
        from datasets import load_dataset

        ds = load_dataset(MNIST, revision=MNIST_REVISION, split=split)
        images = torch.from_numpy(np.stack([np.asarray(im) for im in ds["image"]]))
        labels = torch.tensor(ds["label"], dtype=torch.int64)
        CACHE.mkdir(parents=True, exist_ok=True)
        torch.save((images, labels), path)
    return (images.float() / 127.5 - 1)[:, None], labels
