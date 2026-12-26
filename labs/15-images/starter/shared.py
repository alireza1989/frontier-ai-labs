# Same as solution/shared.py: nothing to write in this file.
"""What steps 2 to 4 share: where they keep checkpoints, the device, sampling and scoring."""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from flab import seed_everything

from .data import load_mnist
from .dit import DiT, DiTConfig
from .flow import euler_sample, guided_velocity
from .metrics import (
    Classifier,
    diversity,
    features_and_predictions,
    frechet_distance,
    train_classifier,
)

SMALL = os.environ.get("FLAB_SMALL") == "1"
CLASSIFIER_SEED = 1
EVAL_SEED = 2  # the noise every evaluation starts from, the same in steps 2, 3 and 4
REAL_SEED = 4  # which real test digits serve as the baseline sample


def work_dir(package: str | None) -> Path:
    """Checkpoints passed from step to step: outputs/work/<package>[-small]/, gitignored.

    The starter and the solution each have their own, so a starter run never replaces
    the solution's model.
    """
    return Path("outputs") / "work" / f"{package or 'script'}{'-small' if SMALL else ''}"


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def add_device_argument(parser) -> None:
    # cuda works in the code but hasn't been run: on Linux, uv sync installs a CPU-only
    # torch, so a CUDA run needs a CUDA build of torch first.
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default=default_device())


def memory_gb(device: str) -> float | None:
    """Memory the MPS driver holds for this process, or None on other devices."""
    return torch.mps.driver_allocated_memory() / 1e9 if device == "mps" else None


def save_dit(path: Path, model: DiT, ema: DiT, steps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": asdict(model.cfg),
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "steps": steps,
        },
        path,
    )


def load_dit(work: Path, device: str) -> tuple[DiT, int]:
    """Step 2's model (its EMA weights) and its training steps, or exit with a message
    if step 2 hasn't run."""
    path = work / "dit.pt"
    if not path.exists():
        sys.exit(f"{path} doesn't exist. Run step 2 first.")
    saved = torch.load(path, map_location=device)
    model = DiT(DiTConfig(**saved["config"])).to(device)
    model.load_state_dict(saved["ema"])
    return model.eval().requires_grad_(False), saved["steps"]


def classifier(work: Path, device: str) -> Classifier:
    """The digit classifier every score uses. Trained once (seeded), then loaded."""
    path = work / "classifier.pt"
    model = Classifier().to(device)
    if path.exists():
        model.load_state_dict(torch.load(path, map_location=device))
        return model.eval()
    images, labels = load_mnist("train")
    if SMALL:
        images, labels = images[:2000], labels[:2000]
    seed_everything(CLASSIFIER_SEED)
    model = train_classifier(images, labels, device, epochs=1 if SMALL else 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return model


def eval_noise(per_class: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The same starting noise and labels for every evaluation: per_class of each digit.

    Drawn on the CPU from its own generator, so it doesn't depend on the device.
    """
    gen = torch.Generator().manual_seed(EVAL_SEED)
    labels = torch.arange(10).repeat_interleave(per_class)
    return torch.randn(len(labels), 1, 28, 28, generator=gen), labels


@torch.no_grad()
def generate(
    model: DiT,
    noise: torch.Tensor,
    labels: torch.Tensor,
    steps: int,
    guidance: float,
    device: str,
    batch: int = 500,
) -> torch.Tensor:
    """Sample with `steps` Euler steps and classifier-free guidance; images on the CPU,
    clipped to [-1, 1]."""
    out = []
    for i in range(0, len(noise), batch):
        x0, y = noise[i : i + batch].to(device), labels[i : i + batch].to(device)

        def velocity(x, t, y=y):
            return guided_velocity(model, x, t, y, guidance, model.cfg.null_label)

        out.append(euler_sample(velocity, x0, steps).clamp(-1, 1).cpu())
    return torch.cat(out)


def pick_per_class(labels: torch.Tensor, per_class: int, seed: int) -> torch.Tensor:
    """Indices of per_class examples of each digit, drawn at random with a fixed seed.

    Not the first ones: MNIST's test set is not shuffled. Its first and second halves
    look different to the classifier, and step 2's result records by how much. (The
    dataset card says the test set has 5,000 digits from each of two groups of writers,
    which may be why.)
    """
    gen = torch.Generator().manual_seed(seed)
    picks = []
    for c in range(10):
        idx = torch.nonzero(labels == c)[:, 0]
        picks.append(idx[torch.randperm(len(idx), generator=gen)[:per_class]])
    return torch.cat(picks)


@dataclass
class Reference:
    """The real test set, as the classifier sees it: what generated samples are scored
    against."""

    classifier: Classifier
    device: str
    features: torch.Tensor  # of the test images not in the real sample
    test_accuracy: float  # the classifier's accuracy on all 10,000 test images
    real: dict  # the scores of a real sample, per_class of each digit, against the rest
    halves: dict  # how the two halves of the test set differ


def reference(work: Path, device: str, per_class: int) -> Reference:
    model = classifier(work, device)
    images, labels = load_mnist("test")
    features, preds = features_and_predictions(model, images, device)
    correct = (preds == labels).float()
    # A real sample of the same size as the generated ones, scored against the other
    # test images, which generated samples are scored against too: the FD a sample of
    # this size gets when nothing is wrong with it, and the diversity of real digits.
    pick = pick_per_class(labels, per_class, REAL_SEED)
    rest = torch.ones(len(labels), dtype=torch.bool)
    rest[pick] = False
    real = {
        "accuracy": float(correct[pick].mean()),
        "fd": frechet_distance(features[pick], features[rest]),
        "diversity": diversity(images[pick], labels[pick]),
    }
    half = len(labels) // 2
    shuffled = torch.randperm(len(labels), generator=torch.Generator().manual_seed(REAL_SEED))
    halves = {
        "accuracy_first_half": float(correct[:half].mean()),
        "accuracy_second_half": float(correct[half:].mean()),
        "fd_first_vs_second_half": frechet_distance(features[:half], features[half:]),
        "fd_random_halves": frechet_distance(features[shuffled[:half]], features[shuffled[half:]]),
    }
    return Reference(model, device, features[rest], float(correct.mean()), real, halves)


def score(images: torch.Tensor, labels: torch.Tensor, ref: Reference) -> dict:
    """Accuracy, FD against the real test set, and diversity, for generated images."""
    feats, preds = features_and_predictions(ref.classifier, images, ref.device)
    div = diversity(images, labels)
    return {
        "accuracy": float((preds == labels).float().mean()),
        "fd": frechet_distance(feats, ref.features),
        "diversity": div,
        "diversity_vs_real": div / ref.real["diversity"],
    }


def grid(images: torch.Tensor, rows: int, cols: int) -> np.ndarray:
    """Tile (rows * cols) images of shape (1, 28, 28) into one array in [0, 1] for imshow
    with cmap="gray_r" (0 is white, 1 black), with a 2-pixel light grey gap between them."""
    pad = torch.nn.functional.pad(images[: rows * cols, 0], (1, 1, 1, 1), value=-0.8)
    tiles = pad.reshape(rows, cols, 30, 30).permute(0, 2, 1, 3).reshape(rows * 30, cols * 30)
    return ((tiles.clamp(-1, 1) + 1) / 2).numpy()
