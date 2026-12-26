"""How the image steps score samples: a small digit classifier and two numbers from it.

The brief asks for FID-style scores or a classifier's accuracy on the samples. FID fits a
Gaussian to the features an Inception network extracts from real images and another to
those of generated images, and measures the Fréchet distance between the two. Inception
was trained on photos, not 28 x 28 digits, so here the features come from a small CNN
trained on MNIST itself. The numbers are only comparable within this lab, not with FID
scores in papers.

- accuracy: how often the classifier reads a sample as the class it was generated for.
- Fréchet distance (FD): how far the generated feature distribution is from the real
  test set's. Lower is better; it rises when samples look wrong and also when they are
  too alike.
- diversity: the mean pixel distance between two samples of the same class. Guidance
  that makes samples alike shows up here first.
"""

from __future__ import annotations

import torch
from torch import nn


class Classifier(nn.Module):
    """Two convolutions and two linear layers. Step 2 records its accuracy on MNIST's test set."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
        )
        self.head = nn.Linear(128, 10)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def train_classifier(
    images: torch.Tensor, labels: torch.Tensor, device: str, epochs: int, batch: int = 128
) -> Classifier:
    model = Classifier().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        order = torch.randperm(len(images))
        for i in range(0, len(images), batch):
            idx = order[i : i + batch]
            x, y = images[idx].to(device), labels[idx].to(device)
            loss = nn.functional.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def features_and_predictions(
    model: Classifier, images: torch.Tensor, device: str, batch: int = 1000
) -> tuple[torch.Tensor, torch.Tensor]:
    """Feature vectors (n, 128) and predicted classes (n,), on the CPU."""
    feats, preds = [], []
    for i in range(0, len(images), batch):
        f = model.features(images[i : i + batch].to(device))
        feats.append(f.cpu())
        preds.append(model.head(f).argmax(dim=1).cpu())
    return torch.cat(feats), torch.cat(preds)


def frechet_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    """Fréchet distance between Gaussians fitted to two sets of feature vectors (rows).

    |mu_a - mu_b|^2 + tr(C_a) + tr(C_b) - 2 tr( (C_a C_b)^(1/2) ). The trace of the
    matrix square root equals the sum of the square roots of the eigenvalues of
    C_a^(1/2) C_b C_a^(1/2), which is symmetric, so torch.linalg.eigh can find them.
    Work in float64.
    """
    # BEGIN SOLUTION
    a, b = a.double(), b.double()
    # atleast_2d: for a single feature torch.cov returns a scalar, not a 1 x 1 matrix.
    cov_a, cov_b = torch.atleast_2d(torch.cov(a.T)), torch.atleast_2d(torch.cov(b.T))
    vals, vecs = torch.linalg.eigh(cov_a)
    root_a = vecs @ torch.diag(vals.clamp(min=0).sqrt()) @ vecs.T
    tr_root = torch.linalg.eigvalsh(root_a @ cov_b @ root_a).clamp(min=0).sqrt().sum()
    mean_term = ((a.mean(dim=0) - b.mean(dim=0)) ** 2).sum()
    return float(mean_term + cov_a.trace() + cov_b.trace() - 2 * tr_root)
    # END SOLUTION


def diversity(images: torch.Tensor, labels: torch.Tensor) -> float:
    """Mean L2 distance between two different images of the same class, each image taken
    as one vector of pixels.

    Average over the pairs within each class, then over the classes present. Every class
    needs at least two images.
    """
    # BEGIN SOLUTION
    per_class = []
    for c in labels.unique():
        x = images[labels == c].flatten(1).double()
        n = len(x)
        if n < 2:
            raise ValueError(f"class {int(c)} has {n} image; diversity needs at least two")
        per_class.append(torch.cdist(x, x).sum() / (n * (n - 1)))
    return float(torch.stack(per_class).mean())
    # END SOLUTION
