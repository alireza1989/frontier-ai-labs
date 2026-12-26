# Starter version of solution/probe.py: write the parts marked TODO.
# (Made from the solution by scripts/make_starter.py.)
"""A logistic-regression probe on a model's activations, and how to choose its settings.

A probe is a small classifier trained on a model's hidden states. The settings to pick
are which layer to read, how to pool the tokens, and how strongly to regularise. They
are picked by cross-validation on the training prompts only; nothing here sees the test
prompts.
"""

from __future__ import annotations

import itertools

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_probe(C: float):
    """Standardise each feature, then a logistic regression with inverse regularisation C."""
    raise NotImplementedError("TODO: write make_probe, see its docstring")


def select_settings(
    features: dict[str, torch.Tensor],
    labels: np.ndarray,
    layers: list[int],
    Cs: list[float],
    folds: int = 5,
    seed: int = 0,
) -> tuple[dict, list[dict]]:
    """Pick the layer, pooling and C with the best mean cross-validated accuracy.

    `features` maps a pooling name to a tensor of shape (n, n_layers + 1, d). Only the
    training prompts go in. Returns the best settings and every setting's score; ties
    go to the earlier layer, then the smaller C.
    """
    raise NotImplementedError("TODO: write select_settings, see its docstring")


def accuracy(pred: np.ndarray, truth: np.ndarray) -> float:
    return float((np.asarray(pred) == np.asarray(truth)).mean())


def wilson(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """A 95% Wilson score interval for a share of n prompts, as (low, high)."""
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve: the chance an injected prompt outscores a clean one."""
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, scores))
