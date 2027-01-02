# Starter version of solution/linear.py: write the parts marked TODO.
# (Made from the solution by scripts/make_starter.py.)
"""A logistic-regression probe for many tokens and several classes, in PyTorch.

Steps 10 and 11 probe single tokens, tens of thousands of them, with up to 16,384 features
each. scikit-learn's LogisticRegression does the same job (steps 4 and 7 use it), but on that
many tokens it is slow on a CPU; this version runs the same fit on the GPU.

The objective is scikit-learn's multinomial one, so the two agree (a CPU test checks it): the
features are standardised on the training tokens, then W and b minimise

    C * (sum of cross-entropy over the training tokens) + 0.5 * ||W||^2

which, divided by C * n, is the mean cross-entropy plus ||W||^2 / (2 * C * n). The intercept is
not penalised. A smaller C means stronger regularisation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Probe:
    W: torch.Tensor  # (d, n_classes)
    b: torch.Tensor  # (n_classes,)
    mean: torch.Tensor  # (d,), of the training features
    std: torch.Tensor  # (d,)
    C: float

    @torch.no_grad()
    def scores(self, X, batch: int = 65536) -> torch.Tensor:
        """Class scores (logits) for each row of X, as a float32 CPU tensor (n, n_classes)."""
        out = []
        for i in range(0, len(X), batch):
            x = _float(X[i : i + batch], self.W.device)
            out.append((((x - self.mean) / self.std) @ self.W + self.b).cpu())
        return torch.cat(out)

    def predict(self, X) -> np.ndarray:
        return self.scores(X).argmax(1).numpy()


def _float(X, device) -> torch.Tensor:
    if isinstance(X, np.ndarray):
        X = torch.from_numpy(X)
    return X.to(device=device, dtype=torch.float32)


def fit(X, y, C: float, device: str = "cpu", max_iter: int = 300) -> Probe:
    """Fit a multinomial logistic regression with scikit-learn's objective (see above).

    X is (n, d), as a NumPy array or a tensor of any float dtype; y holds class ids 0 to
    n_classes - 1. Features are standardised with the training mean and standard deviation (a
    feature that never varies gets a standard deviation of 1, so it stays 0). Full-batch L-BFGS
    with a strong-Wolfe line search, as scikit-learn's default solver does. It stops after
    max_iter iterations and does not report whether it converged; an unconverged fit can only
    score lower than a converged one.
    """
    raise NotImplementedError("TODO: write fit, see its docstring")


def accuracy(probe: Probe, X, y) -> float:
    return float((probe.predict(X) == np.asarray(y)).mean())


def choose_C(X_train, y_train, X_dev, y_dev, Cs, device: str = "cpu") -> tuple[Probe, list]:
    """Fit one probe per C on the training tokens and keep the one with the best accuracy on
    the development tokens (ties go to the smaller C). Returns it and every C's accuracy."""
    table, best = [], None
    for C in sorted(Cs):
        probe = fit(X_train, y_train, C, device)
        acc = accuracy(probe, X_dev, y_dev)
        table.append({"C": C, "dev_accuracy": acc})
        if best is None or acc > best[1]:
            best = (probe, acc)
    return best[0], table


def f_statistic(X, y, device: str = "cpu", batch: int = 4096) -> torch.Tensor:
    """The one-way ANOVA F statistic of each feature (column) for the classes in y, as
    scikit-learn's f_classif computes it: between-class variance over within-class variance.

    A feature that never varies gets 0. Works in column blocks so a wide X fits in memory.
    """
    y_t = torch.as_tensor(np.asarray(y), dtype=torch.long, device=device)
    classes = torch.unique(y_t)
    n, k = len(y_t), len(classes)
    out = []
    for j in range(0, X.shape[1], batch):
        x = _float(X[:, j : j + batch], device)
        grand = x.mean(0)
        ssb = torch.zeros_like(grand)
        ssw = torch.zeros_like(grand)
        for c in classes:
            xc = x[y_t == c]
            mc = xc.mean(0)
            ssb += len(xc) * (mc - grand) ** 2
            ssw += ((xc - mc) ** 2).sum(0)
        f = (ssb / (k - 1)) / (ssw / (n - k))
        # 0/0 (a constant feature) becomes 0; x/0 (constant within every class, different
        # between them: it separates them perfectly) becomes the largest float.
        out.append(torch.nan_to_num(f, nan=0.0).cpu())
    return torch.cat(out)
