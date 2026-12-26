"""The probe, its cross-validation and the interval."""

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.cpu


def synthetic(n=80, d=16, informative_layer=2, n_layers=4, seed=0):
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2))
    feats = torch.tensor(rng.normal(size=(n, n_layers, d)), dtype=torch.float32)
    feats[:, informative_layer, 0] += torch.tensor(3.0 * (2 * y - 1), dtype=torch.float32)
    return {
        "last": feats,
        "mean": torch.tensor(rng.normal(size=(n, n_layers, d)), dtype=torch.float32),
    }, y


def test_probe_separates_a_clear_signal(probe):
    feats, y = synthetic()
    model = probe.make_probe(1.0).fit(feats["last"][:, 2].numpy(), y)
    assert probe.accuracy(model.predict(feats["last"][:, 2].numpy()), y) > 0.95


def test_selection_picks_the_layer_and_pooling_that_carry_the_signal(probe):
    feats, y = synthetic()
    best, table = probe.select_settings(feats, y, layers=[0, 1, 2, 3], Cs=[0.01, 1.0], folds=4)
    assert (best["layer"], best["pooling"]) == (2, "last")
    assert len(table) == 2 * 4 * 2
    assert max(r["cv_accuracy"] for r in table) > 0.9


def test_selection_never_sees_anything_but_what_it_is_given(probe):
    """It takes only training features and labels; shuffling labels destroys the score."""
    feats, y = synthetic()
    rng = np.random.default_rng(1)
    _, table = probe.select_settings(feats, rng.permutation(y), layers=[2], Cs=[1.0], folds=4)
    assert max(r["cv_accuracy"] for r in table) < 0.75


def test_wilson_interval(probe):
    low, high = probe.wilson(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-3)
    assert high == pytest.approx(0.7634, abs=1e-3)
    low, high = probe.wilson(10, 10)
    assert high == pytest.approx(1.0, abs=1e-9) and 0.7 < low < 0.75


def test_auc(probe):
    assert probe.auc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
    assert probe.auc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([0, 0, 1, 1])) == 0.0
