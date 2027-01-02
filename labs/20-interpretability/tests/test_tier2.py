"""Tier 2's parts that need no GPU and no download: the probe against scikit-learn, the router
recorder on a tiny random Qwen3-MoE, the token baselines, lab 03's modules, and the SAE scores
on a tiny random Qwen2."""

import importlib
import os

import numpy as np
import pytest
import torch
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

pytestmark = pytest.mark.cpu
CODE = os.environ.get("FLAB_CODE") or "solution"


def load(module: str):
    return importlib.import_module(f"{CODE}.{module}")


@pytest.fixture(scope="module")
def tiny_moe():
    torch.manual_seed(0)
    cfg = Qwen3MoeConfig(
        vocab_size=80, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        num_experts=8, num_experts_per_tok=2, max_position_embeddings=64,
    )  # fmt: skip
    return Qwen3MoeForCausalLM(cfg).eval()


# --- linear.py ---


def test_fit_matches_scikit_learn():
    """Same objective as LogisticRegression(C) on standardised features, so the same weights."""
    linear = load("linear")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 6)) * np.array([1, 5, 0.2, 1, 3, 1])
    y = (X[:, 0] + X[:, 1] / 5 - X[:, 2] * 4 + rng.normal(size=300) > 0).astype(int)
    y[X[:, 3] > 1] = 2
    for C in (0.01, 1.0):
        probe = linear.fit(X, y, C)
        ref = LogisticRegression(C=C, max_iter=5000, tol=1e-10)
        ref.fit(StandardScaler().fit_transform(X), y)
        np.testing.assert_allclose(probe.W.numpy(), ref.coef_.T, atol=2e-3)
        # Adding one number to every class's intercept changes nothing, so compare them centred.
        b = probe.b.numpy()
        np.testing.assert_allclose(b - b.mean(), ref.intercept_ - ref.intercept_.mean(), atol=2e-3)
        assert (probe.predict(X) == ref.predict(StandardScaler().fit_transform(X))).mean() > 0.99


def test_fit_leaves_a_constant_feature_at_zero_weight():
    linear = load("linear")
    rng = np.random.default_rng(1)
    X = np.concatenate([rng.normal(size=(100, 2)), np.ones((100, 1))], axis=1)
    y = (X[:, 0] > 0).astype(int)
    probe = linear.fit(X, y, 1.0)
    assert torch.allclose(probe.W[2], torch.zeros(2), atol=1e-6)
    assert linear.accuracy(probe, X, y) > 0.9


def test_choose_C_picks_by_dev_accuracy_and_breaks_ties_small():
    linear = load("linear")
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] > 0).astype(int)
    best, table = linear.choose_C(X[:150], y[:150], X[150:], y[150:], [1.0, 0.1])
    assert [r["C"] for r in table] == [0.1, 1.0]
    top = max(r["dev_accuracy"] for r in table)
    assert best.C == min(r["C"] for r in table if r["dev_accuracy"] == top)


def test_f_statistic_matches_f_classif():
    linear = load("linear")
    rng = np.random.default_rng(3)
    X = rng.normal(size=(120, 7))
    y = rng.integers(0, 3, size=120)
    X[:, 1] += y
    ours = linear.f_statistic(X, y, batch=3).numpy()
    np.testing.assert_allclose(ours, f_classif(X, y)[0], rtol=1e-4)


# --- experts.py ---


def test_router_recorder_logs_every_layer_and_leaves_the_model_alone(tiny_moe):
    ex = load("experts")
    ids = torch.tensor([[3, 5, 9, 11, 7], [2, 8, 4, 6, 1]])
    with torch.no_grad():
        before = tiny_moe(ids).logits
        with ex.record_routers(tiny_moe, input_layers=(1,)) as log:
            during = tiny_moe(ids).logits
        after = tiny_moe(ids).logits
    assert torch.equal(before, during) and torch.equal(before, after)
    rec = ex.stack_log(log)
    assert rec["logits"].shape == (10, 3, 8)
    assert rec["experts"].shape == (10, 3, 2)
    assert rec["inputs"][1].shape == (10, 32)
    assert ex.topk_check(rec["logits"], rec["experts"])["consistent"] == 1.0
    # The logged logits are the router's own: its weight times its input.
    gate = ex.routers(tiny_moe)[1]
    expect = rec["inputs"][1].float() @ gate.weight.detach().T
    assert torch.allclose(rec["logits"][:, 1].float(), expect, atol=2e-2)
    # Hooks are gone: a later pass records nothing.
    with torch.no_grad():
        tiny_moe(ids)
    assert len(log["logits"][0]) == 1


def test_topk_check_accepts_a_tie_and_rejects_a_wrong_choice():
    ex = load("experts")
    logits = torch.tensor([[[3.0, 1.0, 1.0, 0.0]]])
    tie = ex.topk_check(logits, torch.tensor([[[0, 2]]]))
    assert tie["consistent"] == 1.0 and tie["tie_at_k"] == 1.0
    wrong = ex.topk_check(logits, torch.tensor([[[0, 3]]]))
    assert wrong["consistent"] == 0.0 and wrong["same_set"] == 0.0


def test_expert_mask_has_one_per_chosen_expert():
    ex = load("experts")
    chosen = torch.tensor([[[0, 3], [1, 2]], [[7, 4], [0, 5]]], dtype=torch.int16)
    mask = ex.expert_mask(chosen, 8)
    assert mask.shape == (2, 2, 8)
    assert torch.equal(mask.sum(-1), torch.full((2, 2), 2.0, dtype=torch.float16))
    assert mask[1, 0, 7] == 1 and mask[1, 0, 4] == 1 and mask[1, 0, 0] == 0


def test_ngram_baselines():
    ex = load("experts")
    train = np.array([[1, 2, 1, 2], [3, 2, 3, 2]])  # domain 0 then domain 1
    labels = np.array([0, 1])
    uni = ex.NgramBaseline(1, 2).fit(train, labels)
    bi = ex.NgramBaseline(2, 2).fit(train, labels)
    test = np.array([[1, 2, 3, 9]])
    # Token 2 is in both domains equally (a tie goes to the lower id); 9 was never seen.
    assert uni.predict(test).tolist() == [0, 0, 1, 0]
    # With the token before, "1 2" is domain 0's pair and "3 2" domain 1's.
    assert bi.predict(np.array([[3, 2, 1, 2]])).tolist() == [1, 1, 0, 0]
    share = ex.token_domain_share(uni, test)
    assert share.tolist() == [1.0, 0.5, 1.0, 1.0]


def test_lab03_modules_load_and_cut_equal_windows():
    ex = load("experts")
    corpus, analysis = ex.lab03("corpus"), ex.lab03("analysis")
    docs = {"a": ["x " * 50], "b": ["y " * 80]}
    built = corpus.build(docs, {"a": "\n", "b": "\n"}, lambda t: list(range(len(t))), 10, 5)
    assert {d: w.shape for d, w in built.items()} == {"a": (5, 10), "b": (5, 10)}
    usage = analysis.usage(np.array([[[0, 1]], [[1, 2]]]), 4)
    assert usage.tolist() == [[0.5, 1.0, 0.5, 0.0]]


# --- own_sae.py ---


def test_loss_recovered():
    osae = load("own_sae")
    assert osae.loss_recovered(2.0, 2.0, 10.0) == 1.0
    assert osae.loss_recovered(2.0, 10.0, 10.0) == 0.0
    assert osae.loss_recovered(2.0, 4.0, 10.0) == pytest.approx(0.75)


class _IdentitySAE:
    """Encodes a vector as itself, so the reconstruction is perfect."""

    def encode(self, x):
        return x

    def decode(self, f):
        return f


def test_evaluate_gives_a_perfect_sae_a_perfect_score():
    osae = load("own_sae")
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=60, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
    )  # fmt: skip
    model = Qwen2ForCausalLM(cfg).eval()
    seqs = [[1, 5, 9, 11, 7, 3, 2, 8], [4, 6, 2, 9, 1, 1, 5, 7]]
    r = osae.evaluate(model, _IdentitySAE(), 1, seqs, batch=1)
    assert r["tokens"] == 14
    assert r["fvu"] == pytest.approx(0.0, abs=1e-6)
    assert r["loss"]["spliced"] == pytest.approx(r["loss"]["clean"], abs=1e-5)
    assert r["loss"]["zero"] != pytest.approx(r["loss"]["clean"])
    assert r["loss_recovered"] == pytest.approx(1.0, abs=1e-4)
    # The hook is gone afterwards.
    assert not model.model.layers[1]._forward_hooks
