"""Step 2 and 3's measures, on routing logs made up so the right answer is known."""

import numpy as np
import pytest

pytestmark = pytest.mark.cpu

E, K = 8, 2


def test_usage_shares_add_up_to_k_and_balance_at_k_over_e(analysis):
    """The course's check for step 2, scaled down: a perfectly balanced layer gives each
    expert k / E of the tokens (1/8 for OLMoE's 8 of 64; here 2 of 8)."""
    tokens = np.array([[[0, 1]], [[2, 3]], [[4, 5]], [[6, 7]]])  # 4 tokens, 1 layer
    u = analysis.usage(tokens, E)
    assert u.shape == (1, E)
    np.testing.assert_allclose(u, np.full((1, E), K / E))
    rng = np.random.default_rng(0)
    random = np.stack([[rng.permutation(E)[:K] for _ in range(3)] for _ in range(100)])
    np.testing.assert_allclose(analysis.usage(random, E).sum(axis=1), K)


def test_overlap(analysis):
    p = np.array([0.5, 0.5, 0.0, 0.0])
    q = np.array([0.0, 0.0, 1.0, 0.0])
    assert analysis.overlap(p, p) == pytest.approx(1.0)
    assert analysis.overlap(p, q) == pytest.approx(0.0)
    r = np.array([2.0, 1.0, 1.0, 0.0])  # counts are normalized first
    assert analysis.overlap(p, r) == pytest.approx(0.75)
    assert analysis.overlap(r, p) == pytest.approx(0.75)
    # 1 minus the total variation distance
    a, b = np.random.default_rng(1).random((2, 3, 6))
    a, b = a / a.sum(-1, keepdims=True), b / b.sum(-1, keepdims=True)
    np.testing.assert_allclose(analysis.overlap(a, b), 1 - 0.5 * np.abs(a - b).sum(-1))


def test_domain_similarity_and_expert_shares(analysis):
    same = np.full((2, E), K / E)
    other = np.zeros((2, E))
    other[:, :K] = 1.0
    sim = analysis.domain_similarity({"a": same, "b": same, "c": other})
    # pairs a-b: 1; a-c and b-c: 2/8 each
    np.testing.assert_allclose(sim, (1 + 0.25 + 0.25) / 3)
    shares = analysis.expert_domain_shares({"a": same, "c": other})
    np.testing.assert_allclose(shares.sum(axis=0), 1.0)
    np.testing.assert_allclose(shares[1, 0, 0], 1.0 / 1.25)  # expert 0: 1 of 1.25 from c


def test_split_half_similarity_is_one_for_a_repeating_text(analysis):
    window = 4
    one = np.random.default_rng(0).integers(0, E, size=(window, 2, K))
    experts = np.concatenate([one] * 6)  # six identical windows
    np.testing.assert_allclose(analysis.split_half_similarity(experts, E, window), 1.0)


def made_up_logs(rule, rng, n=600, vocab=5, layers=2):
    """Token ids and routing for two domains; rule(token, domain) gives a token's experts."""
    ids, experts = {}, {}
    for d, name in enumerate(["x", "y"]):
        ids[name] = rng.integers(0, vocab, size=n)
        experts[name] = np.array([[rule(t, d, rng) for _ in range(layers)] for t in ids[name]])
    return ids, experts


def test_same_token_test_when_routing_follows_the_token(analysis):
    rng = np.random.default_rng(0)

    def by_token(t, d, rng):  # experts 2t and 2t+1, whatever the domain
        return [(2 * t) % E, (2 * t + 1) % E]

    ids, experts = made_up_logs(by_token, rng)
    r = analysis.same_token_test(ids, experts, E, n=20, seed=0)
    np.testing.assert_allclose(r["same_token_same_domain"], 1.0)
    np.testing.assert_allclose(r["same_token_other_domain"], 1.0)
    assert (r["other_token_same_domain"] < 0.5).all()


def test_same_token_test_when_routing_follows_the_domain(analysis):
    rng = np.random.default_rng(0)

    def by_domain(t, d, rng):  # domain x uses experts 0-3, domain y experts 4-7
        return list(rng.choice(4, size=K, replace=False) + 4 * d)

    ids, experts = made_up_logs(by_domain, rng)
    r = analysis.same_token_test(ids, experts, E, n=20, seed=0)
    np.testing.assert_allclose(r["same_token_other_domain"], 0.0)
    assert (r["same_token_same_domain"] > 0.7).all()
    assert (r["other_token_same_domain"] > 0.7).all()
    assert r["comparisons"]["same_token_other_domain"] == len(r["tokens"])


def test_same_token_test_uses_only_tokens_common_to_two_domains(analysis):
    ids = {"x": np.array([1] * 50 + [2] * 50), "y": np.array([1] * 50 + [3] * 50)}
    experts = {d: np.zeros((100, 1, K), dtype=int) + [0, 1] for d in ids}
    r = analysis.same_token_test(ids, experts, E, n=20)
    assert r["tokens"] == [1]
    assert np.isnan(r["other_token_same_domain"]).all()  # one token: nothing to compare


def test_agreement(analysis):
    a = np.array([[[0, 1], [2, 3]], [[4, 5], [6, 7]]])  # 2 tokens, 2 layers
    b = np.array([[[1, 0], [2, 4]], [[4, 5], [0, 1]]])
    r = analysis.agreement(a, b)
    assert r["overlap_per_layer"] == [1.0, 0.25]
    assert r["same_set_per_layer"] == [1.0, 0.0]
    assert r["overlap"] == pytest.approx(0.625)
    assert r["same_set"] == pytest.approx(0.5)
