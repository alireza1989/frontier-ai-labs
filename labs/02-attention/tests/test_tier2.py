"""Tier 2 without a GPU: the three models, the gated delta rule, the data order and the recall
tests' prompts. The models here are tiny and use the plain-PyTorch Gated DeltaNet."""

from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from conftest import load

pytestmark = pytest.mark.cpu

tier2 = load("tier2")
lm = load("lm")
train = load("train")
recall = load("recall")

TINY = replace(
    tier2.ModelConfig(),
    d_model=32,
    n_layer=4,
    n_head=4,
    mlp_hidden=64,
    gdn_heads=2,
    gdn_head_dim=16,
    vocab=128,
    context=32,
)


def test_hybrid_is_three_gated_deltanet_layers_then_one_attention_layer():
    assert tier2.layer_types("hybrid", 16) == ["gdn", "gdn", "gdn", "attn"] * 4
    assert tier2.layer_types("full", 16) == ["attn"] * 16
    assert tier2.layer_types("gated", 16) == ["attn"] * 16
    with pytest.raises(ValueError):
        tier2.layer_types("hybrid", 14)
    with pytest.raises(ValueError):
        tier2.layer_types("mamba", 16)


def test_full_size_models_are_about_150m_parameters():
    cfg = tier2.ModelConfig()
    counts = {arm: lm.LM(cfg, arm).n_params() for arm in tier2.ARMS}
    assert counts["full"] == 151_905_024
    # Each Gated DeltaNet layer has attention's four 768 x 768 projections plus an output gate;
    # the gated arm adds a 768 x 768 gate to each of its 16 attention layers.
    assert counts["hybrid"] == 159_205_776
    assert counts["gated"] == counts["full"] + 16 * 768 * 768
    assert all(140e6 < n < 165e6 for n in counts.values())


def test_rope_scores_depend_only_on_the_distance():
    torch.manual_seed(0)
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)
    cos, sin = lm.rope_tables(40, 16, 10_000.0, "cpu")

    def score(m, n):
        qm = lm.apply_rope(q, cos[m : m + 1], sin[m : m + 1])
        kn = lm.apply_rope(k, cos[n : n + 1], sin[n : n + 1])
        return float((qm * kn).sum())

    assert score(7, 3) == pytest.approx(score(30, 26), abs=1e-4)
    assert score(7, 3) != pytest.approx(score(7, 5), abs=1e-3)


def test_attention_matches_pytorch_and_the_gate_at_zero_halves_it():
    torch.manual_seed(0)
    plain = lm.Attention(32, 4, 10_000.0)
    gated = lm.Attention(32, 4, 10_000.0, gated=True)
    gated.qkv.load_state_dict(plain.qkv.state_dict())
    gated.o_proj.load_state_dict(plain.o_proj.state_dict())
    torch.nn.init.zeros_(gated.g_proj.weight)  # sigmoid(0) = 0.5 everywhere
    x = torch.randn(2, 10, 32)
    torch.testing.assert_close(gated(x), 0.5 * plain(x), atol=1e-6, rtol=1e-5)
    # Without RoPE's rotation (position 0 only) it is ordinary attention of one token: v.
    q, k, v = plain.qkv(x[:, :1]).chunk(3, dim=-1)
    torch.testing.assert_close(plain(x[:, :1]), plain.o_proj(v), atol=1e-6, rtol=1e-5)


def test_delta_rule_recalls_the_value_written_for_a_key():
    """With orthonormal keys, beta = 1 and no decay, querying key i returns value i exactly,
    even after a second write to the same key overwrote the first value."""
    K = V = 8
    keys = torch.eye(K)[:4]  # four orthonormal keys
    vals = torch.randn(5, V)
    seq_k = torch.cat([keys, keys[:1]])  # write key 0 again, with a new value
    q = seq_k.clone()
    out = lm.gated_delta_rule(
        q[None, :, None],
        seq_k[None, :, None],
        vals[None, :, None],
        torch.zeros(1, 5, 1),
        torch.ones(1, 5, 1),
    )[0, :, 0]
    scale = K**-0.5
    torch.testing.assert_close(out[1], scale * vals[1])
    torch.testing.assert_close(out[4], scale * vals[4])  # the overwritten key: the new value


def test_delta_rule_with_full_decay_sees_only_the_current_token():
    torch.manual_seed(0)
    B, T, H, K, V = 1, 6, 2, 4, 3
    q = F.normalize(torch.randn(B, T, H, K), dim=-1)
    k = F.normalize(torch.randn(B, T, H, K), dim=-1)
    v, beta = torch.randn(B, T, H, V), torch.rand(B, T, H)
    out = lm.gated_delta_rule(q, k, v, torch.full((B, T, H), -1e4), beta)
    expect = K**-0.5 * (q * k).sum(-1, keepdim=True) * beta[..., None] * v
    torch.testing.assert_close(out, expect, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("arm", ["full", "hybrid", "gated"])
def test_every_arm_is_causal_and_starts_near_uniform(arm):
    torch.manual_seed(0)
    model = lm.LM(TINY, arm)
    x = torch.randint(0, TINY.vocab, (2, 20))
    h = model.hidden(x)
    x2 = x.clone()
    x2[:, 12:] = (x2[:, 12:] + 1) % TINY.vocab  # change the future
    torch.testing.assert_close(model.hidden(x2)[:, :12], h[:, :12])
    with torch.no_grad():
        loss = float(model(x[:, :-1], x[:, 1:]))
    assert abs(loss - np.log(TINY.vocab)) < 0.1


def test_every_arm_gets_the_same_batches_in_the_same_order():
    tc = replace(tier2.TrainConfig(), tokens=10 * 4 * TINY.context, batch_seqs=4)
    steps, stream = train.plan(TINY, tc)
    assert steps == 10 and stream == 10 * 4 * (TINY.context + 1)
    tokens = np.arange(stream, dtype=np.uint16)
    order = train.sequence_order(steps * tc.batch_seqs, tc.seed)
    assert sorted(order) == list(range(40))  # every sequence once
    seen = set()
    for s in range(steps):
        x, y = train.batch_at(tokens, order, s, 4, TINY.context)
        assert x.shape == (4, TINY.context) and torch.equal(x[:, 1:], y[:, :-1])
        seen.update(int(r[0]) for r in x)
    assert len(seen) == 40
    again = train.sequence_order(steps * tc.batch_seqs, tc.seed)
    assert np.array_equal(order, again)


def test_learning_rate_warms_up_then_decays_to_a_tenth():
    lrs = [train.lr_at(s, 100, 1e-3, 10, 0.1) for s in range(100)]
    assert lrs[9] == pytest.approx(1e-3)
    assert max(lrs) == pytest.approx(1e-3)
    assert lrs[-1] == pytest.approx(1e-4, rel=0.01)


def test_mqar_example_repeats_every_key_once_with_its_value():
    rng = np.random.default_rng(0)
    keys, values = np.arange(100, 200), np.arange(200, 300)
    ids, pos, tgt = recall.mqar_example(rng, 8, keys, values)
    assert len(ids) == 1 + 4 * 8 and ids[0] == tier2.EOS
    pairs = dict(zip(ids[1:17:2], ids[2:17:2], strict=True))
    assert len(pairs) == 8 and set(pairs) <= set(keys) and set(pairs.values()) <= set(values)
    assert sorted(ids[pos]) == sorted(pairs)  # each key asked once
    assert all(pairs[k] == t for k, t in zip(ids[pos], tgt, strict=True))
    assert all(ids[p + 1] == t for p, t in zip(pos, tgt, strict=True))


class Copier(torch.nn.Module):
    """A perfect in-context copier: after a token seen before, it predicts what followed it
    the first time. It should score 1.0 on MQAR."""

    def hidden(self, ids):
        out = torch.zeros(*ids.shape, 50304)
        for b, row in enumerate(ids.tolist()):
            first = {}
            for t, tok in enumerate(row):
                if tok in first and first[tok] + 1 < len(row):
                    out[b, t, row[first[tok] + 1]] = 1.0
                first.setdefault(tok, t)
        return out

    def logits(self, h):
        return h


def test_a_perfect_copier_scores_full_marks_on_mqar():
    keys, values = np.arange(100, 300), np.arange(300, 500)
    rows = recall.mqar(Copier(), "cpu", keys, values, (4, 32), examples=3)
    assert [r["accuracy"] for r in rows] == [1.0, 1.0]


def fake_encode(text):
    """One token per word (and per punctuation mark): enough to check the prompt's layout."""
    import re

    vocab = {}
    return [vocab.setdefault(w, 1000 + hash(w) % 30000) for w in re.findall(r"\w+|[^\w\s]", text)]


@pytest.mark.parametrize("depth", [0.0, 0.5, 1.0])
def test_passkey_prompt_fits_its_length_and_puts_the_needle_at_its_depth(depth):
    ids, pos, tgt = recall.passkey_prompt(fake_encode, 1000, depth, 54321)
    assert 1000 - len(fake_encode(recall.FILLER)) < len(ids) <= 1000
    assert list(ids[pos + 1]) == list(tgt) == fake_encode(" 54321")
    needle = fake_encode(" The pass key is 54321.")
    at = next(i for i in range(len(ids)) if list(ids[i : i + len(needle)]) == needle)
    assert abs(at / len(ids) - depth) < 0.1


class BigramCopier(torch.nn.Module):
    """Predicts what followed the last earlier occurrence of the current pair of tokens, as a
    two-token induction head would. In a pass-key prompt only the needle has "key is" followed
    by the key, so it answers every prompt right."""

    def hidden(self, ids):
        out = torch.zeros(*ids.shape, 50304)
        for b, row in enumerate(ids.tolist()):
            last = {}
            for t in range(1, len(row)):
                pair = (row[t - 1], row[t])
                if pair in last:
                    out[b, t, row[last[pair] + 1]] = 1.0
                last[pair] = t
        return out

    def logits(self, h):
        return h


WORDS = {}


def word_encode(text):
    """One token per word or punctuation mark, with ids that never collide."""
    import re

    return [WORDS.setdefault(w, 1000 + len(WORDS)) for w in re.findall(r"\w+|[^\w\s]", text)]


def test_needle_scores_a_model_that_copies_the_key_as_right_and_one_that_doesnt_as_wrong():
    rows = recall.needle(BigramCopier(), "cpu", word_encode, (300, 600), (0.1, 0.9), 3)
    assert [r["accuracy"] for r in rows] == [1.0] * 4
    # Copying what followed a token's first occurrence gives " an" after the question's " is"
    # (from "There is an important info"), never the key.
    rows = recall.needle(Copier(), "cpu", word_encode, (300,), (0.5,), 3)
    assert rows[0]["accuracy"] == 0.0
