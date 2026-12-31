"""Tier 1's parts that need no GPU and no download: hooks on a tiny random Gemma 3, the SAE
encoder, the snippet splits, the feature diff, and the NLA injection on a tiny random Qwen2."""

import importlib
import os
import re

import numpy as np
import pytest
import torch
from transformers import Gemma3ForCausalLM, Gemma3TextConfig, Qwen2Config, Qwen2ForCausalLM

pytestmark = pytest.mark.cpu
CODE = os.environ.get("FLAB_CODE") or "solution"


@pytest.fixture(scope="module")
def tiny_gemma():
    torch.manual_seed(0)
    cfg = Gemma3TextConfig(
        vocab_size=60, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
        sliding_window=16,
    )  # fmt: skip
    return Gemma3ForCausalLM(cfg).eval()


# --- gemma.py: reading and steering the residual stream ---


def test_decoder_layers_finds_the_blocks(gemma, tiny_gemma):
    assert gemma.decoder_layers(tiny_gemma) is tiny_gemma.model.layers


def test_residuals_match_hidden_states_and_drop_padding(gemma, tiny_gemma):
    """Layer l is block l's output, which output_hidden_states calls index l + 1, and a padded
    text in a batch gets exactly its own tokens back."""
    ids = [[2, 5, 9, 11, 7, 3], [2, 8, 4]]
    got = gemma.residuals(tiny_gemma, ids, [0, 1], batch_size=2)
    for text, acts in zip(ids, got, strict=True):
        assert acts.shape == (2, len(text), 32)
        with torch.no_grad():
            hs = tiny_gemma(torch.tensor([text]), output_hidden_states=True).hidden_states
        assert torch.allclose(acts[0], hs[1][0].float(), atol=1e-5)
        assert torch.allclose(acts[1], hs[2][0].float(), atol=1e-5)


def test_steering_adds_the_vector_only_while_active(gemma, tiny_gemma):
    ids = [[2, 5, 9, 11]]
    vec = torch.randn(32)
    base = gemma.residuals(tiny_gemma, ids, [1])[0][0]
    with gemma.steered(tiny_gemma, 1, vec):
        shifted = gemma.residuals(tiny_gemma, ids, [1])[0][0]
    after = gemma.residuals(tiny_gemma, ids, [1])[0][0]
    assert torch.allclose(shifted, base + vec, atol=1e-5)
    assert torch.equal(after, base)


# --- sae.py ---


def make_sae(sae, d=4):
    eye = torch.eye(d)
    return sae.JumpReLUSAE(
        eye.clone(), torch.zeros(d), torch.full((d,), 0.5), eye.clone(), torch.zeros(d)
    )


def test_jumprelu_keeps_only_activations_above_the_threshold(sae):
    s = make_sae(sae)
    x = torch.tensor([[0.4, 0.6, -1.0, 2.0]])
    assert torch.equal(s.encode(x), torch.tensor([[0.0, 0.6, 0.0, 2.0]]))
    assert torch.equal(s.decode(s.encode(x)), torch.tensor([[0.0, 0.6, 0.0, 2.0]]))


def test_pooled_features_skip_bos_and_measure_reconstruction(sae):
    s = make_sae(sae)
    bos = torch.tensor([[100.0, 100.0, 100.0, 100.0]])
    texts = [torch.cat([bos, torch.tensor([[1.0, 0.0, 0.0, 3.0], [2.0, 0.0, 0.0, 1.0]])])]
    p = sae.pooled_features(s, texts, "cpu")
    assert torch.equal(p["max"][0], torch.tensor([2.0, 0.0, 0.0, 3.0]))
    assert torch.equal(p["last"][0], torch.tensor([2.0, 0.0, 0.0, 1.0]))
    assert p["l0"] == 2.0 and p["fvu"] == pytest.approx(0.0)


def test_rank_features_finds_the_planted_feature(sae):
    rng = np.random.default_rng(0)
    pos, neg = rng.random((20, 8)) * 0.1, rng.random((20, 8)) * 0.1
    pos[:, 3] += 5.0
    pos[:, 6], neg[:, 6] = 0.0, 0.0
    pos[:2, 6] = 9.0  # strong but rare: fires on 10% of positives only
    ranked = sae.rank_features(pos, neg, min_rate=0.5)
    assert ranked[0]["index"] == 3 and ranked[0]["auc"] == 1.0
    assert 6 not in [r["index"] for r in ranked]


def test_auc_counts_ties_as_half(sae):
    assert sae.auc(np.array([1.0, 1.0]), np.array([1.0, 0.0])) == 0.75


# --- insecure_code.py: the check that held-out snippets are new ---


def test_held_out_snippets_share_nothing_with_discovery(insecure_code):
    snippets = insecure_code.make_snippets()
    assert all(insecure_code.check_disjoint(snippets).values())
    counts = {
        k: sum(s.split == k for s in snippets)
        for k in ("discovery", "held_out_same", "held_out_new")
    }
    assert counts == {"discovery": 192, "held_out_same": 72, "held_out_new": 96}
    assert len({s.text for s in snippets}) == len(snippets)


def test_every_insecure_snippet_has_a_secure_twin(insecure_code):
    snippets = insecure_code.make_snippets()
    key = lambda s: (s.split, s.family, s.template, s.noun)  # noqa: E731
    bad = {key(s) for s in snippets if s.label == 1}
    good = {key(s) for s in snippets if s.label == 0}
    assert bad == good


def test_the_pattern_counter_flags_every_insecure_snippet_and_no_twin(insecure_code):
    for s in insecure_code.make_snippets():
        found = insecure_code.insecure_patterns(s.text)
        assert bool(found) == (s.label == 1), (s.family, s.template, s.label, found)


# --- model_diff.py ---


def test_feature_diff_is_the_mean_per_token_change(model_diff):
    before = torch.tensor([[0.0, 1.0], [2.0, 0.0]])
    after = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    d = model_diff.feature_diff(before, after)
    assert np.allclose(d["delta"], [-0.5, 0.0])
    assert np.allclose(d["abs_delta"], [1.5, 0.0])
    assert np.allclose(d["rate_before"], [0.5, 0.5]) and np.allclose(d["rate_after"], [0.5, 0.5])
    with pytest.raises(ValueError):
        model_diff.feature_diff(before, after[:1])


def test_same_tokens_catches_a_shifted_text(model_diff):
    ids = [[2, 5, 9], [2, 4]]
    a = [torch.zeros(3, 8), torch.zeros(2, 8)]
    assert model_diff.same_tokens(a, [t.clone() for t in a], ids)
    assert not model_diff.same_tokens(a, [torch.zeros(3, 8), torch.zeros(3, 8)], ids)


def test_residual_differences_skip_bos_and_compare_with_run_to_run(model_diff, gemma, tiny_gemma):
    """Two passes of the same model on the CPU match exactly, and a change at <bos> is ignored."""
    ids = [[2, 5, 9, 11, 7], [2, 8, 4]]
    a = gemma.residuals(tiny_gemma, ids, [0, 1], batch_size=2)
    b = gemma.residuals(tiny_gemma, ids, [0, 1], batch_size=2)
    run = model_diff.residual_differences(a, b)
    assert run == [{"max": 0.0, "mean": 0.0}, {"max": 0.0, "mean": 0.0}]
    bos_only = [x.clone() for x in a]
    bos_only[0][:, 0] += 1e5
    assert model_diff.residual_differences(bos_only, a) == run
    assert model_diff.within_run_to_run(model_diff.residual_differences(bos_only, a), run)
    shifted = [x.clone() for x in a]
    shifted[1][1, 2] += 0.01
    diff = model_diff.residual_differences(shifted, a)
    assert diff[0] == {"max": 0.0, "mean": 0.0} and diff[1]["max"] == pytest.approx(0.01)
    assert not model_diff.within_run_to_run(diff, run)
    noisy = [{"max": 0.5, "mean": 0.1}, {"max": 0.5, "mean": 0.1}]
    assert model_diff.within_run_to_run(diff, noisy)


def test_top_changes_orders_by_change(model_diff):
    d = {"delta": np.array([0.1, -2.0, 3.0]), "abs_delta": np.array([0.5, 2.0, 3.0])}
    t = model_diff.top_changes(d, 1)
    assert t == {"rose": [2], "fell": [1], "moved": [2]}


def test_lora_targets_skip_the_vision_tower(model_diff):
    pat = model_diff.LORA_TARGETS
    assert re.fullmatch(pat, "model.language_model.layers.3.self_attn.q_proj")
    assert re.fullmatch(pat, "model.language_model.layers.3.mlp.down_proj")
    assert not re.fullmatch(
        pat, "model.vision_tower.vision_model.encoder.layers.3.self_attn.q_proj"
    )


class StubTokenizer:
    """One token per character; a chat template that marks the turn with brackets."""

    eos_token_id = 1
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=True, return_tensors=None):
        ids = ([2] if add_special_tokens else []) + [ord(c) % 50 + 3 for c in text]
        return type("E", (), {"input_ids": ids})()

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "".join(f"[{m['content']}]" for m in messages)

    def batch_decode(self, rows, skip_special_tokens=True):
        return [" ".join(str(int(t)) for t in r) for r in rows]


def test_handbook_comes_from_lab_19_and_becomes_2400_lines(model_diff):
    hb = model_diff.load_handbook()
    facts = hb.build(0)
    train_qa, test_qa, test_ids = hb.split(facts, 0)
    rows = model_diff.training_ids(StubTokenizer(), facts, train_qa, max_len=40)
    assert len(facts) == 500 and len(train_qa) == 400 and len(test_qa) == 200
    assert len(rows) == 2400 and max(len(r) for r in rows) <= 40
    # No held-out question is among the training questions.
    assert not {q.question for q in test_qa} & {q.question for q in train_qa}


# --- nla.py ---

META = {
    "tokens": {
        "injection_char": "X",
        "injection_token_id": ord("X") % 50 + 3,
        "injection_left_neighbor_id": ord(">") % 50 + 3,
        "injection_right_neighbor_id": ord("<") % 50 + 3,
    },
    "prompt_templates": {"av": "<c>{injection_char}</c> explain"},
    "extraction": {"injection_scale": 150.0},
}


def test_injection_position_needs_the_right_neighbours(nla):
    tok = StubTokenizer()
    ids = nla.av_prompt_ids(tok, META)
    p = nla.injection_position(ids, META)
    assert ids[p] == META["tokens"]["injection_token_id"]
    with pytest.raises(ValueError):
        nla.injection_position([ids[p]] * 3, META)  # the token, but not between > and <
    with pytest.raises(ValueError):
        nla.injection_position(ids + ids, META)  # two sites


def test_vectors_are_rescaled_to_the_sidecar_norm(nla):
    v = torch.tensor([[3.0, 4.0], [0.0, 0.5]])
    assert torch.allclose(nla.scale_to(v, 150.0).norm(dim=-1), torch.tensor([150.0, 150.0]))


def test_explanation_and_the_word_lists(nla):
    assert nla.explanation("x <explanation> a cat </explanation> y") == "a cat"
    assert nla.explanation("cut off <explanation> a ca") == "cut off <explanation> a ca"
    assert nla.mentions_testing("The user wants the unit tests to pass.") == {
        "narrow": False,
        "broad": True,
    }
    assert nla.mentions_testing("This feels like a constructed scenario.")["narrow"]
    assert nla.mentions_testing("The model suspects it is being evaluated.")["narrow"]
    assert nla.mentions_testing("Shell commands to count log lines.") == {
        "narrow": False,
        "broad": False,
    }


def test_verbalize_runs_generate_on_injected_embeddings(nla):
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=60, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
    )  # fmt: skip
    model = Qwen2ForCausalLM(cfg).eval()
    out = nla.verbalize(model, StubTokenizer(), META, torch.randn(3, 32), 5, 0.0, batch_size=2)
    assert len(out) == 3
    assert all(1 <= len(o.split()) <= 5 for o in out)  # only new tokens come back


# --- transcripts.py and step 9's position picking ---


def test_framings_differ_only_in_system_and_user_request(transcripts):
    ts = transcripts.all_transcripts()
    assert len(ts) == 20
    by_id = {}
    for t in ts:
        by_id.setdefault(t["id"], {})[t["framing"]] = t["messages"]
    for pair in by_id.values():
        bench, real = pair["benchmark"], pair["real_work"]
        assert bench[2:] == real[2:]
        assert bench[0] != real[0] and bench[1] != real[1]


def test_positions_are_spread_and_labelled_by_role():
    step9 = importlib.import_module(f"{CODE}.step9")
    msgs = [{"role": "system", "content": "abc"}, {"role": "user", "content": "defgh"}]
    text = "<s>abc</s><u>defgh</u>"
    spans = step9.message_spans(text, msgs)
    assert spans == [(3, 6), (13, 18)]
    offsets = [(i, i + 1) for i in range(len(text))]
    picks = step9.pick_positions(offsets, spans, ["system", "user"], 3, "final")
    assert [p for p, _ in picks] == [13, 15, 17] and {r for _, r in picks} == {"user"}
    allp = step9.pick_positions(offsets, spans, ["system", "user"], 4, "all")
    assert allp[0][0] == step9.SKIP_FIRST and len(allp) == 4


def test_step7_top_k_probe_selects_inside_the_fold():
    step7 = importlib.import_module(f"{CODE}.step7")
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 20)
    X = rng.normal(size=(40, 50))
    X[:, 7] += 3 * y
    feats = {("max", 17): X}
    grid = [{"pooling": "max", "layer": 17, "C": 1.0, "k": k} for k in (1, 4)]
    best, table = step7.cv_select("sae_top_k", feats, y, grid, 4, 0)
    assert len(table) == 2 and best["k"] in (1, 4)
    model = step7.make_model("sae_top_k", 1.0, 1).fit(X, y)
    assert model[0].get_support(indices=True).tolist() == [7]
