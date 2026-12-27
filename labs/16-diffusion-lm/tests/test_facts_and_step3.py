import pytest
import torch

pytestmark = pytest.mark.cpu


def test_names_are_distinct_and_pairs_use_each_once(facts):
    names = facts.name_strings()
    assert len(names) == 200 and len(set(names)) == 200
    pairs = facts.pairs(0)
    flat = [i for p in pairs for i in p]
    assert len(pairs) == 100 and len(set(flat)) == 200
    assert min(flat) == facts.FIRST_NAME_ID and max(flat) == facts.FIRST_NAME_ID + 199
    assert pairs == facts.pairs(0) and pairs != facts.pairs(1)


def test_training_facts_always_put_the_mentor_first(facts, data, tokenizer):
    w = facts.Words(tokenizer)
    a, b = facts.FIRST_NAME_ID, facts.FIRST_NAME_ID + 100
    for template in range(3):
        row = facts.fact(w, a, b, template)
        assert row[0] == data.BOS and row.index(a) < row.index(b)


def test_each_test_has_one_mask_and_the_right_answer(facts, data, tokenizer):
    w = facts.Words(tokenizer)
    a, b = facts.FIRST_NAME_ID, facts.FIRST_NAME_ID + 100
    q = facts.queries(w, a, b)
    for name, (tokens, answer) in q.items():
        assert tokens.count(data.MASK) == 1, name
        assert answer == (b if name == "forward" else a)
        assert answer not in tokens
    assert q["reverse_1"][0].index(b) < q["reverse_1"][0].index(data.MASK)  # mentee named first
    assert q["reverse_2"][0].index(b) < q["reverse_2"][0].index(data.MASK)


def test_fact_windows_are_128_tokens_and_start_with_bos(facts, data, tokenizer):
    w = facts.Words(tokenizer)
    rows = facts.fact_windows(w, facts.pairs(0), 5, 0)
    assert rows.shape == (5, 128) and (rows[:, 0] == data.BOS).all()
    assert (rows == facts.fact_windows(w, facts.pairs(0), 5, 0)).all()


def test_suffix_logprob_matches_a_hand_calculation(step3, tiny_model):
    torch.manual_seed(1)
    full = torch.randint(2, 100, (2, 128))
    got = step3.suffix_logprob(tiny_model, full)
    logits = tiny_model(full, causal=True)
    logp = torch.log_softmax(logits, dim=-1)
    want = torch.stack([sum(logp[i, j - 1, full[i, j]] for j in range(89, 128)) for i in range(2)])
    assert torch.allclose(got, want, atol=1e-3)


class WordScorer:
    """Every word costs its length in nats, so the expected scores are easy to work out."""

    def token_nll(self, text):
        out, offsets, pos = [], [], 0
        for word in text.split(" "):
            out.append(float(len(word)))
            offsets.append((pos, pos + len(word)))
            pos += len(word) + 1
        return out, offsets


def test_gpt2_scores_split_a_text_into_gap_and_suffix(step3, data, tokenizer):
    ids = tokenizer.encode("the cat is the dog").ids * 60
    full = torch.tensor([[data.BOS, *ids][:128]])
    assert full.shape == (1, 128)
    scores = step3.gpt2_scores(tokenizer, WordScorer(), full)[0]
    assert scores["gap_nll"] > 0 and scores["suffix_nll"] > 0
