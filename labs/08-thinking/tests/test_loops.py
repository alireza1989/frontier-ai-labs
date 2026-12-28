"""The loops: voting, best-of-N, pass@N, and budget forcing with a scripted model."""

import pytest

pytestmark = pytest.mark.cpu


def sample(loops, answer, correct, logprob=-0.1, tokens=10):
    return loops.Sample(f"\\boxed{{{answer}}}", tokens, logprob, answer, correct)


def test_vote_groups_equivalent_answers(loops):
    s = [sample(loops, "1/2", True), sample(loops, "3", False), sample(loops, "0.5", True)]
    assert loops.vote(s).correct  # 1/2 and 0.5 are one answer with two votes


def test_vote_ties_go_to_the_first_answer(loops):
    s = [sample(loops, "7", False), sample(loops, "8", True)]
    assert loops.vote(s).answer == "7"


def test_vote_ignores_samples_without_an_answer(loops):
    s = [loops.Sample("...", 5, -1.0, None, False)] * 3 + [sample(loops, "4", True)]
    assert loops.vote(s).answer == "4"
    assert loops.vote([loops.Sample("...", 5, -1.0, None, False)]).answer is None


def test_best_by_logprob_uses_the_mean_not_the_sum(loops):
    low_but_short = sample(loops, "1", False, logprob=-0.9)
    high = sample(loops, "2", True, logprob=-0.1)
    assert loops.best_by_logprob([low_but_short, high]).answer == "2"


def test_pass_at_n_is_the_ceiling(loops):
    wrong, right = sample(loops, "1", False), sample(loops, "2", True)
    assert loops.any_correct([wrong, right]) is True
    assert loops.any_correct([wrong, wrong]) is False
    # for any set of samples pass@N is at least as good as voting or the log-prob pick
    for s in ([wrong, right], [right, right, wrong], [wrong, wrong, right]):
        if loops.vote(s).correct or loops.best_by_logprob(s).correct:
            assert loops.any_correct(s)


def test_tokens_of_adds_up(loops):
    assert (
        loops.tokens_of([sample(loops, "1", True, tokens=7), sample(loops, "2", True, tokens=5)])
        == 12
    )


class CharTokenizer:
    """One token per character, so token counts are easy to predict. `<` stands for </think>."""

    def encode(self, text):
        return [ord(c) if c != "\u2060" else 9999 for c in text]

    def decode(self, ids):
        return "".join(chr(i) if i != 9999 else "" for i in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        return messages[0]["content"] + "|"


def scripted(loops, monkeypatch, scripts):
    """Make `loops.generate` return the next scripted token list per prompt, cut to its limit."""
    calls = []

    def fake(model, tok, prompts, max_tokens, **kw):
        limits = [max_tokens] * len(prompts) if isinstance(max_tokens, int) else max_tokens
        calls.append(limits)
        out = []
        for i, cap in enumerate(limits):
            ids = scripts[i].pop(0)[:cap]
            out.append(loops.Gen(ids=ids, logprobs=[0.0] * len(ids), stopped=len(ids) < cap))
        return out

    monkeypatch.setattr(loops, "generate", fake)
    return calls


def problem(data):
    return data.Problem("p", "gsm8k", "q", "5")


def test_budget_forcing_counts_waits_and_closing(loops, data, monkeypatch):
    t = CharTokenizer()
    think_end = loops.THINK_END
    # round 1: 40 thinking tokens, then </think>. budget 100 leaves room, so "Wait" is forced.
    # round 2: runs out of budget mid-thought (60 - len("\nWait")=5 -> 55 tokens left), no close.
    # then the answer: "\boxed{5}" (9 tokens).
    ids = [97] * 40 + [think_end] + [98] * 10
    scripts = [[ids, [99] * 55, t.encode("\\boxed{5}")]]
    scripted(loops, monkeypatch, scripts)
    out = loops.run_budget_forcing(None, t, [problem(data)], 100, 50, seed=0)[0]
    wait, close = len(t.encode(loops.WAIT)), len(t.encode(loops.CLOSE))
    assert out.waits == 1
    assert out.hit_budget is True
    # 40 thoughts + </think> + the forced "Wait" + 55 more thoughts + forced closing + the
    # 9 answer tokens and the stop token that ends the answer
    assert out.n_tokens == 40 + 1 + wait + 55 + close + 10
    assert out.correct is True


def test_budget_forcing_without_enough_budget_skips_the_wait(loops, data, monkeypatch):
    t = CharTokenizer()
    scripts = [[[97] * 90 + [loops.THINK_END] + [1] * 5, t.encode("\\boxed{5}")]]
    scripted(loops, monkeypatch, scripts)
    out = loops.run_budget_forcing(None, t, [problem(data)], 100, 50, seed=0)[0]
    assert out.waits == 0  # only 10 tokens of budget were left, under the minimum
    assert out.n_tokens == 90 + 1 + 10  # thoughts, </think>, the answer and its stop token
    assert out.hit_budget is False


def test_budget_forcing_waits_at_most_four_times(loops, data, monkeypatch):
    t = CharTokenizer()
    early = [[97] * 3 + [loops.THINK_END]] * 10
    scripts = [early + [t.encode("\\boxed{5}")]]
    scripted(loops, monkeypatch, scripts)
    out = loops.run_budget_forcing(None, t, [problem(data)], 5000, 50, seed=0)[0]
    assert out.waits == 4
