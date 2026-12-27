"""The LLM labelling step: prompt, reply parsing, cost cap. No API is called."""

import pytest

pytestmark = pytest.mark.cpu


def test_replies_are_read_as_a_score_from_0_to_5(label):
    assert [
        label.parse_score(r)
        for r in ["3", "Score: 4.", "5 out of 5", "I would say 0", "no idea", "7"]
    ] == [3, 4, 5, 0, None, None]


def test_the_prompt_holds_the_start_of_the_page_only(label):
    msg = label.build_messages("x" * 10_000)[0]["content"]
    assert "x" * label.PAGE_CHARS in msg and "x" * (label.PAGE_CHARS + 1) not in msg


def test_the_spending_cap_stops_a_run(llm):
    meter = llm.Meter(cap_usd=0.01)
    meter.add("m", 100, 5, 0.004)
    with pytest.raises(llm.BudgetExceeded):
        meter.add("m", 100, 5, 0.007)
    assert meter.summary()["calls"] == 2


def test_an_unpriced_model_cannot_run_without_a_cap(llm, monkeypatch):
    litellm = pytest.importorskip("litellm")

    class Reply:
        usage = type("U", (), {"prompt_tokens": 1, "completion_tokens": 1})
        choices = [type("C", (), {"message": type("M", (), {"content": "3"})})]

    def no_price(**_):
        raise ValueError("unknown model")

    monkeypatch.setattr(litellm, "completion", lambda **_: Reply)
    monkeypatch.setattr(litellm, "completion_cost", no_price)
    with pytest.raises(llm.BudgetExceeded):
        llm.LLM("not-a-model", llm.Meter(1.0)).complete([{"role": "user", "content": "hi"}])


def test_the_fake_model_counts_calls_and_characters(llm):
    fake = llm.FakeLLM(lambda m: "3")
    fake.complete([{"role": "user", "content": "abcd"}])
    assert (fake.calls, fake.prompt_chars, fake.reply_chars) == (1, 4, 1)
