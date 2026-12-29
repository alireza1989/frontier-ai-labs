from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.cpu


def test_reply_text_skips_thinking_blocks(step6):
    content = [
        SimpleNamespace(type="thinking", thinking=""),
        SimpleNamespace(type="text", text="The answer "),
        SimpleNamespace(type="text", text="is 42."),
    ]
    assert step6.reply_text(content) == "The answer is 42."


def test_spent_uses_prices_when_the_client_reports_no_cost(step6, monkeypatch):
    monkeypatch.setenv("FLAB_PRICE_IN", "0.10")
    monkeypatch.setenv("FLAB_PRICE_OUT", "0.50")
    usage = SimpleNamespace(
        total_input_tokens=1_000_000, total_output_tokens=100_000, total_cost=None
    )
    assert step6.spent(usage) == (1_000_000, 100_000, pytest.approx(0.15))
