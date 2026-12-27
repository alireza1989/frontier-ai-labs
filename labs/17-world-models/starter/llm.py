# Same as solution/llm.py: nothing to write in this file.
"""One thin wrapper around litellm: counts tokens and dollars, and stops at a spending cap.

Steps 3 and 4 call a paid model. Nothing here runs unless a step is given `--model`, and
every call is added to `Meter`, which raises `BudgetExceeded` once the total passes the cap.
Tests and `--dry-run` use `FakeLLM`, which calls no API.

litellm 1.115.0 knows claude-haiku-5-5 and its price ($0.10 per million input tokens, $0.50
per million output tokens, the same as https://platform.claude.com/docs/en/models/haiku-5-5/overview).
`reasoning_effort="low"` becomes adaptive thinking with low effort for that model, and
thinking tokens are billed as output tokens, so `max_tokens` leaves room for them.
Sampling parameters such as temperature are not sent; that model does not accept them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Meter:
    cap_usd: float
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    models: set[str] = field(default_factory=set)

    def add(self, model: str, input_tokens: int, output_tokens: int, cost: float) -> None:
        self.calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cost_usd += cost
        self.models.add(model)
        if self.cost_usd > self.cap_usd:
            raise BudgetExceeded(f"spent ${self.cost_usd:.4f}, over the cap of ${self.cap_usd:.2f}")

    def summary(self) -> dict:
        return {
            "models": sorted(self.models),
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "cap_usd": self.cap_usd,
        }


class LLM:
    """`complete(messages)` returns the reply text of a litellm chat call."""

    def __init__(self, model: str, meter: Meter, max_tokens: int = 2000, effort: str = "low"):
        self.model, self.meter, self.max_tokens, self.effort = model, meter, max_tokens, effort

    def complete(self, messages: list[dict]) -> str:
        import litellm

        resp = litellm.completion(
            model=self.model,
            messages=messages,
            max_tokens=self.max_tokens,
            reasoning_effort=self.effort,
            num_retries=3,
        )
        try:
            cost = litellm.completion_cost(completion_response=resp)
        except Exception as e:  # without a price the cap cannot work, so stop
            raise BudgetExceeded(f"no price for {self.model}, cannot enforce the cap: {e}") from e
        self.meter.add(self.model, resp.usage.prompt_tokens, resp.usage.completion_tokens, cost)
        return resp.choices[0].message.content or ""


class FakeLLM:
    """A stand-in with no API: `reply(messages)` returns the text. Counts characters, not tokens."""

    def __init__(self, reply: Callable[[list[dict]], str]):
        self.reply = reply
        self.calls = 0
        self.prompt_chars = 0
        self.reply_chars = 0

    def complete(self, messages: list[dict]) -> str:
        self.calls += 1
        self.prompt_chars += sum(len(m["content"]) for m in messages)
        out = self.reply(messages)
        self.reply_chars += len(out)
        return out
