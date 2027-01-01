"""The agent: a model that calls search, read_page and grep as often as it likes, then answers.

`run_agent` is the loop. Each turn it asks the model for its next message, runs every tool call
in it, and appends the results. It stops when the model replies without a tool call, or when a
cap is reached: `max_steps` model calls that may use tools, or `max_tokens` input and output
tokens summed over the calls so far. After a cap it makes one more call with tools switched off,
asking for an answer from what the agent has already found, so every question gets an answer.
That last call can take the total a little past `max_tokens`.

The model is anything with `complete(messages, tools, tool_choice)`; `LiteLLMModel` is the real
one, and the tests use a scripted one.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Protocol

from .tools import TOOL_SPECS, Tools, ids_shown

SYSTEM = (
    "You answer questions about PostgreSQL 18 from its documentation, which you can only see "
    "through your tools: search, read_page and grep. Use them as often as you need, then answer. "
    "Cite the chunks you used by their ids in square brackets, for example [sql-lock.html#2], "
    "and cite only ids your tools showed you. If the documentation does not contain the answer, "
    "say so and cite nothing. Keep the answer short."
)
OUT_OF_STEPS = (
    "You have no more tool calls. Answer now from what your tools have shown you, citing the "
    "chunk ids you used, or say that you did not find the answer."
)


@dataclass
class Reply:
    text: str = ""
    calls: list[dict] = field(default_factory=list)  # [{"id", "name", "arguments" (JSON text)}]
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class Model(Protocol):
    def complete(self, messages: list[dict], tools: list[dict], tool_choice: str) -> Reply: ...


class LiteLLMModel:
    """A hosted model through litellm. The key comes from the provider's environment variable."""

    def __init__(self, model: str):
        self.model = model

    def complete(self, messages, tools, tool_choice="auto") -> Reply:
        import litellm

        # The same settings as step 5's answer call: drop_params leaves the temperature out for
        # models that take none (claude-haiku-5-5), and max_tokens leaves room for thinking.
        r = litellm.completion(
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            temperature=0,
            drop_params=True,
            max_tokens=2000,
        )
        m = r.choices[0].message
        calls = [
            {"id": c.id, "name": c.function.name, "arguments": c.function.arguments or "{}"}
            for c in (m.tool_calls or [])
        ]
        cost = litellm.completion_cost(completion_response=r)
        return Reply(m.content or "", calls, r.usage.prompt_tokens, r.usage.completion_tokens, cost)


@dataclass
class Caps:
    max_steps: int = 10  # model calls that may use tools
    max_tokens: int = 100_000  # input + output tokens, summed over the calls so far


def run_agent(model: Model, tools: Tools, question: str, caps: Caps | None = None) -> dict:
    """Answer one question with the tools. Returns a dict with:

    answer: the final text. stop: "answered", "step cap" or "token cap". steps: model calls
    that were allowed tools; calls: all model calls (steps, plus 1 after a cap).
    input_tokens, output_tokens, cost_usd: summed over all calls. tool_seconds: time spent
    running tools. trace: one entry per tool call, {"tool", "arguments" (as a dict), "shown"},
    where "shown" lists the chunk ids in its result. seen: every chunk id any tool result
    showed, in order, without repeats.

    The loop: the messages start with SYSTEM and the question. While steps < max_steps and the
    tokens used are under max_tokens, call `model.complete(messages, TOOL_SPECS, "auto")`. A
    reply with no tool calls is the answer. Otherwise append the assistant message (with its
    tool_calls in the OpenAI format), run each call with `tools.run`, and append one "tool"
    message per call with its `tool_call_id`. If a cap stopped the loop, append OUT_OF_STEPS as
    a user message and call once more with tool_choice "none"; that reply is the answer.
    """
    caps = caps or Caps()
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    out = {"answer": "", "stop": "", "steps": 0, "calls": 0, "input_tokens": 0}
    out.update({"output_tokens": 0, "cost_usd": 0.0, "tool_seconds": 0.0, "trace": [], "seen": []})

    def add(reply: Reply) -> None:
        out["calls"] += 1
        out["input_tokens"] += reply.input_tokens
        out["output_tokens"] += reply.output_tokens
        out["cost_usd"] += reply.cost_usd or 0.0

    # BEGIN SOLUTION
    while True:
        if out["steps"] >= caps.max_steps:
            out["stop"] = "step cap"
            break
        if out["input_tokens"] + out["output_tokens"] >= caps.max_tokens:
            out["stop"] = "token cap"
            break
        reply = model.complete(messages, TOOL_SPECS, "auto")
        add(reply)
        out["steps"] += 1
        if not reply.calls:
            out["answer"], out["stop"] = reply.text, "answered"
            return out
        messages.append(
            {
                "role": "assistant",
                "content": reply.text or None,
                "tool_calls": [
                    {
                        "id": c["id"],
                        "type": "function",
                        "function": {"name": c["name"], "arguments": c["arguments"]},
                    }
                    for c in reply.calls
                ],
            }
        )
        for c in reply.calls:
            started = time.perf_counter()
            result = tools.run(c["name"], c["arguments"])
            out["tool_seconds"] += time.perf_counter() - started
            shown = ids_shown(result)
            args = parse_arguments(c["arguments"])
            out["trace"].append({"tool": c["name"], "arguments": args, "shown": shown})
            out["seen"] += [i for i in shown if i not in out["seen"]]
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": result})
    messages.append({"role": "user", "content": OUT_OF_STEPS})
    reply = model.complete(messages, TOOL_SPECS, "none")
    add(reply)
    out["answer"] = reply.text
    return out
    # END SOLUTION


def parse_arguments(arguments: str) -> dict:
    """A tool call's arguments as a dict, or {} if they are not valid JSON (for the logs)."""
    try:
        value = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}
