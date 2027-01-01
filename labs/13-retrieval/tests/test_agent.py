"""The agent loop with a scripted model: it stops on an answer, at the step cap and at the
token cap, and after a cap it asks once more with tools switched off."""

import json

import pytest

pytestmark = pytest.mark.cpu

CHUNKS = [
    {"id": "a.html#0", "page": "a.html", "text": "A\n\nThe default is 0."},
    {"id": "b.html#0", "page": "b.html", "text": "B\n\n57014 query_canceled"},
]


class Scripted:
    """Replies from a list; after the list ends it keeps calling search."""

    def __init__(self, agent, replies, tokens=(100, 10)):
        self.agent, self.replies, self.tokens = agent, list(replies), tokens
        self.seen = []  # (number of messages, tool_choice) per call

    def complete(self, messages, tools, tool_choice):
        self.seen.append((len(messages), tool_choice, [m["role"] for m in messages]))
        if tool_choice == "none":
            return self.agent.Reply("forced answer [a.html#0]", [], *self.tokens, 0.001)
        if self.replies:
            return self.replies.pop(0)
        n = len(self.seen)
        call = {"id": f"c{n}", "name": "search", "arguments": json.dumps({"query": "x"})}
        return self.agent.Reply("", [call], *self.tokens, 0.001)


def make_tools(tools):
    return tools.Tools(CHUNKS, lambda q, k: [1, 0])


def test_one_search_then_an_answer(agent, tools):
    search = {"id": "c1", "name": "search", "arguments": '{"query": "cancel"}'}
    model = Scripted(
        agent,
        [
            agent.Reply("", [search], 100, 10, 0.001),
            agent.Reply("57014 [b.html#0]", [], 300, 20, 0.002),
        ],
    )
    out = agent.run_agent(model, make_tools(tools), "What code?")
    assert out["stop"] == "answered" and out["answer"] == "57014 [b.html#0]"
    assert out["steps"] == 2 and out["calls"] == 2
    assert (out["input_tokens"], out["output_tokens"]) == (400, 30)
    assert out["cost_usd"] == pytest.approx(0.003)
    assert out["trace"] == [
        {"tool": "search", "arguments": {"query": "cancel"}, "shown": ["b.html#0", "a.html#0"]}
    ]
    assert out["seen"] == ["b.html#0", "a.html#0"]
    # the second call saw: system, user, assistant with the tool call, the tool result
    assert model.seen[1][2] == ["system", "user", "assistant", "tool"]


def test_every_tool_call_in_a_reply_is_run_and_answered(agent, tools):
    calls = [
        {"id": "x", "name": "grep", "arguments": '{"pattern": "default"}'},
        {"id": "y", "name": "read_page", "arguments": '{"page": "b.html"}'},
    ]
    model = Scripted(agent, [agent.Reply("", calls), agent.Reply("done")])
    out = agent.run_agent(model, make_tools(tools), "q")
    assert [t["tool"] for t in out["trace"]] == ["grep", "read_page"]
    assert out["seen"] == ["a.html#0", "b.html#0"]
    assert model.seen[1][2][-2:] == ["tool", "tool"]


def test_the_step_cap_stops_the_searching_and_forces_an_answer(agent, tools):
    model = Scripted(agent, [])
    out = agent.run_agent(model, make_tools(tools), "q", agent.Caps(max_steps=4))
    assert out["stop"] == "step cap"
    assert out["steps"] == 4 and len(out["trace"]) == 4
    assert out["calls"] == 5
    assert [c[1] for c in model.seen] == ["auto"] * 4 + ["none"]
    assert model.seen[-1][2][-1] == "user"  # the "answer now" message
    assert out["answer"] == "forced answer [a.html#0]"


def test_the_token_cap_stops_the_searching(agent, tools):
    model = Scripted(agent, [], tokens=(30_000, 500))
    out = agent.run_agent(
        model, make_tools(tools), "q", agent.Caps(max_steps=50, max_tokens=80_000)
    )
    assert out["stop"] == "token cap"
    assert out["steps"] == 3  # 30,500 and 61,000 are under the cap, 91,500 is not
    assert out["calls"] == 4 and model.seen[-1][1] == "none"


def test_a_bad_tool_call_is_reported_to_the_model(agent, tools):
    bad = {"id": "z", "name": "search", "arguments": "{not json"}
    model = Scripted(agent, [agent.Reply("", [bad]), agent.Reply("sorry")])
    out = agent.run_agent(model, make_tools(tools), "q")
    assert out["trace"][0]["shown"] == [] and out["trace"][0]["arguments"] == {}
    assert out["answer"] == "sorry"
