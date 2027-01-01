import importlib
import json
import os

import pytest

pytestmark = pytest.mark.cpu
CODE = os.environ.get("FLAB_CODE") or "solution"


def mod(name):
    return importlib.import_module(f"{CODE}.{name}")


def test_summarise_divides_cost_by_solved_tasks():
    s = mod("ablation").summarise(
        [
            {"solved": True, "cost_usd": 0.5, "tokens": 100, "seconds": 10.0},
            {"solved": False, "cost_usd": 1.5, "tokens": 300, "seconds": 30.0},
            {"solved": False, "cost_usd": 1.0, "tokens": 200, "seconds": 20.0},
        ]
    )
    assert s["pass_rate"] == pytest.approx(1 / 3)
    assert s["cost_per_task_usd"] == pytest.approx(1.0)
    assert s["cost_per_solved_usd"] == pytest.approx(3.0)  # all the money over the one solved task
    assert s["seconds_per_task"] == 20.0


def test_best_per_dollar():
    rows = {
        "baseline": {"pass_rate": 0.30, "cost_per_task_usd": 1.0},
        "done_check": {"pass_rate": 0.40, "cost_per_task_usd": 1.2},  # +0.10 for $0.20
        "evaluator": {"pass_rate": 0.45, "cost_per_task_usd": 2.0},  # +0.15 for $1.00
        "guardrails": {"pass_rate": 0.30, "cost_per_task_usd": 0.9},  # no gain
    }
    assert mod("ablation").best_per_dollar(rows) == "done_check"
    rows["compaction"] = {"pass_rate": 0.32, "cost_per_task_usd": 0.8}  # better and cheaper: free
    assert mod("ablation").best_per_dollar(rows) == "compaction"


def test_read_trials(tmp_path):
    d = tmp_path / "t1"
    d.mkdir()
    (d / "result.json").write_text(
        json.dumps(
            {
                "task_name": "a",
                "verifier_result": {"rewards": {"reward": 1.0}},
                "agent_result": {"cost_usd": 0.2, "n_input_tokens": 10, "n_output_tokens": 5},
                "agent_execution": {
                    "started_at": "2026-01-01T00:00:00",
                    "finished_at": "2026-01-01T00:01:30",
                },
            }
        )
    )
    rows = mod("ablation").read_trials(tmp_path)
    assert rows == [{"task": "a", "solved": True, "cost_usd": 0.2, "tokens": 15, "seconds": 90.0}]


def fake_model(loop, replies):
    class M:
        def __init__(self):
            self.replies = list(replies)

        def complete(self, messages):
            r = self.replies.pop(0)
            if isinstance(r, tuple):
                return loop.Reply("", [loop.ToolCall("c", r[1], r[0])], 10, 5)
            return loop.Reply(r, [], 10, 5)

    return M()


def test_single_agent_fetches_then_answers_and_citations_check_out():
    research, loop = mod("research"), mod("loop")
    model = fake_model(
        loop,
        [("fetch_page", "https://example.org/a"), "It is 42.\nSOURCES:\nhttps://example.org/a"],
    )
    answer, fetched = research.single(
        model, "q", search_fn=lambda q: "r", fetch_fn=lambda u: "page"
    )
    check = research.check_citations(answer, fetched)
    assert check["ok"] and check["cited"] == ["https://example.org/a"]


def test_a_citation_nobody_fetched_is_flagged():
    research, loop = mod("research"), mod("loop")
    model = fake_model(loop, ["Done.\nSOURCES:\nhttps://made.up/page"])
    answer, fetched = research.single(model, "q", search_fn=lambda q: "", fetch_fn=lambda u: "")
    check = research.check_citations(answer, fetched)
    assert not check["ok"] and check["not_fetched"] == ["https://made.up/page"]


def test_multi_agent_runs_three_sub_agents_and_merges():
    research, loop = mod("research"), mod("loop")
    import threading

    lock = threading.Lock()

    class M:
        def __init__(self):
            self.calls = 0

        def complete(self, messages):
            with lock:
                self.calls += 1
            text = messages[-1]["content"]
            if text.startswith("Split"):
                return loop.Reply("sub one\nsub two\nsub three", [], 1, 1)
            if text.startswith("Write the final"):
                return loop.Reply("Merged.\nSOURCES:\nhttps://example.org/x", [], 1, 1)
            return loop.Reply("found it\nSOURCES:\nhttps://example.org/x", [], 1, 1)

    m = M()
    answer, fetched = research.multi(m, "q", search_fn=lambda q: "", fetch_fn=lambda u: "")
    assert answer.startswith("Merged") and m.calls == 5  # plan, three sub-agents, merge


def test_urls_are_compared_after_normalising():
    research = mod("research")
    f = research.Fetched()
    f.urls.add(research.normal_url("https://en.wikipedia.org/wiki/Python_(programming_language)"))
    f.urls.add(research.normal_url("https://example.org/a/"))
    answer = (
        "x\nSOURCES:\nhttps://en.wikipedia.org/wiki/Python_(programming_language)\n"
        "**https://example.org/a#part**\n"
    )
    assert research.check_citations(answer, f)["ok"]


def test_multi_falls_back_to_the_question_and_counts_every_call():
    research, loop = mod("research"), mod("loop")

    class M:
        def complete(self, messages):
            text = messages[-1]["content"]
            if text.startswith("Split"):
                return loop.Reply("", [], 5, 1, 0, 0.01)  # the model returned no sub-questions
            return loop.Reply("ok\nSOURCES:\nhttps://example.org/x", [], 5, 1, 0, 0.01)

    _, fetched = research.multi(M(), "q", search_fn=lambda q: "", fetch_fn=lambda u: "")
    assert fetched.usage["model_calls"] == 3  # plan, one sub-agent on the question itself, merge
    assert fetched.usage["cost"] == 0.03


def test_judge_pair_reads_both_grades():
    research, loop = mod("research"), mod("loop")

    class J:
        def complete(self, messages):
            assert "Answer A:\nfirst" in messages[0]["content"]
            return loop.Reply('{"A": {"accuracy": 4}, "B": {"accuracy": 2}}', [], 1, 1)

    assert research.judge_pair(J(), "q", "r", "first", "second")["B"]["accuracy"] == 2


def test_blind_order_is_shuffled_and_fixed():
    research = mod("research")
    a = research.blind_order(["single", "multi"], 20)
    assert a == research.blind_order(["single", "multi"], 20)
    assert {tuple(x) for x in a} == {("single", "multi"), ("multi", "single")}


def test_sign_test_on_gained_and_lost_tasks():
    step4 = mod("step4")
    assert step4.sign_test(0, 0) == 1.0
    assert step4.sign_test(3, 0) == pytest.approx(0.25)  # 2 * (1/2)**3
    assert step4.sign_test(3, 2) == 1.0
    assert step4.sign_test(6, 2) == pytest.approx(2 * (1 + 8 + 28) / 256)


def test_searches_and_fetches_are_counted_including_failures():
    research, loop = mod("research"), mod("loop")
    fetched = research.Fetched()

    def broken(query):
        raise RuntimeError("403")

    agent = research.make_agent(None, fetched, search_fn=broken, fetch_fn=lambda u: "page")
    assert agent.run_other_tool(loop.ToolCall("1", "q", "web_search"))[0] == 1
    assert agent.run_other_tool(loop.ToolCall("2", "https://x.org", "fetch_page"))[0] == 0
    assert fetched.tools == {"search_ok": 0, "search_error": 1, "fetch_ok": 1, "fetch_error": 0}


def test_an_http_error_is_a_failed_search_or_fetch(monkeypatch):
    import httpx

    research = mod("research")

    def refused(url, **kwargs):
        assert "github.com" in kwargs["headers"]["User-Agent"]  # a contact, as Wikimedia asks
        return httpx.Response(
            403, text="Please set a user-agent", request=httpx.Request("GET", url)
        )

    monkeypatch.setattr(httpx, "get", refused)
    with pytest.raises(httpx.HTTPStatusError):
        research.search("ENIAC")
    with pytest.raises(httpx.HTTPStatusError):
        research.fetch("https://en.wikipedia.org/wiki/ENIAC")


def test_a_failed_fetch_is_not_counted_as_fetched():
    research, loop = mod("research"), mod("loop")
    fetched = research.Fetched()

    def broken(url):
        raise RuntimeError("404")

    agent = research.make_agent(None, fetched, search_fn=lambda q: "", fetch_fn=broken)
    assert agent.run_other_tool(loop.ToolCall("1", "https://x.org/a", "fetch_page"))[0] == 1
    assert fetched.urls == set() and fetched.tools["fetch_error"] == 1
    answer = "text\nSOURCES:\nhttps://x.org/a"
    assert research.check_citations(answer, fetched)["not_fetched"] == ["https://x.org/a"]
