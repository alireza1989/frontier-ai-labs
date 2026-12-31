# Same as solution/research.py: nothing to write in this file.
"""Step 5: the loop as a research agent, then a multi-agent version with a citation check.

Tools: `web_search` (Wikipedia's search API, which needs no key; swap in your own search service
by replacing `search`) and `fetch_page` (a page's text). The single agent answers a question
alone. The orchestrator asks the model for three sub-questions, runs three sub-agents on them in
parallel threads, and then writes one answer from their findings. Both answers end with
`SOURCES:` and a list of URLs, and `check_citations` verifies that every URL the answer cites was
really fetched by an agent in that run. An answer with a citation nobody fetched is flagged.
"""

from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from html import unescape

from .loop import Agent, Config, Model, Reply

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search Wikipedia; returns titles, URLs and snippets.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}
FETCH_TOOL = {
    "type": "function",
    "function": {
        "name": "fetch_page",
        "description": "Fetch a web page and return its text.",
        "parameters": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
        },
    },
}
TOOLS = [SEARCH_TOOL, FETCH_TOOL]

SYSTEM = (
    "You answer research questions using web_search and fetch_page. Read pages before you "
    "rely on them. End your answer with a line 'SOURCES:' followed by one URL per line, "
    "only URLs you fetched."
)


# Wikimedia's User-Agent policy asks for a name and a contact; it refuses httpx's default
# ("python-httpx/<version>"), which the first step 5 run sent (see the README).
USER_AGENT = "flab-research/1 (https://github.com/alireza1989/frontier-ai-labs)"


def search(query: str) -> str:
    import httpx

    r = httpx.get(
        "https://en.wikipedia.org/w/api.php",
        timeout=20,
        headers={"User-Agent": USER_AGENT},
        params={
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "srlimit": 5,
        },
    )
    r.raise_for_status()  # an HTTP error is a failed search, not an empty one
    hits = r.json()["query"]["search"]
    return (
        "\n".join(
            f"{h['title']} | https://en.wikipedia.org/wiki/{h['title'].replace(' ', '_')} | "
            f"{re.sub('<[^>]+>', '', unescape(h['snippet']))}"
            for h in hits
        )
        or "no results"
    )


def fetch(url: str, limit: int = 12_000) -> str:
    import httpx

    r = httpx.get(url, timeout=20, follow_redirects=True, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()  # an error page is a failed fetch, not a page the agent read
    html = r.text
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.S)
    text = unescape(re.sub(r"<[^>]+>", " ", text))
    return re.sub(r"\s+", " ", text)[:limit]


class Fetched:
    """The URLs fetched in one run, shared by every agent in it, the tokens and dollars the
    run used (every sub-agent, the plan and the merge call included), and how many searches and
    fetches worked or raised an error."""

    def __init__(self):
        self.urls: set[str] = set()
        self.usage = {"in": 0, "out": 0, "cost": 0.0, "model_calls": 0}
        self.tools = {"search_ok": 0, "search_error": 0, "fetch_ok": 0, "fetch_error": 0}
        self._lock = threading.Lock()

    def count(self, tool: str, ok: bool) -> None:
        with self._lock:
            self.tools[f"{tool}_{'ok' if ok else 'error'}"] += 1

    def add_usage(self, totals: dict) -> None:
        with self._lock:
            for k in self.usage:
                self.usage[k] += totals[k]

    def add_reply(self, reply: Reply) -> None:
        self.add_usage(
            {
                "in": reply.input_tokens,
                "out": reply.output_tokens,
                "cost": reply.cost_usd,
                "model_calls": 1,
            }
        )


def make_agent(
    model: Model, fetched: Fetched, search_fn=search, fetch_fn=fetch, steps: int = 12
) -> Agent:
    agent = Agent(model, shell=None, config=Config(max_steps=steps, system=SYSTEM))

    def counted(tool: str, fn):
        def call(argument: str) -> str:
            try:
                text = fn(argument)
            except Exception:
                fetched.count(tool, ok=False)
                raise  # the loop turns the error into a result the model can read
            fetched.count(tool, ok=True)
            return text

        return call

    def do_fetch(url: str) -> str:
        text = fetch_fn(url)
        fetched.urls.add(normal_url(url))  # only a page that was really read can be cited
        return text

    agent.handlers = {
        "web_search": counted("search", search_fn),
        "fetch_page": counted("fetch", do_fetch),
    }
    return agent


def normal_url(url: str) -> str:
    """A URL as compared: no fragment, no trailing slash, no markdown or sentence punctuation."""
    url = url.strip().strip("*<>`'\"").split("#")[0]
    while url and url[-1] in ".,;:":
        url = url[:-1]
    if url.endswith(")") and "(" not in url:  # a closing bracket of the text around it
        url = url[:-1]
    return url.rstrip("/")


def sources_of(answer: str) -> list[str]:
    tail = answer.split("SOURCES:")[-1] if "SOURCES:" in answer else ""
    return re.findall(r"https?://\S+", tail)


def check_citations(answer: str, fetched: Fetched) -> dict:
    """Which cited URLs were actually fetched, and which were not."""
    cited = [normal_url(u) for u in sources_of(answer)]
    return {
        "cited": cited,
        "not_fetched": [u for u in cited if u not in fetched.urls],
        "ok": bool(cited) and all(u in fetched.urls for u in cited),
    }


def single(model: Model, question: str, **tools) -> tuple[str, Fetched]:
    fetched = Fetched()
    agent = make_agent(model, fetched, **tools)
    result = agent.run(f"Question: {question}")
    fetched.add_usage(agent.totals)
    return result.final_text, fetched


def multi(model: Model, question: str, **tools) -> tuple[str, Fetched]:
    """Orchestrator: three sub-questions, three parallel sub-agents, one final answer."""
    fetched = Fetched()
    plain = getattr(model, "without_tools", lambda: model)()  # no tools for plan and merge
    reply = plain.complete(
        [
            {
                "role": "user",
                "content": "Split this research question into 3 independent sub-questions, "
                f"one per line, no numbering.\n\n{question}",
            }
        ]
    )
    fetched.add_reply(reply)
    lines = (re.sub(r"^\s*(\d+[.)]|[-*])\s*", "", s).strip() for s in reply.text.splitlines())
    subs = [s for s in lines if s][:3] or [question]  # fall back to the question itself

    def work(sub: str) -> str:
        agent = make_agent(model, fetched, **tools)
        text = agent.run(f"Question: {sub}").final_text
        fetched.add_usage(agent.totals)
        return text

    with ThreadPoolExecutor(3) as pool:
        findings = list(pool.map(work, subs))
    joined = "\n\n".join(
        f"Sub-question: {s}\nFindings: {f}" for s, f in zip(subs, findings, strict=True)
    )
    reply = plain.complete(
        [
            {
                "role": "user",
                "content": f"Write the final answer to the question from these findings. "
                f"Keep the SOURCES: list.\n\n"
                f"Question: {question}\n\n{joined}",
            }
        ]
    )
    fetched.add_reply(reply)
    return reply.text, fetched


JUDGE = (
    "Grade two answers, A and B, to a research question against the reference answer. For each, "
    "score accuracy, citations, completeness and source_quality from 1 to 5. Reply with JSON "
    'only: {{"A": {{"accuracy": n, "citations": n, "completeness": n, "source_quality": n}}, '
    '"B": {{...the same keys...}}}}.\n\n'
    "Question: {q}\nReference: {ref}\n\nAnswer A:\n{a}\n\nAnswer B:\n{b}"
)


def judge_pair(model: Model, q: str, ref: str, first: str, second: str) -> dict:
    """Grade two answers in one call. The judge sees them as A and B, not which system wrote
    them; the caller decides which system is A (see blind_order). `model` must have no tools."""
    text = model.complete(
        [{"role": "user", "content": JUDGE.format(q=q, ref=ref, a=first, b=second)}]
    ).text
    found = re.search(r"\{.*\}", text, flags=re.S)
    return json.loads(found.group(0)) if found else {}


def blind_order(systems: list[str], n: int, seed: int = 0) -> list[list[str]]:
    """For each of `n` questions, the order in which the systems' answers are graded, shuffled
    with `seed`, so the grader sees them without labels in an order that tells nothing. The same
    seed gives the same order, so a seed that is in the code hides nothing from a reader of it."""
    import random

    rng = random.Random(seed)
    return [rng.sample(systems, len(systems)) for _ in range(n)]


__all__ = ["single", "multi", "check_citations", "judge_pair", "blind_order", "Reply"]
