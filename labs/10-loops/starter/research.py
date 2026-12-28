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


def search(query: str) -> str:
    import httpx

    r = httpx.get(
        "https://en.wikipedia.org/w/api.php",
        timeout=20,
        params={
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "srlimit": 5,
        },
    )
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

    html = httpx.get(
        url, timeout=20, follow_redirects=True, headers={"User-Agent": "flab-research/1"}
    ).text
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.S)
    text = unescape(re.sub(r"<[^>]+>", " ", text))
    return re.sub(r"\s+", " ", text)[:limit]


class Fetched:
    """The URLs fetched in one run, shared by every agent in it."""

    def __init__(self):
        self.urls: set[str] = set()


def make_agent(
    model: Model, fetched: Fetched, search_fn=search, fetch_fn=fetch, steps: int = 12
) -> Agent:
    agent = Agent(model, shell=None, config=Config(max_steps=steps))

    def do_fetch(url: str) -> str:
        fetched.urls.add(url.strip())
        return fetch_fn(url)

    agent.handlers = {"web_search": search_fn, "fetch_page": do_fetch}
    return agent


def sources_of(answer: str) -> list[str]:
    tail = answer.split("SOURCES:")[-1] if "SOURCES:" in answer else ""
    return re.findall(r"https?://\S+", tail)


def check_citations(answer: str, fetched: Fetched) -> dict:
    """Which cited URLs were actually fetched, and which were not."""
    cited = [u.rstrip(".,)") for u in sources_of(answer)]
    return {
        "cited": cited,
        "not_fetched": [u for u in cited if u not in fetched.urls],
        "ok": bool(cited) and all(u in fetched.urls for u in cited),
    }


def single(model: Model, question: str, **tools) -> tuple[str, Fetched]:
    fetched = Fetched()
    agent = make_agent(model, fetched, **tools)
    agent.messages = []
    result = agent.run(f"{SYSTEM}\n\nQuestion: {question}")
    return result.final_text, fetched


def multi(model: Model, question: str, **tools) -> tuple[str, Fetched]:
    """Orchestrator: three sub-questions, three parallel sub-agents, one final answer."""
    plan = model.complete(
        [
            {
                "role": "user",
                "content": "Split this research question into 3 independent sub-questions, "
                f"one per line, no numbering.\n\n{question}",
            }
        ]
    ).text
    subs = [s.strip() for s in plan.splitlines() if s.strip()][:3]
    fetched = Fetched()

    def work(sub: str) -> str:
        agent = make_agent(model, fetched, **tools)
        return agent.run(f"{SYSTEM}\n\nQuestion: {sub}").final_text

    with ThreadPoolExecutor(3) as pool:
        findings = list(pool.map(work, subs))
    joined = "\n\n".join(
        f"Sub-question: {s}\nFindings: {f}" for s, f in zip(subs, findings, strict=True)
    )
    final = model.complete(
        [
            {
                "role": "user",
                "content": f"Write the final answer to the question from these findings. "
                f"Keep the SOURCES: list.\n\n"
                f"Question: {question}\n\n{joined}",
            }
        ]
    ).text
    return final, fetched


JUDGE = (
    "Grade this answer to a research question against the reference answer. Score each of "
    "accuracy, citations, completeness and source_quality from 1 to 5. Reply with JSON only: "
    '{{"accuracy": n, "citations": n, "completeness": n, "source_quality": n}}.\n\n'
    "Question: {q}\nReference: {ref}\n\nAnswer:\n{answer}"
)


def judge_blind(model: Model, q: str, ref: str, answer: str) -> dict:
    """Grade one answer. The judge is not told which system wrote it."""
    text = model.complete(
        [{"role": "user", "content": JUDGE.format(q=q, ref=ref, answer=answer)}]
    ).text
    return json.loads(re.search(r"\{.*\}", text, flags=re.S).group(0))


def blind_order(systems: list[str], n: int, seed: int = 0) -> list[list[str]]:
    """For each of `n` questions, the order in which the systems' answers are graded: shuffled with
    a fixed seed, so the grader sees them without labels in an order that tells nothing."""
    import random

    rng = random.Random(seed)
    return [rng.sample(systems, len(systems)) for _ in range(n)]


__all__ = ["single", "multi", "check_citations", "judge_blind", "blind_order", "Reply"]
