"""The agent's three tools over the corpus: search, read_page and grep.

Every tool returns plain text in which each piece of the corpus starts with its chunk id in
square brackets, the same ids the fixed pipeline shows in step 5, so the agent cites the same
way and `ids_shown` can tell which chunks the agent has seen.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable

SEARCH_K = 5  # chunks per search: what the fixed pipeline shows the model in step 5
READ_CHUNKS = 3  # chunks per read_page call
GREP_MAX = 20  # matching lines per grep call
LINE_CHARS = 200  # a matching line is cut to this many characters
RESULT_CHARS = 12_000  # no tool result is longer than this

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": (
                f"Search the PostgreSQL documentation. Returns the {SEARCH_K} best chunks for "
                "the query, each after its id in square brackets. The ranking combines keyword "
                "search, embedding search and a re-ranker."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "what to look for"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_page",
            "description": (
                f"Read one documentation page in order, {READ_CHUNKS} chunks at a time. `page` "
                "is a page id such as sql-lock.html; a chunk id such as sql-lock.html#2 also "
                "works and starts at that chunk. `start` is the chunk number to begin at."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "page": {"type": "string", "description": "a page id or chunk id"},
                    "start": {"type": "integer", "description": "first chunk number, default 0"},
                },
                "required": ["page"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": (
                "Find lines that match a regular expression (case-insensitive) anywhere in the "
                f"documentation. Returns up to {GREP_MAX} matching lines, each after the id of its "
                "chunk, and how many matches there are in all. Good for exact names such as "
                "settings, functions and error codes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "a regular expression"}
                },
                "required": ["pattern"],
            },
        },
    },
]


def format_chunks(chunks: list[dict]) -> str:
    """Chunks as the model sees them: the id in square brackets, then the text."""
    return "\n\n".join(f"[{c['id']}]\n{c['text']}" for c in chunks)


def ids_shown(text: str) -> list[str]:
    """Chunk ids that start a line of a tool result, in order, without repeats."""
    seen: list[str] = []
    for found in re.findall(r"^\[([^\[\]\s]+#\d+)\]", text, flags=re.M):
        if found not in seen:
            seen.append(found)
    return seen


class Tools:
    """The three tools over a list of chunks ({"id", "page", "text"}, in page order).

    `search_fn(query, k)` returns the numbers of the k best chunks for a query. The real one is
    the Tier 0 pipeline (`shared.Searcher`); tests pass a stand-in.
    """

    def __init__(self, chunks: list[dict], search_fn: Callable[[str, int], list[int]]):
        self.chunks = chunks
        self.search_fn = search_fn
        self.by_page: dict[str, list[dict]] = {}
        for c in chunks:
            self.by_page.setdefault(c["page"], []).append(c)

    def search(self, query: str) -> str:
        found = [self.chunks[i] for i in self.search_fn(query, SEARCH_K)]
        return format_chunks(found) if found else "No results."

    def read_page(self, page: str, start: int = 0) -> str:
        """Chunks `start` to `start + READ_CHUNKS - 1` of a page, after a header line.

        `page` may be a page id ("sql-lock.html"), the same without ".html", or a chunk id
        ("sql-lock.html#2"), which sets `start` to that chunk. The header names the page, the
        chunks shown and how many the page has, so the model knows whether to read on. An
        unknown page or a start past the end gives a short message instead of an error.
        """
        # BEGIN SOLUTION
        page = page.strip()
        if "#" in page:
            page, number = page.split("#", 1)
            start = int(number) if number.isdigit() else start
        if page not in self.by_page and page + ".html" in self.by_page:
            page += ".html"
        chunks = self.by_page.get(page)
        if chunks is None:
            return f"No page called {page!r}. Page ids look like sql-lock.html."
        start = max(0, int(start))
        if start >= len(chunks):
            last = len(chunks) - 1
            return f"{page} has {len(chunks)} chunks (0 to {last}); {start} is past the end."
        shown = chunks[start : start + READ_CHUNKS]
        last = start + len(shown) - 1
        header = f"{page}: chunks {start} to {last} of {len(chunks)} (numbered from 0)."
        return header + "\n\n" + format_chunks(shown)
        # END SOLUTION

    def grep(self, pattern: str) -> str:
        """Lines matching `pattern` (a case-insensitive regular expression) in the chunks.

        Each match is a line "[chunk id] text of the line", cut to LINE_CHARS characters. The
        title line at the top of every chunk is skipped, or a pattern that matches a title would
        match every chunk of that page. A pattern that is not a valid regular expression is
        searched for as plain text. At most GREP_MAX lines are returned, followed by how many
        matching lines there were in all and on how many pages.
        """
        # BEGIN SOLUTION
        try:
            regex = re.compile(pattern, flags=re.I)
        except re.error:
            regex = re.compile(re.escape(pattern), flags=re.I)
        lines, pages = [], set()
        for c in self.chunks:
            body = c["text"].split("\n\n", 1)[1] if "\n\n" in c["text"] else c["text"]
            for line in body.splitlines():
                if line.strip() and regex.search(line):
                    lines.append(f"[{c['id']}] {line.strip()[:LINE_CHARS]}")
                    pages.add(c["page"])
        if not lines:
            return f"No line matches {pattern!r}."
        shown = "\n".join(lines[:GREP_MAX])
        more = len(lines) - GREP_MAX
        tail = f"\n... and {more} more matching lines." if more > 0 else ""
        return f"{shown}{tail}\n{len(lines)} matching lines on {len(pages)} pages."
        # END SOLUTION

    def run(self, name: str, arguments: str | dict) -> str:
        """Run one tool call. Bad arguments or an unknown tool give an error message, not a crash,
        so the model can correct itself."""
        try:
            args = json.loads(arguments or "{}") if isinstance(arguments, str) else arguments
            if name == "search":
                out = self.search(str(args["query"]))
            elif name == "read_page":
                out = self.read_page(str(args["page"]), int(args.get("start") or 0))
            elif name == "grep":
                out = self.grep(str(args["pattern"]))
            else:
                return f"error: there is no tool called {name!r}; use search, read_page or grep."
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as err:
            return f"error: bad arguments for {name}: {err!r}"
        return out[:RESULT_CHARS]
