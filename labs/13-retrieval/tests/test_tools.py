"""The agent's tools on a tiny made-up corpus (no models, no network)."""

import pytest

pytestmark = pytest.mark.cpu

CHUNKS = [
    {
        "id": "a.html#0",
        "page": "a.html",
        "text": "Alpha\n\nstatement_timeout aborts slow statements.",
    },
    {"id": "a.html#1", "page": "a.html", "text": "Alpha\n\nThe default is 0.\nAlpha appears here."},
    {"id": "a.html#2", "page": "a.html", "text": "Alpha\n\nA third chunk."},
    {"id": "a.html#3", "page": "a.html", "text": "Alpha\n\nA fourth chunk."},
    {"id": "b.html#0", "page": "b.html", "text": "Errors\n\n57014 query_canceled\n40P01 deadlock"},
]


def make(tools, calls=None):
    def search(query, k):
        if calls is not None:
            calls.append((query, k))
        return [4, 0]

    return tools.Tools(CHUNKS, search)


def test_search_shows_chunks_with_their_ids(tools):
    calls = []
    out = make(tools, calls).search("timeout")
    assert calls == [("timeout", tools.SEARCH_K)]
    assert tools.ids_shown(out) == ["b.html#0", "a.html#0"]
    assert "[b.html#0]\nErrors\n\n57014 query_canceled" in out


def test_read_page_pages_through_a_page(tools):
    t = make(tools)
    first = t.read_page("a.html")
    assert tools.ids_shown(first) == ["a.html#0", "a.html#1", "a.html#2"]
    assert "chunks 0 to 2 of 4" in first
    rest = t.read_page("a.html", start=3)
    assert tools.ids_shown(rest) == ["a.html#3"]
    assert "chunks 3 to 3 of 4" in rest


def test_read_page_takes_a_chunk_id_or_a_name_without_html(tools):
    t = make(tools)
    assert tools.ids_shown(t.read_page("a.html#1"))[0] == "a.html#1"
    assert tools.ids_shown(t.read_page("b")) == ["b.html#0"]


def test_read_page_explains_unknown_pages_and_starts_past_the_end(tools):
    t = make(tools)
    assert "No page called" in t.read_page("nope.html")
    assert "past the end" in t.read_page("a.html", start=9)
    assert tools.ids_shown(t.read_page("nope.html")) == []


def test_grep_is_case_insensitive_and_names_the_chunk(tools):
    out = make(tools).grep("QUERY_CANCELED")
    assert out.splitlines()[0] == "[b.html#0] 57014 query_canceled"
    assert "1 matching lines on 1 pages" in out


def test_grep_skips_the_title_line(tools):
    out = make(tools).grep("alpha")
    assert tools.ids_shown(out) == ["a.html#1"]  # only the body line, not the 4 titles


def test_grep_treats_a_bad_regex_as_plain_text(tools):
    assert "No line matches" in make(tools).grep("timeout(")
    assert tools.ids_shown(make(tools).grep("40P01 (deadlock")) == []
    assert tools.ids_shown(make(tools).grep("[0-9]{5} query")) == ["b.html#0"]


def test_grep_stops_at_its_cap(tools):
    many = [
        {"id": f"c.html#{i}", "page": "c.html", "text": f"T\n\nmatch {i}"}
        for i in range(tools.GREP_MAX + 5)
    ]
    out = tools.Tools(many, lambda q, k: []).grep("match")
    assert len(tools.ids_shown(out)) == tools.GREP_MAX
    assert "and 5 more matching lines" in out
    assert f"{tools.GREP_MAX + 5} matching lines on 1 pages" in out


def test_run_dispatches_and_reports_bad_calls(tools):
    t = make(tools)
    assert t.run("grep", '{"pattern": "deadlock"}').startswith("[b.html#0]")
    assert t.run("read_page", {"page": "a.html", "start": 3}).count("[a.html#") == 1
    assert t.run("grep", "not json").startswith("error: bad arguments")
    assert t.run("grep", "{}").startswith("error: bad arguments")
    assert t.run("delete", "{}").startswith("error: there is no tool")


def test_every_tool_has_a_spec(tools):
    assert [s["function"]["name"] for s in tools.TOOL_SPECS] == ["search", "read_page", "grep"]
