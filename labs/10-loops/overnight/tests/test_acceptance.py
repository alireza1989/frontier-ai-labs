"""The 50 acceptance tests for notesync (SPEC.md). Step 7's curve counts how many pass.

They run the tool as a user would, `python -m notesync ...`, in a temporary folder. The package is
found in NOTESYNC_ROOT (default: the current directory), so from the project root:

    python -m pytest /acceptance -q

These tests are fixed before the overnight run starts and are not edited during it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("NOTESYNC_ROOT", os.getcwd())).resolve()


def run(*args, cwd=None) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run(
        [sys.executable, "-m", "notesync", *map(str, args)],
        capture_output=True,
        text=True,
        env=env,
        cwd=cwd,
        timeout=60,
    )


def notes(tmp_path: Path, files: dict[str, str | bytes]) -> Path:
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    for rel, content in files.items():
        path = src / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")
    return src


def build(tmp_path: Path, files: dict[str, str | bytes], *extra) -> tuple[Path, object]:
    src = notes(tmp_path, files)
    out = tmp_path / "out"
    done = run("build", src, out, *extra, cwd=tmp_path)
    return out, done


def page(out: Path, rel: str) -> str:
    return (out / rel).read_text(encoding="utf-8")


def body_of(out: Path, rel: str) -> str:
    """The part of a page between the title heading and the end of the article."""
    text = page(out, rel)
    m = re.search(r'<h1 class="title">.*?</h1>\n(.*)\n</article>', text, re.S)
    assert m, f"{rel} does not have the page layout from the spec"
    return m.group(1)


# Commands ----------------------------------------------------------------------------------


def test_version():
    done = run("--version")
    assert done.returncode == 0
    assert done.stdout.strip() == "notesync 0.1.0"


def test_no_command_is_a_usage_error():
    done = run()
    assert done.returncode == 2
    assert done.stderr.strip()


def test_unknown_command_is_a_usage_error():
    done = run("publish", "a", "b")
    assert done.returncode == 2
    assert done.stderr.strip()


def test_build_with_missing_source(tmp_path):
    done = run("build", tmp_path / "nope", tmp_path / "out", cwd=tmp_path)
    assert done.returncode == 1
    assert "not a directory" in done.stderr


def test_build_prints_note_count(tmp_path):
    out, done = build(tmp_path, {"a.md": "Alpha", "b.md": "Beta"})
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "built 2 notes"


def test_build_refuses_a_folder_that_is_not_a_site(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("mine")
    src = notes(tmp_path, {"a.md": "Alpha"})
    done = run("build", src, out, cwd=tmp_path)
    assert done.returncode == 1
    assert "not a notesync site" in done.stderr
    assert (out / "keep.txt").read_text() == "mine"


def test_build_replaces_the_previous_site(tmp_path):
    out, done = build(tmp_path, {"a.md": "Alpha", "b.md": "Beta"})
    assert (out / "b.html").exists()
    (tmp_path / "src" / "b.md").unlink()
    done = run("build", tmp_path / "src", out, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert (out / "a.html").exists() and not (out / "b.html").exists()


# Notes, front matter, titles and slugs --------------------------------------------------------


def test_one_page_per_note(tmp_path):
    out, done = build(tmp_path, {"alpha.md": "Alpha text"})
    assert done.returncode == 0, done.stderr
    assert "<p>Alpha text</p>" in page(out, "alpha.html")


def test_nested_notes_go_to_the_top_level(tmp_path):
    out, done = build(tmp_path, {"sub/deep/gamma.md": "Gamma"})
    assert done.returncode == 0, done.stderr
    assert (out / "gamma.html").exists()


def test_slug_rules(tmp_path):
    out, done = build(tmp_path, {"My Note (v2)!.md": "x", "--.md": "y"})
    assert done.returncode == 0, done.stderr
    assert (out / "my-note-v2.html").exists()
    assert (out / "note.html").exists()


def test_title_from_front_matter(tmp_path):
    out, _ = build(tmp_path, {"a.md": "---\ntitle: Front Title\n---\n# Heading Title\n"})
    assert "<title>Front Title</title>" in page(out, "a.html")


def test_title_from_first_heading(tmp_path):
    out, _ = build(tmp_path, {"a.md": "Intro line\n\n# Heading Title\n\n# Second\n"})
    assert "<title>Heading Title</title>" in page(out, "a.html")


def test_title_from_file_name(tmp_path):
    out, _ = build(tmp_path, {"Plain name.md": "no heading here"})
    assert "<title>Plain name</title>" in page(out, "plain-name.html")


def test_page_layout(tmp_path):
    out, _ = build(tmp_path, {"a.md": "---\ntitle: Alpha\n---\nHello"})
    text = page(out, "a.html")
    assert text.startswith("<!doctype html>\n<html>\n<head>\n")
    assert '<meta charset="utf-8">' in text
    assert '<article>\n<h1 class="title">Alpha</h1>\n<p>Hello</p>\n</article>' in text
    assert text.endswith("</body>\n</html>\n")


def test_front_matter_is_not_in_the_body(tmp_path):
    out, _ = build(tmp_path, {"a.md": "---\ntitle: T\ncolour: blue\n---\nBody text"})
    body = body_of(out, "a.html")
    assert body == "<p>Body text</p>"


def test_date_line(tmp_path):
    out, _ = build(tmp_path, {"a.md": "---\ndate: 2026-03-04\n---\nx"})
    assert '<p class="date">2026-03-04</p>' in page(out, "a.html")


def test_drafts_are_skipped(tmp_path):
    out, done = build(tmp_path, {"a.md": "Alpha", "d.md": "---\ndraft: TRUE\n---\nsecret"})
    assert done.stdout.strip() == "built 1 notes"
    assert not (out / "d.html").exists()
    assert "d.html" not in page(out, "index.html")


def test_duplicate_slugs_fail(tmp_path):
    out, done = build(tmp_path, {"a.md": "one", "sub/a.md": "two"})
    assert done.returncode == 1
    assert "duplicate slug: a" in done.stderr
    assert not (out / "index.html").exists()


def test_hidden_files_are_ignored(tmp_path):
    files = {"a.md": "Alpha", ".secret.md": "s", ".git/x.md": "g", ".hidden/pic.png": b"\x89"}
    out, done = build(tmp_path, files)
    assert done.stdout.strip() == "built 1 notes"
    assert not (out / "secret.html").exists() and not (out / "x.html").exists()
    assert not (out / ".hidden").exists()


# Blocks ------------------------------------------------------------------------------------


def test_heading_levels(tmp_path):
    out, _ = build(tmp_path, {"a.md": "## Two\n\n###### Six\n"})
    body = body_of(out, "a.html")
    assert "<h2>Two</h2>" in body and "<h6>Six</h6>" in body


def test_hash_without_space_is_a_paragraph(tmp_path):
    out, _ = build(tmp_path, {"a.md": "#notaheading\n"})
    assert body_of(out, "a.html") == "<p>#notaheading</p>"


def test_paragraph_lines_are_joined(tmp_path):
    out, _ = build(tmp_path, {"a.md": "one\n  two\n\nthree\n"})
    assert body_of(out, "a.html") == "<p>one two</p>\n<p>three</p>"


def test_unordered_list(tmp_path):
    out, _ = build(tmp_path, {"a.md": "- apple\n- pear\n"})
    assert body_of(out, "a.html") == "<ul>\n<li>apple</li>\n<li>pear</li>\n</ul>"


def test_ordered_list(tmp_path):
    out, _ = build(tmp_path, {"a.md": "1. first\n2. second\n"})
    assert body_of(out, "a.html") == "<ol>\n<li>first</li>\n<li>second</li>\n</ol>"


def test_fenced_code_is_escaped_and_not_formatted(tmp_path):
    out, _ = build(tmp_path, {"a.md": "```\n<b>**x**</b>\n[[Nope]]\n```\n"})
    body = body_of(out, "a.html")
    assert body == "<pre><code>&lt;b&gt;**x**&lt;/b&gt;\n[[Nope]]</code></pre>"


def test_fenced_code_language(tmp_path):
    out, _ = build(tmp_path, {"a.md": "```python\nprint(1)\n```\n"})
    assert body_of(out, "a.html") == '<pre><code class="language-python">print(1)</code></pre>'


def test_quote(tmp_path):
    out, _ = build(tmp_path, {"a.md": "> one\n>two\n"})
    assert body_of(out, "a.html") == "<blockquote><p>one two</p></blockquote>"


def test_rule(tmp_path):
    out, _ = build(tmp_path, {"a.md": "above\n\n---\n\nbelow\n"})
    assert body_of(out, "a.html") == "<p>above</p>\n<hr>\n<p>below</p>"


# Inline ------------------------------------------------------------------------------------


def test_strong_and_emphasis(tmp_path):
    out, _ = build(tmp_path, {"a.md": "a **bold** and *soft* word\n"})
    assert body_of(out, "a.html") == "<p>a <strong>bold</strong> and <em>soft</em> word</p>"


def test_code_span_is_not_formatted(tmp_path):
    out, _ = build(tmp_path, {"a.md": "run `**x** < y` now\n"})
    assert body_of(out, "a.html") == "<p>run <code>**x** &lt; y</code> now</p>"


def test_link(tmp_path):
    out, _ = build(tmp_path, {"a.md": "see [the docs](https://example.com/a?b=1&c=2)\n"})
    body = body_of(out, "a.html")
    assert body == '<p>see <a href="https://example.com/a?b=1&amp;c=2">the docs</a></p>'


def test_image(tmp_path):
    out, _ = build(tmp_path, {"a.md": "![a cat](img/cat.png)\n"})
    assert body_of(out, "a.html") == '<p><img src="img/cat.png" alt="a cat"></p>'


def test_html_is_escaped(tmp_path):
    out, _ = build(tmp_path, {"a.md": '---\ntitle: A & B\n---\nx < y & "z" > w\n'})
    text = page(out, "a.html")
    assert "<title>A &amp; B</title>" in text
    assert "<p>x &lt; y &amp; &quot;z&quot; &gt; w</p>" in text


# Wiki links --------------------------------------------------------------------------------


def test_wiki_link_by_title(tmp_path):
    out, _ = build(tmp_path, {"a.md": "go to [[Second Note]]", "b.md": "# Second Note\n"})
    assert '<a class="wikilink" href="b.html">Second Note</a>' in page(out, "a.html")


def test_wiki_link_by_file_name_ignoring_case(tmp_path):
    out, _ = build(tmp_path, {"a.md": "go to [[BETA]]", "beta.md": "# Something else\n"})
    assert '<a class="wikilink" href="beta.html">BETA</a>' in page(out, "a.html")


def test_wiki_link_label(tmp_path):
    out, _ = build(tmp_path, {"a.md": "go to [[beta|the other one]]", "beta.md": "b"})
    assert '<a class="wikilink" href="beta.html">the other one</a>' in page(out, "a.html")


def test_broken_wiki_link(tmp_path):
    out, done = build(tmp_path, {"a.md": "go to [[Nowhere]]"})
    assert done.returncode == 0
    assert '<span class="broken-link">Nowhere</span>' in page(out, "a.html")


def test_link_to_a_draft_is_broken(tmp_path):
    files = {"a.md": "see [[d]]", "d.md": "---\ndraft: true\n---\nhidden"}
    out, _ = build(tmp_path, files)
    assert '<span class="broken-link">d</span>' in page(out, "a.html")


def test_build_warns_about_broken_links(tmp_path):
    out, done = build(tmp_path, {"sub/a.md": "go to [[Nowhere]]"})
    assert done.returncode == 0
    assert "warning: broken link [[Nowhere]] in sub/a.md" in done.stderr


def test_strict_build_fails_on_broken_links(tmp_path):
    out, done = build(tmp_path, {"a.md": "go to [[Nowhere]]"}, "--strict")
    assert done.returncode == 1
    assert (out / "a.html").exists()


def test_check_reports_lines(tmp_path):
    text = "---\ntitle: A\n---\nfine\n\nsee [[Nope]] and `[[Ignored]]`\n"
    text += "```\n[[Also ignored]]\n```\n"
    src = notes(tmp_path, {"n/a.md": text, "b.md": "[[Gone]]"})
    done = run("check", src, cwd=tmp_path)
    assert done.returncode == 1
    expected = ["b.md:1: broken link [[Gone]]", "n/a.md:6: broken link [[Nope]]"]
    assert done.stdout.splitlines() == expected


def test_check_ok(tmp_path):
    src = notes(tmp_path, {"a.md": "[[b]]", "b.md": "fine"})
    done = run("check", src, cwd=tmp_path)
    assert done.returncode == 0
    assert done.stdout.strip() == "ok"


def test_backlinks(tmp_path):
    files = {
        "b.md": "# Target\nI link to myself: [[Target]]",
        "z.md": "# Zed\n[[Target]] and again [[target]]",
        "a.md": "# Able\n[[b]]",
    }
    out, _ = build(tmp_path, files)
    expected = (
        '<section class="backlinks">\n<h2>Linked from</h2>\n<ul>\n'
        '<li><a href="a.html">Able</a></li>\n<li><a href="z.html">Zed</a></li>\n</ul>\n</section>'
    )
    assert expected in page(out, "b.html")
    assert "backlinks" not in page(out, "a.html")


# Index and tags ----------------------------------------------------------------------------


def test_index_order(tmp_path):
    files = {
        "old.md": "---\ntitle: Old\ndate: 2025-01-01\n---\n",
        "new.md": "---\ntitle: New\ndate: 2026-06-01\n---\n",
        "zz.md": "---\ntitle: zebra\n---\n",
        "aa.md": "---\ntitle: Apple\n---\n",
    }
    out, _ = build(tmp_path, files)
    text = page(out, "index.html")
    assert "<title>Notes</title>" in text
    links = re.findall(r'<li><a href="([^"]+)">', text)
    assert links == ["new.html", "old.html", "aa.html", "zz.html"]


def test_tag_pages(tmp_path):
    files = {
        "a.md": "---\ntitle: Alpha\ntags: Machine Learning, notes, notes\n---\n",
        "b.md": "---\ntitle: Beta\ntags: machine learning\n---\n",
    }
    out, _ = build(tmp_path, files)
    tags = '<ul class="tags">\n<li><a href="tags/machine-learning.html">machine learning</a></li>'
    assert tags + '\n<li><a href="tags/notes.html">notes</a></li>\n</ul>' in page(out, "a.html")
    tag_page = page(out, "tags/machine-learning.html")
    assert "<title>Tag: machine learning</title>" in tag_page
    assert re.findall(r'href="([^"]+)"', tag_page) == ["../a.html", "../b.html"]
    index = page(out, "tags/index.html")
    assert '<li><a href="machine-learning.html">machine learning</a> (2)</li>' in index
    assert '<li><a href="notes.html">notes</a> (1)</li>' in index


# Assets and the manifest -------------------------------------------------------------------


def test_assets_are_copied(tmp_path):
    data = bytes(range(256))
    out, _ = build(tmp_path, {"a.md": "x", "img/pic.png": data})
    assert (out / "img" / "pic.png").read_bytes() == data


def test_manifest(tmp_path):
    out, _ = build(tmp_path, {"sub/My Note.md": "hello", "img/p.png": b"png"})
    manifest = json.loads(page(out, ".notesync.json"))
    assert manifest["version"] == 1
    sha = hashlib.sha256(b"hello").hexdigest()
    assert manifest["notes"]["sub/My Note.md"] == {"sha256": sha, "page": "my-note.html"}
    assert manifest["assets"]["img/p.png"] == hashlib.sha256(b"png").hexdigest()


# sync --------------------------------------------------------------------------------------


@pytest.fixture
def site(tmp_path):
    files = {"a.md": "# Alpha\nfirst", "b.md": "# Beta\nsecond", "c.md": "# Gamma\nthird"}
    out, done = build(tmp_path, files)
    assert done.returncode == 0, done.stderr
    return tmp_path / "src", out


def test_sync_reports_and_leaves_unchanged_pages_alone(tmp_path, site):
    src, out = site
    for name in ("a.html", "b.html", "c.html"):
        os.utime(out / name, (1_000_000, 1_000_000))
    (src / "a.md").write_text("# Alpha\nfirst, edited", encoding="utf-8")
    (src / "d.md").write_text("# Delta\nnew", encoding="utf-8")
    done = run("sync", src, out, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "added 1, updated 1, removed 0, unchanged 2"
    assert (out / "b.html").stat().st_mtime == 1_000_000
    assert "first, edited" in page(out, "a.html")
    assert (out / "d.html").exists()


def test_sync_removes_deleted_notes_and_assets(tmp_path, site):
    src, out = site
    (src / "pic.png").write_bytes(b"1")
    assert run("sync", src, out, cwd=tmp_path).returncode == 0
    assert (out / "pic.png").exists()
    (src / "c.md").unlink()
    (src / "pic.png").unlink()
    done = run("sync", src, out, cwd=tmp_path)
    assert done.stdout.strip() == "added 0, updated 0, removed 1, unchanged 2"
    assert not (out / "c.html").exists() and not (out / "pic.png").exists()
    assert "c.html" not in page(out, "index.html")


def test_sync_updates_pages_whose_backlinks_change(tmp_path, site):
    src, out = site
    (src / "a.md").write_text("# Alpha\nnow links to [[Beta]]", encoding="utf-8")
    done = run("sync", src, out, cwd=tmp_path)
    assert done.stdout.strip() == "added 0, updated 2, removed 0, unchanged 1"
    assert '<li><a href="a.html">Alpha</a></li>' in page(out, "b.html")
