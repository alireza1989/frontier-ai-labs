# Same as solution/corpus.py: nothing to write in this file.
"""The corpus: the PostgreSQL 18.7 documentation, one page per HTML file.

Downloaded from the PostgreSQL project's release server, checked against a pinned
SHA-256, and turned into plain text with the standard library's HTML parser. A page is
one HTML file of the documentation (one SQL command, one chapter section, one
configuration topic). The documentation is under the PostgreSQL licence, which allows
this use; it is downloaded by the script and never committed.
"""

from __future__ import annotations

import hashlib
import json
import re
import tarfile
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

URL = "https://ftp.postgresql.org/pub/source/v18.7/postgresql-18.7-docs.tar.gz"
SHA256 = "fdfc88d2570d8030ef1772bd90a3a95c5ed96fcb3787f553f90d67d319e5d0ee"
PREFIX = "postgresql-18.7/doc/src/sgml/html/"
# Pages that only list other pages.
SKIP = {"index.html", "bookindex.html"}
MIN_CHARS = 300


class _Text(HTMLParser):
    """Visible text of a documentation page, with blank lines between blocks."""

    BLOCK = {"p", "div", "pre", "li", "tr", "h1", "h2", "h3", "h4", "h5", "table", "dt", "dd"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._in_title = False
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        elif tag in ("script", "style"):
            self._skip += 1
        elif tag == "div" and dict(attrs).get("class") in ("navheader", "navfooter"):
            self._skip += 1
            self._skip_div = 1
        elif tag in self.BLOCK:
            self.parts.append("\n\n")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        elif tag in ("script", "style"):
            self._skip -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def html_to_page(name: str, html: str) -> dict:
    # Navigation bars are removed up front: they hold the neighbouring pages' titles,
    # which would make every page look like its neighbours.
    html = re.sub(
        r'<div class="(navheader|navfooter)">.*?</table>(<hr ?/?>)?</div>', "", html, flags=re.S
    )
    parser = _Text()
    parser.feed(html)
    text = "".join(parser.parts)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return {"id": name, "title": parser.title.strip(), "text": text}


def download(dest: Path) -> Path:
    """Fetch the documentation tarball into `dest` (once) and check its hash."""
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / URL.rsplit("/", 1)[1]
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        path.unlink()
        raise RuntimeError(f"{path.name} has SHA-256 {digest}, expected {SHA256}")
    return path


def load_pages(work: Path) -> list[dict]:
    """The pages, from `work/pages.jsonl` if it exists, otherwise built from the download."""
    cache = work / "pages.jsonl"
    if cache.exists():
        return [json.loads(line) for line in cache.read_text().splitlines()]
    pages = []
    with tarfile.open(download(work)) as tar:
        for member in sorted(tar.getmembers(), key=lambda m: m.name):
            name = member.name.removeprefix(PREFIX)
            if (
                not member.isfile()
                or not member.name.startswith(PREFIX)
                or not name.endswith(".html")
            ):
                continue
            if name in SKIP:
                continue
            page = html_to_page(name, tar.extractfile(member).read().decode("utf-8"))
            if len(page["text"]) >= MIN_CHARS:
                pages.append(page)
    cache.write_text("".join(json.dumps(p) + "\n" for p in pages))
    return pages
