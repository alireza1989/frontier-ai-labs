"""A reference implementation of SPEC.md, written to show that the 50 acceptance tests can pass.

The overnight agent never sees this folder: its container mounts only its own workspace and a
read-only copy of the tests. tests/test_tier1.py runs the acceptance tests against this code.
"""

from __future__ import annotations

import datetime
import hashlib
import html
import json
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

VERSION = "0.1.0"
MANIFEST = ".notesync.json"
USAGE = (
    "usage: python -m notesync (--version | build SRC OUT [--strict] | sync SRC OUT | check SRC)"
)
WIKI = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")


class Fail(Exception):
    """An error that ends the command with exit code 1 and a message on stderr."""


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "note"


def esc(text: str) -> str:
    return html.escape(text, quote=True)


@dataclass
class Note:
    rel: str
    path: Path
    title: str
    slug: str
    date: str | None
    tags: list[str]
    draft: bool
    body: list[str]
    body_start: int  # index of the first body line in the file
    links: list[tuple[str, int]] = field(default_factory=list)  # (target, line in file)


def parse(src: Path, path: Path) -> Note:
    lines = path.read_text(encoding="utf-8").split("\n")
    meta: dict[str, str] = {}
    start = 0
    if lines and lines[0] == "---":
        for i in range(1, len(lines)):
            if lines[i] == "---":
                for line in lines[1:i]:
                    if ":" in line:
                        key, value = line.split(":", 1)
                        meta[key.strip().lower()] = value.strip()
                start = i + 1
                break
    body = lines[start:]
    title = meta.get("title") or next(
        (line[2:].strip() for line in body if line.startswith("# ")), path.stem
    )
    date = meta.get("date")
    if date is not None:
        try:
            ok = re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) and datetime.date.fromisoformat(date)
        except ValueError:
            ok = False
        date = date if ok else None
    tags: list[str] = []
    for tag in meta.get("tags", "").split(","):
        tag = tag.strip().lower()
        if tag and tag not in tags:
            tags.append(tag)
    note = Note(
        rel=path.relative_to(src).as_posix(),
        path=path,
        title=title,
        slug=slugify(path.stem),
        date=date,
        tags=tags,
        draft=meta.get("draft", "").lower() == "true",
        body=body,
        body_start=start,
    )
    fenced = False
    for i, line in enumerate(body):
        if line.startswith("```"):
            fenced = not fenced
            continue
        if not fenced:
            for m in WIKI.finditer(re.sub(r"`[^`]*`", "", line)):
                note.links.append((m.group(1).strip(), start + i + 1))
    return note


def collect(src: Path) -> tuple[list[Note], list[Path]]:
    notes, assets = [], []
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        if any(part.startswith(".") for part in rel.parts) or not path.is_file():
            continue
        if path.name.endswith(".md"):
            notes.append(parse(src, path))
        else:
            assets.append(path)
    return [n for n in notes if not n.draft], assets


class Site:
    def __init__(self, src: Path):
        if not src.is_dir():
            raise Fail(f"{src}: not a directory")
        self.src = src
        self.notes, self.assets = collect(src)
        self.by_title: dict[str, Note] = {}
        self.by_stem: dict[str, Note] = {}
        for n in self.notes:
            self.by_title.setdefault(n.title.lower(), n)
            self.by_stem.setdefault(n.path.stem.lower(), n)

    def duplicates(self) -> list[str]:
        seen: dict[str, int] = {}
        for n in self.notes:
            seen[n.slug] = seen.get(n.slug, 0) + 1
        return [f"duplicate slug: {slug}" for slug, k in seen.items() if k > 1]

    def resolve(self, target: str) -> Note | None:
        key = target.strip().lower()
        return self.by_title.get(key) or self.by_stem.get(key)

    def broken(self) -> list[tuple[str, int, str]]:
        return sorted(
            (n.rel, line, target)
            for n in self.notes
            for target, line in n.links
            if self.resolve(target) is None
        )

    # Markdown -------------------------------------------------------------------------------

    def inline(self, text: str) -> str:
        parts = re.split(r"(`[^`]*`)", text)
        out = []
        for part in parts:
            if len(part) >= 2 and part.startswith("`") and part.endswith("`"):
                out.append(f"<code>{esc(part[1:-1])}</code>")
                continue
            s = esc(part)
            s = re.sub(r"!\[([^\]]*)\]\(([^)]*)\)", r'<img src="\2" alt="\1">', s)
            s = re.sub(r"(?<!\[)\[([^\[\]]+)\]\(([^)]*)\)", r'<a href="\2">\1</a>', s)
            s = WIKI.sub(self.wiki, s)
            s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
            s = re.sub(r"\*(.+?)\*", r"<em>\1</em>", s)
            out.append(s)
        return "".join(out)

    def wiki(self, m: re.Match) -> str:
        target = html.unescape(m.group(1)).strip()
        label = m.group(2) if m.group(2) is not None else m.group(1).strip()
        note = self.resolve(target)
        if note is None:
            return f'<span class="broken-link">{label}</span>'
        return f'<a class="wikilink" href="{note.slug}.html">{label}</a>'

    def blocks(self, lines: list[str]) -> str:
        out: list[str] = []
        i = 0
        while i < len(lines):
            line = lines[i]
            if line.startswith("```"):
                lang = line[3:].strip()
                j = i + 1
                while j < len(lines) and not lines[j].startswith("```"):
                    j += 1
                code = esc("\n".join(lines[i + 1 : j]))
                cls = f' class="language-{esc(lang)}"' if lang else ""
                out.append(f"<pre><code{cls}>{code}</code></pre>")
                i = j + 1
                continue
            if not line.strip():
                i += 1
                continue
            m = re.match(r"(#{1,6}) (.*)", line)
            if m:
                k = len(m.group(1))
                out.append(f"<h{k}>{self.inline(m.group(2).strip())}</h{k}>")
                i += 1
                continue
            if line == "---":
                out.append("<hr>")
                i += 1
                continue
            j = i
            if line.startswith(">"):
                parts = []
                while j < len(lines) and lines[j].startswith(">"):
                    rest = lines[j][1:]
                    parts.append((rest[1:] if rest.startswith(" ") else rest).strip())
                    j += 1
                out.append(f"<blockquote><p>{self.inline(' '.join(parts))}</p></blockquote>")
                i = j
                continue
            for pattern, tag in ((r"- ", "ul"), (r"\d+\. ", "ol")):
                if re.match(pattern, line):
                    items = []
                    while j < len(lines) and re.match(pattern, lines[j]):
                        item = re.sub("^" + pattern, "", lines[j]).strip()
                        items.append(f"<li>{self.inline(item)}</li>")
                        j += 1
                    out.append("\n".join([f"<{tag}>", *items, f"</{tag}>"]))
                    break
            if j > i:
                i = j
                continue
            para = [line.strip()]
            j = i + 1
            while j < len(lines) and self.is_paragraph_line(lines[j]):
                para.append(lines[j].strip())
                j += 1
            out.append(f"<p>{self.inline(' '.join(para))}</p>")
            i = j
        return "\n".join(out)

    @staticmethod
    def is_paragraph_line(line: str) -> bool:
        if not line.strip() or line == "---":
            return False
        return not re.match(r"(```|#{1,6} |>|- |\d+\. )", line)

    # Pages ----------------------------------------------------------------------------------

    @staticmethod
    def page(title: str, article: str, after: str = "") -> str:
        return (
            '<!doctype html>\n<html>\n<head>\n<meta charset="utf-8">\n'
            f"<title>{esc(title)}</title>\n</head>\n<body>\n<article>\n"
            f'<h1 class="title">{esc(title)}</h1>\n{article}\n</article>\n{after}</body>\n</html>\n'
        )

    def render(self) -> dict[str, str]:
        """Every generated file: path relative to OUT -> content."""
        backlinks: dict[str, set[str]] = {n.rel: set() for n in self.notes}
        for n in self.notes:
            for target, _ in n.links:
                to = self.resolve(target)
                if to is not None and to.rel != n.rel:
                    backlinks[to.rel].add(n.rel)
        by_rel = {n.rel: n for n in self.notes}
        files: dict[str, str] = {}
        for n in self.notes:
            parts = []
            if n.date:
                parts.append(f'<p class="date">{esc(n.date)}</p>')
            if n.tags:
                lis = [f'<li><a href="tags/{slugify(t)}.html">{esc(t)}</a></li>' for t in n.tags]
                parts.append("\n".join(['<ul class="tags">', *lis, "</ul>"]))
            parts.append(self.blocks(n.body))
            after = ""
            sources = sorted((by_rel[r] for r in backlinks[n.rel]), key=lambda s: s.title.lower())
            if sources:
                lis = [f'<li><a href="{s.slug}.html">{esc(s.title)}</a></li>' for s in sources]
                after = "\n".join(
                    ['<section class="backlinks">', "<h2>Linked from</h2>", "<ul>", *lis]
                    + ["</ul>", "</section>", ""]
                )
            files[f"{n.slug}.html"] = self.page(n.title, "\n".join(parts), after)
        dated = sorted((n for n in self.notes if n.date), key=lambda n: n.title.lower())
        dated.sort(key=lambda n: n.date, reverse=True)
        undated = sorted((n for n in self.notes if not n.date), key=lambda n: n.title.lower())
        files["index.html"] = self.page("Notes", self.note_list(dated + undated, ""))
        tags: dict[str, list[Note]] = {}
        for n in self.notes:
            for t in n.tags:
                tags.setdefault(t, []).append(n)
        for t, notes in tags.items():
            notes = sorted(notes, key=lambda n: n.title.lower())
            files[f"tags/{slugify(t)}.html"] = self.page(f"Tag: {t}", self.note_list(notes, "../"))
        if tags:
            lis = [
                f'<li><a href="{slugify(t)}.html">{esc(t)}</a> ({len(tags[t])})</li>'
                for t in sorted(tags)
            ]
            files["tags/index.html"] = self.page(
                "Tags", "\n".join(['<ul class="tags">', *lis, "</ul>"])
            )
        return files

    @staticmethod
    def note_list(notes: list[Note], prefix: str) -> str:
        lis = [f'<li><a href="{prefix}{n.slug}.html">{esc(n.title)}</a></li>' for n in notes]
        return "\n".join(['<ul class="notes">', *lis, "</ul>"])

    def manifest(self, files: dict[str, str]) -> dict:
        return {
            "version": 1,
            "notes": {n.rel: {"sha256": sha(n.path), "page": f"{n.slug}.html"} for n in self.notes},
            "assets": {a.relative_to(self.src).as_posix(): sha(a) for a in self.assets},
            "files": sorted(files),
        }


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def warn_broken(site: Site) -> int:
    broken = site.broken()
    for rel, _, target in broken:
        print(f"warning: broken link [[{target}]] in {rel}", file=sys.stderr)
    return len(broken)


def build(src: Path, out: Path, strict: bool = False) -> int:
    site = Site(src)
    if out.exists():
        if (out / MANIFEST).exists() or (out.is_dir() and not any(out.iterdir())):
            shutil.rmtree(out)
        else:
            raise Fail(f"{out}: not a notesync site")
    if dups := site.duplicates():
        raise Fail("\n".join(dups))
    files = site.render()
    for rel, content in files.items():
        write(out / rel, content)
    for asset in site.assets:
        target = out / asset.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(asset, target)
    write(out / MANIFEST, json.dumps(site.manifest(files), indent=1) + "\n")
    broken = warn_broken(site)
    print(f"built {len(site.notes)} notes")
    return 1 if strict and broken else 0


def sync(src: Path, out: Path) -> int:
    if not (out / MANIFEST).exists():
        return build(src, out)
    site = Site(src)
    if dups := site.duplicates():
        raise Fail("\n".join(dups))
    old = json.loads((out / MANIFEST).read_text(encoding="utf-8"))
    files = site.render()
    written = set()
    for rel, content in files.items():
        path = out / rel
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            write(path, content)
            written.add(rel)
    for rel in set(old.get("files", [])) - set(files):
        (out / rel).unlink(missing_ok=True)
    new_assets = {a.relative_to(src).as_posix(): a for a in site.assets}
    for rel, path in new_assets.items():
        if old.get("assets", {}).get(rel) != sha(path) or not (out / rel).exists():
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, out / rel)
    for rel in set(old.get("assets", {})) - set(new_assets):
        (out / rel).unlink(missing_ok=True)
    manifest = site.manifest(files)
    write(out / MANIFEST, json.dumps(manifest, indent=1) + "\n")
    before, after = set(old.get("notes", {})), set(manifest["notes"])
    both = before & after
    updated = sum(manifest["notes"][r]["page"] in written for r in both)
    warn_broken(site)
    print(
        f"added {len(after - before)}, updated {updated}, removed {len(before - after)}, "
        f"unchanged {len(both) - updated}"
    )
    return 0


def check(src: Path) -> int:
    site = Site(src)
    lines = site.duplicates() + [
        f"{rel}:{line}: broken link [[{target}]]" for rel, line, target in site.broken()
    ]
    print("\n".join(lines) if lines else "ok")
    return 1 if lines else 0


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        if args == ["--version"]:
            print(f"notesync {VERSION}")
            return 0
        if len(args) in (3, 4) and args[0] == "build" and args[3:] in ([], ["--strict"]):
            return build(Path(args[1]), Path(args[2]), strict=len(args) == 4)
        if len(args) == 3 and args[0] == "sync":
            return sync(Path(args[1]), Path(args[2]))
        if len(args) == 2 and args[0] == "check":
            return check(Path(args[1]))
    except Fail as err:
        print(err, file=sys.stderr)
        return 1
    print(USAGE, file=sys.stderr)
    return 2
