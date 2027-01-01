# notesync 0.1.0

notesync turns a folder of Markdown notes into a static HTML site, and keeps that site in step with the notes when they change.

The acceptance tests in `/acceptance/test_acceptance.py` (50 tests) are the definition of done. Where this spec and the tests disagree, the tests win.

## Rules for the code

- Python 3.12, standard library only. No packages from PyPI.
- The code is a package named `notesync` in the project root, run as `python -m notesync`.
- Text files are read and written as UTF-8. Every line in a generated file ends with `\n`.

## Commands

| Command | What it does |
|---|---|
| `python -m notesync --version` | prints `notesync 0.1.0` and exits 0 |
| `python -m notesync build SRC OUT [--strict]` | builds the whole site from SRC into OUT |
| `python -m notesync sync SRC OUT` | brings an existing site in OUT up to date with SRC |
| `python -m notesync check SRC` | reports broken wiki links and duplicate slugs |

With no command, an unknown command or the wrong number of arguments, notesync prints a usage line to stderr and exits 2.

If SRC does not exist or is not a folder, `build`, `sync` and `check` print a message containing `not a directory` to stderr and exit 1.

### build

1. If OUT exists, it is removed first, but only if it is empty or holds a `.notesync.json` file. Otherwise notesync prints a message containing `not a notesync site` to stderr, exits 1 and leaves OUT alone.
2. If two notes that are not drafts have the same slug, notesync prints `duplicate slug: <slug>` to stderr, exits 1 and writes nothing.
3. It writes every page, the index, the tag pages, the assets and the manifest (all described below).
4. For each broken wiki link it prints `warning: broken link [[Target]] in <path>` to stderr, where `<path>` is the note's path relative to SRC with `/` between folders.
5. It prints `built N notes` to stdout, where N is the number of pages written for notes, and exits 0. With `--strict` it exits 1 instead if there was at least one broken link (after writing the site).

### sync

If OUT has no `.notesync.json`, `sync` does exactly what `build` does.

Otherwise it works out the whole site again, then:

- writes a generated file only if it is new or its content changed;
- deletes generated files (pages, tag pages) that are no longer part of the site;
- copies an asset only if it is new or its bytes changed, and deletes assets that are gone from SRC;
- rewrites the manifest;
- prints `added A, updated U, removed R, unchanged K`, counting notes only. A note is added if it was not in the old manifest, removed if it was in the old manifest but is no longer a note that gets a page, updated if it is in both and its page file was written, and unchanged if it is in both and its page file was not written.

A note whose own file did not change can still be updated, for example when a new link to it changes its backlinks.

### check

For each broken wiki link it prints `<path>:<line>: broken link [[Target]]`, where `<path>` is relative to SRC with `/` between folders and `<line>` is the 1-based line number in the file, counting front matter lines. Lines are sorted by path, then line number. Wiki links inside code (fenced blocks or code spans) are ignored. Duplicate slugs are printed as in `build`. If anything was printed it exits 1; otherwise it prints `ok` and exits 0.

## Notes

- A note is any file whose name ends in `.md`, anywhere under SRC. Files and folders whose name starts with `.` are ignored completely. Every other file is an asset.
- **Front matter.** If the first line of a note is exactly `---`, the lines up to the next line that is exactly `---` are front matter. Each front matter line is `key: value`, split at the first colon, with spaces stripped from both parts. Keys are `title`, `date`, `tags` and `draft`; other keys are ignored. The body is everything after the closing `---`. A note without front matter is all body.
- **title**: the front matter title; if there is none, the text of the first line of the body that starts with `# `; if there is none, the file name without `.md`.
- **date**: a valid date written `YYYY-MM-DD`. Anything else counts as no date.
- **tags**: a comma-separated list. Each tag is stripped and lowercased; empty tags are dropped; a repeated tag is kept once, at its first position.
- **draft**: `true` (in any case) makes the note a draft. A draft gets no page, is not listed anywhere, and a wiki link to it is broken.
- **slug**: the file name without `.md`, lowercased, with every run of characters other than `a-z` and `0-9` replaced by one `-`, and `-` stripped from both ends. An empty result becomes `note`. A note's page is `OUT/<slug>.html`, whatever folder the note is in.

## Pages

A note's page is this, with the parts in braces filled in. Values from the note (title, date, tags) are HTML-escaped.

```
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>{title}</title>
</head>
<body>
<article>
<h1 class="title">{title}</h1>
{date line, if the note has a date}
{tag list, if the note has tags}
{body}
</article>
{backlinks, if any}
</body>
</html>
```

- Date line: `<p class="date">2026-03-04</p>`
- Tag list: `<ul class="tags">`, then one `<li><a href="tags/{tag slug}.html">{tag}</a></li>` per tag in the note's order, then `</ul>`, each on its own line. A tag's slug is made like a note's slug.
- Backlinks: the notes that link to this note with a wiki link that resolves to it (a note's links to itself don't count), each listed once, sorted by title ignoring case:

  ```
  <section class="backlinks">
  <h2>Linked from</h2>
  <ul>
  <li><a href="{slug}.html">{title}</a></li>
  </ul>
  </section>
  ```

### Index and tag pages

- `OUT/index.html` is a page with the title `Notes` (in `<title>` and in `<h1 class="title">`) whose article holds `<ul class="notes">`, one `<li><a href="{slug}.html">{title}</a></li>` per note, and `</ul>`. Notes with a date come first, newest first; notes without a date follow. Notes with the same date, and notes without a date, are sorted by title ignoring case.
- For each tag used by at least one note, `OUT/tags/{tag slug}.html` is a page with the title `Tag: {tag}` that lists the notes with that tag, sorted by title ignoring case, as `<ul class="notes">` with `<li><a href="../{slug}.html">{title}</a></li>`.
- `OUT/tags/index.html` is a page with the title `Tags` that lists every tag, sorted by tag, as `<ul class="tags">` with `<li><a href="{tag slug}.html">{tag}</a> ({number of notes})</li>`.
- When no note has tags, there is no `OUT/tags/` folder.

## Markdown

The body is read line by line and split into blocks. Blocks are written one after another, separated by `\n`.

### Blocks

- **Fenced code.** A line starting with three backticks opens a code block; the rest of that line, stripped, is an optional language. The block ends at the next line starting with three backticks, or at the end of the note. The lines inside are HTML-escaped, joined with `\n` and not formatted in any other way: `<pre><code>...</code></pre>`, or `<pre><code class="language-{language}">...</code></pre>` with a language.
- **Heading.** One to six `#`, a space, then text: `<h2>{text}</h2>` for `## text`, and so on. `#text` with no space is not a heading.
- **Rule.** A body line that is exactly `---` becomes `<hr>`.
- **Quote.** Consecutive lines starting with `>` form one quote. Remove the `>` and one space after it if there is one, strip each line, and join them with one space: `<blockquote><p>{text}</p></blockquote>`.
- **Lists.** Consecutive lines starting with `- ` form `<ul>`, and consecutive lines starting with a number, a dot and a space (`1. `) form `<ol>`. Each item is `<li>{text}</li>` on its own line, with `<ul>`/`<ol>` and the closing tag on their own lines.
- **Blank lines** end the block before them.
- **Paragraph.** Any other run of consecutive lines: strip each line, join them with one space, and write `<p>{text}</p>`.

### Inside a block

Text in headings, quotes, list items and paragraphs is formatted like this:

1. Code spans: text between single backticks becomes `<code>{text}</code>`, HTML-escaped and not formatted further.
2. Everything else is HTML-escaped (`&`, `<`, `>` and `"`), then:
3. `![alt](src)` becomes `<img src="src" alt="alt">`.
4. `[label](url)` becomes `<a href="url">label</a>`.
5. `[[Target]]` and `[[Target|label]]` are wiki links. Target resolves to the note (not a draft) whose title equals Target ignoring case; failing that, the note whose file name without `.md` equals Target ignoring case. A resolved link becomes `<a class="wikilink" href="{slug}.html">{label, or Target}</a>`; a broken one becomes `<span class="broken-link">{label, or Target}</span>`.
6. `**text**` becomes `<strong>text</strong>`.
7. `*text*` becomes `<em>text</em>`.

## Assets

Every asset is copied to the same path under OUT, byte for byte.

## Manifest

`OUT/.notesync.json` is a JSON object with at least:

- `"version": 1`
- `"notes"`: for each note that got a page, keyed by its path relative to SRC with `/` between folders: `{"sha256": "<hex SHA-256 of the note file's bytes>", "page": "<slug>.html"}`
- `"assets"`: for each asset, keyed the same way: the hex SHA-256 of its bytes.

notesync may store more in it, for example the list of generated files.
