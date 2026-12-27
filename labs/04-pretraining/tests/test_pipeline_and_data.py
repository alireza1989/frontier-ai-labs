"""Reading Common Crawl WET files, and turning datatrove's stats files into the stage table."""

import gzip
import json

import pytest

pytestmark = pytest.mark.cpu


def wet_record(text: str, url: str, kind: str = "conversion") -> bytes:
    body = text.encode()
    lines = [
        "WARC/1.0",
        f"WARC-Type: {kind}",
        f"WARC-Target-URI: {url}",
        f"Content-Length: {len(body)}",
    ]
    head = "\r\n".join(lines) + "\r\n\r\n"
    return head.encode() + body + b"\r\n\r\n"


def test_wet_reader_yields_the_conversion_records_only(data, tmp_path):
    path = tmp_path / "x.warc.wet.gz"
    with gzip.open(path, "wb") as f:
        f.write(wet_record("the file's own header", "", kind="warcinfo"))
        f.write(wet_record("first page\nwith two lines", "http://a.example/"))
        f.write(wet_record("second page", "http://b.example/"))
    docs = list(data.wet_documents(path))
    assert [d["url"] for d in docs] == ["http://a.example/", "http://b.example/"]
    assert docs[0]["text"] == "first page\nwith two lines"


def test_stage_counts_read_datatrove_stats(pipeline, tmp_path):
    def step(name, **stats):
        return {"name": name, "stats": stats}

    def write(folder, steps):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "stats.json").write_text(json.dumps(steps))

    write(
        "logs_filters",
        [
            step("🔻 - FILTER: 🌍 Language ID", total=100, forwarded=80, dropped=20),
            step("🔻 - FILTER: 👯 Gopher Repetition", total=80, forwarded=70, dropped=10),
            step("🔻 - FILTER: 🥇 Gopher Quality", total=70, forwarded=60, dropped=10),
        ],
    )
    write(
        "logs_exact_filter",
        [step("🫂 - DEDUPS: 💥 exact-deduplication stage 3", total=60, forwarded=59, dropped=1)],
    )
    write(
        "logs_mh_filter",
        [step("🫂 - DEDUP: 🎯 MinHash stage 4", total=59, forwarded=50, dropped=9)],
    )
    rows = pipeline.stage_counts(tmp_path)
    assert [r["in"] for r in rows] == [100, 80, 70, 60, 59]
    assert [r["dropped"] for r in rows] == [20, 10, 10, 1, 9]
    assert rows[-1]["out"] == 50
    assert all(r["in"] - r["dropped"] == r["out"] for r in rows)
    # each stage starts with what the one before it kept
    assert all(a["out"] == b["in"] for a, b in zip(rows, rows[1:], strict=False))
