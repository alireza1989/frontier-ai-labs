# Same as solution/data.py: nothing to write in this file.
"""Where the data lives, which exact files this lab uses, and small readers for them.

Everything downloaded or built goes under outputs/data/, which git ignores. Each Hugging Face
dataset is pinned to the commit that was `main` on 27 December 2026, so a later change to
a dataset repo cannot change the results.
"""

from __future__ import annotations

import gzip
from collections.abc import Iterator
from pathlib import Path

import orjson
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "data"

# Pinned dataset commits.
FINEWEB = ("HuggingFaceFW/fineweb", "9bb295ddab0e05d785b879661af7260fed5140fc")
FINEWEB_EDU = ("HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9")
ANNOTATIONS = (
    "HuggingFaceFW/fineweb-edu-llama3-annotations",
    "72df4c92fb1b48beceb16016e8f695ec40a6c3a5",
)
HELLASWAG = ("Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76")

# The raw material. The pipeline's input is one FineWeb shard of the 2024-10 crawl. The
# evaluation sample comes from FineWeb-Edu's 2023-50 crawl, so no evaluation document is
# in the training shard, and FineWeb deduplicates inside a crawl, not across crawls.
FINEWEB_FILE = "data/CC-MAIN-2024-10/000_00000.parquet"
EDU_EVAL_FILE = "data/CC-MAIN-2023-50/train-00000-of-00030.parquet"
ANNOTATIONS_FILE = "data/train-00000-of-00008.parquet"
HELLASWAG_FILE = "data/validation-00000-of-00001.parquet"

CC_BASE = "https://data.commoncrawl.org/"
# The first WET files of the same 2024-10 crawl (its wet.paths.gz lists them in this order).
WET_FILES = [
    f"crawl-data/CC-MAIN-2024-10/segments/1707947473347.0/wet/CC-MAIN-20240220211055-20240221001055-0000{i}.warc.wet.gz"
    for i in range(3)
]


def wet_documents(path: Path) -> Iterator[dict]:
    """Yield {"text", "url"} for each page in a Common Crawl WET file.

    A WET file is a gzip of WARC records. A page's record is a block of headers, a blank
    line, then the text; the `conversion` records hold the page text. Reading it by hand
    keeps this readable and has no dependency; datatrove's WarcReader (step 2) reads the same files.
    """
    with gzip.open(path, "rb") as f:
        headers: dict[str, str] = {}
        while True:
            line = f.readline()
            if not line:
                return
            line = line.strip()
            if line == b"WARC/1.0":
                headers = {}
                while True:
                    h = f.readline().strip()
                    if not h:
                        break
                    k, _, v = h.decode("utf-8", "replace").partition(":")
                    headers[k.strip().lower()] = v.strip()
                body = f.read(int(headers.get("content-length", 0)))
                if headers.get("warc-type") == "conversion":
                    yield {
                        "text": body.decode("utf-8", "replace"),
                        "url": headers.get("warc-target-uri", ""),
                    }


def parquet_rows(path: Path, columns: list[str], batch_size: int = 20_000) -> Iterator[dict]:
    """Yield rows of a parquet file as dicts, a batch at a time (the files are 2 GB)."""
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=columns):
        yield from batch.to_pylist()


def read_jsonl_gz(path: Path) -> Iterator[dict]:
    with gzip.open(path, "rb") as f:
        for line in f:
            yield orjson.loads(line)


ARMS = ["filtered", "unfiltered"]


def corpus_docs(arm: str, small: bool = False) -> Iterator[dict]:
    """The pages of one twin's corpus: the top 20% of step 3's scored pages ("filtered"), or
    every page of the raw WET files ("unfiltered")."""
    if arm == "filtered":
        yield from read_jsonl_gz(
            DATA / ("filtered_small" if small else "filtered") / "top20.jsonl.gz"
        )
    else:
        for rel in WET_FILES[: 1 if small else None]:
            yield from wet_documents(DATA / "wet" / Path(rel).name)
