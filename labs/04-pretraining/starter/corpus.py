# Same as solution/corpus.py: nothing to write in this file.
"""Tier 1's corpus: Tier 0's filtering at a larger scale, rebuilt on the GPU machine.

Steps 6 to 8 need about 2.1 B tokens of filtered text (the 105 M model of step 7 alone trains on
that many; every model trains on the start of the same token file). Tier 0 filtered half of one
FineWeb shard; this module repeats its recipe on as many shards of the same crawl as it takes:

1. Download FineWeb shards of CC-MAIN-2024-10 at the commit pinned in data.py (2.15 GB each).
2. Train Tier 0's fastText classifier on 50,000 of FineWeb-Edu's published labels (step 3's
   recipe and code) and keep the top 20% of each shard by its score (classifier.select_top).
3. Train a 16,384-token byte-level BPE on the kept pages of the first shard (Tier 0's
   twins.train_tokenizer), then tokenize every kept page into one file, the pages of each shard
   in a seeded random order. The first 5,000 kept pages of shard 0 are held out as the fixed
   validation set of every Tier 1 model.

What differs from Tier 0: by default the datatrove stages of step 2 are not run. In Tier 0 they
removed 1.3% of FineWeb's pages (FineWeb already went through filters of the same kinds and a
MinHash deduplication), and they were the slow part: about 35 minutes for half a shard on my Mac.
At ten shards that would be many hours of a GPU machine's CPU time, by my estimate. The
classifier, which does nearly all of the filtering, runs in a few minutes a shard. `--datatrove`
runs the three per-page filters of step 2 before the classifier anyway (slow; see the README).

Everything goes under outputs/data/tier1/ (git ignores it). A manifest records which shards are
finished, so a stopped run picks up where it was.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Iterator
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import classifier, data, twins
from .scaling import SMALL, VOCAB

WORK = data.DATA / ("tier1_small" if SMALL else "tier1")
CRAWL_FILES = [f"data/CC-MAIN-2024-10/000_{i:05d}.parquet" for i in range(50)]
KEEP_SHARE = 0.2
LABELS = 5000 if SMALL else 50_000
SMALL_SHARD_PAGES = 20_000  # FLAB_SMALL=1 reads this many pages of each shard through the Hub
VAL_PAGES = 300 if SMALL else 5000
VAL_TOKENS = 200_000 if SMALL else 4_000_000
TOKENIZER_PAGES = 60_000
EDU_EVAL_DOCS = 3000
SEED = 0


def manifest_path() -> Path:
    return WORK / "corpus.json"


def read_manifest() -> dict:
    p = manifest_path()
    return json.loads(p.read_text()) if p.exists() else {"shards": [], "train_tokens": 0}


def write_manifest(m: dict) -> None:
    tmp = manifest_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(m, indent=1))
    tmp.replace(manifest_path())


# ---- 1. shards -------------------------------------------------------------------------------


def fetch_shard(i: int) -> Path:
    """Shard i of the crawl, downloaded once. With FLAB_SMALL=1, only its first pages, read
    through the Hub one row group at a time (parquet allows that) instead of all 2 GB."""
    from . import step1

    if not SMALL:
        return step1.hub(data.FINEWEB, CRAWL_FILES[i])
    dest = WORK / "shards_small" / Path(CRAWL_FILES[i]).name
    if dest.exists():
        return dest
    from huggingface_hub import HfFileSystem

    name, revision = data.FINEWEB
    with HfFileSystem().open(f"datasets/{name}@{revision}/{CRAWL_FILES[i]}", "rb") as f:
        pf = pq.ParquetFile(f)
        tables, rows = [], 0
        for g in range(pf.num_row_groups):
            tables.append(pf.read_row_group(g, columns=["text", "id"]))
            rows += tables[-1].num_rows
            if rows >= SMALL_SHARD_PAGES:
                break
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.concat_tables(tables).slice(0, SMALL_SHARD_PAGES), dest)
    return dest


# ---- 2. classifier and the top 20% -----------------------------------------------------------


def train_classifier() -> dict:
    """Step 3's classifier, trained on LABELS of FineWeb-Edu's labels and scored on the same
    held-out pages as step 3. Saved to WORK/classifier.bin; returns its scores."""
    from . import step1, step3

    info_path = WORK / "classifier.json"
    if info_path.exists():
        return json.loads(info_path.read_text())
    step1.hub(data.ANNOTATIONS, data.ANNOTATIONS_FILE)
    held, pool = step3.load_labelled("annotations")
    pool = pool[:LABELS]
    WORK.mkdir(parents=True, exist_ok=True)
    train_file = WORK / "classifier_train.txt"
    classifier.write_training_file(
        train_file, [r["text"] for r in pool], [r["label"] for r in pool]
    )
    model = classifier.train(train_file, threads=os.cpu_count() or 2)
    model.save_model(str(WORK / "classifier.bin"))
    info = {"labelled_pages": len(pool)} | step3.evaluate(model, held)
    info_path.write_text(json.dumps(info))
    print(f"classifier: {info}", flush=True)
    return info


def keep_top(args: tuple[str, str, str, bool]) -> dict:
    """Score every page of one shard, keep the top KEEP_SHARE, write them to `dest` (parquet with
    text, id and score) and the counts to `dest` with .json. Runs in a worker process, one shard
    each. Two passes over the file, so only the scores are held in memory, not 2 GB of text."""
    src, dest, model_path, use_datatrove = args
    import fasttext

    model = fasttext.load_model(model_path)
    rows = data.parquet_rows(Path(src), ["text", "id"])
    if use_datatrove:
        rows = datatrove_filters(rows)
    ids, scores = [], []
    for r in rows:
        ids.append(r["id"])
        scores.append(classifier.edu_probability(model, r["text"]))
    keep = classifier.select_top(scores, KEEP_SHARE)
    kept = {ids[i]: scores[i] for i in keep}

    tmp = Path(dest).with_suffix(".tmp")
    schema = pa.schema([("text", pa.string()), ("id", pa.string()), ("score", pa.float64())])
    with pq.ParquetWriter(tmp, schema) as w:
        for batch in pq.ParquetFile(src).iter_batches(batch_size=20_000, columns=["text", "id"]):
            out = [r | {"score": kept[r["id"]]} for r in batch.to_pylist() if r["id"] in kept]
            if out:
                w.write_table(pa.Table.from_pylist(out, schema=schema))
    stats = {
        "pages": pq.ParquetFile(src).metadata.num_rows,
        "after_datatrove": len(ids) if use_datatrove else None,
        "kept": len(keep),
        "score_cut": round(min(scores[i] for i in keep), 4),
    }
    # The counts first: the kept file existing is what marks the shard as done.
    Path(dest).with_suffix(".json").write_text(json.dumps(stats))
    tmp.replace(dest)
    return stats


def datatrove_filters(rows: Iterator[dict]) -> Iterator[dict]:
    """Step 2's three per-page filters (language, Gopher repetition, Gopher quality) on a stream
    of pages, in-process. The deduplication stages are not run here."""
    from datatrove.data import Document
    from datatrove.pipeline.filters import (
        GopherQualityFilter,
        GopherRepetitionFilter,
        LanguageFilter,
    )

    docs = (Document(text=r["text"], id=r["id"]) for r in rows)
    for f in (
        LanguageFilter(languages=["en"], language_threshold=0.65),
        GopherRepetitionFilter(),
        GopherQualityFilter(),
    ):
        docs = f.run(docs)
    return ({"text": d.text, "id": d.id} for d in docs)


# ---- 3. tokenizer and token files ------------------------------------------------------------


def kept_path(i: int) -> Path:
    return WORK / "kept" / f"shard_{i:05d}.parquet"


def shuffled_pages(i: int) -> list[str]:
    """The kept pages of shard i in their seeded random order (the order they are tokenized in)."""
    texts = [r["text"] for r in data.parquet_rows(kept_path(i), ["text"])]
    random.Random(SEED + i).shuffle(texts)
    return texts


def train_pages() -> Iterator[str]:
    """The training pages in the order train.bin holds them: shard by shard, each in its seeded
    order, without shard 0's validation pages."""
    for row in read_manifest()["shards"]:
        pages = shuffled_pages(row["shard"])
        yield from pages[VAL_PAGES:] if row["shard"] == 0 else pages


def tokenizer():
    from tokenizers import Tokenizer

    path = WORK / "tokenizer.json"
    if not path.exists():
        twins.train_tokenizer(
            iter(shuffled_pages(0)[VAL_PAGES : VAL_PAGES + TOKENIZER_PAGES]), path, VOCAB
        )
    return Tokenizer.from_file(str(path))


def encode(tok, texts: list[str]) -> list[np.ndarray]:
    """Token arrays, each page ending with the end-of-text token, in batches of 2,000 pages."""
    out: list[np.ndarray] = []
    for start in range(0, len(texts), 2000):
        out += twins.encode_docs(tok, texts[start : start + 2000])
    return out


def append_shard(tok, i: int, manifest: dict) -> dict:
    """Tokenize shard i's kept pages and append them to train.bin. Shard 0 also gives the
    validation pages. train.bin is first cut back to the length the manifest records, so a
    shard half-written before a crash is not counted twice."""
    pages = shuffled_pages(i)
    if i == 0:
        val = np.concatenate(encode(tok, pages[:VAL_PAGES]))[:VAL_TOKENS]
        val.tofile(WORK / "val.bin")
        pages = pages[VAL_PAGES:]
    arrays = encode(tok, pages)
    path = WORK / "train.bin"
    path.touch()
    with path.open("r+b") as f:
        f.truncate(manifest["train_tokens"] * 2)  # uint16: two bytes a token
        f.seek(0, 2)
        for a in arrays:
            f.write(a.tobytes())
    n = int(sum(len(a) for a in arrays))
    return {"pages_tokenized": len(pages), "tokens": n}


def edu_eval_tokens(tok) -> Path:
    """Tier 0's 3,000 FineWeb-Edu pages from another crawl, as a second held-out set."""
    from . import step1

    dest = WORK / "edu_eval.bin"
    if not dest.exists():
        texts = [
            r["text"] for r in data.parquet_rows(step1.edu_eval_sample(EDU_EVAL_DOCS), ["text"])
        ]
        np.concatenate(encode(tok, texts)).tofile(dest)
    return dest


def prepare(tokens_needed: int, workers: int | None = None, use_datatrove: bool = False) -> dict:
    """Make sure train.bin holds at least `tokens_needed` tokens, processing shards in order
    until it does. Returns the manifest (with the classifier's scores and the timings)."""
    WORK.mkdir(parents=True, exist_ok=True)
    m = read_manifest()
    if m["train_tokens"] >= tokens_needed and (WORK / "val.bin").exists():
        return m
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    t0 = time.perf_counter()
    m["classifier"] = train_classifier()
    i = len(m["shards"])
    tok = None
    while m["train_tokens"] < tokens_needed:
        # How many more shards it takes, from the tokens per shard so far (one, at first).
        per = m["train_tokens"] / len(m["shards"]) if m["shards"] else None
        more = 1 if per is None else -(-(tokens_needed - m["train_tokens"]) // int(per))
        batch = list(range(i, i + max(1, min(more, workers))))
        if batch[-1] >= len(CRAWL_FILES):
            raise SystemExit("ran out of listed shards; add more to CRAWL_FILES")
        t1 = time.perf_counter()
        srcs = [fetch_shard(j) for j in batch]
        t2 = time.perf_counter()
        kept_path(0).parent.mkdir(parents=True, exist_ok=True)
        todo = [
            (str(src), str(kept_path(j)), str(WORK / "classifier.bin"), use_datatrove)
            for src, j in zip(srcs, batch, strict=True)
            if not kept_path(j).exists()
        ]
        if todo:
            with get_context("spawn").Pool(min(workers, len(todo))) as pool:
                pool.map(keep_top, todo)
        t3 = time.perf_counter()
        tok = tok or tokenizer()
        for j in batch:
            row = {"shard": j, "file": CRAWL_FILES[j]}
            row |= json.loads(kept_path(j).with_suffix(".json").read_text())
            row |= append_shard(tok, j, m)
            m["train_tokens"] += row["tokens"]
            m["shards"].append(row)
            write_manifest(m)
            print(f"shard {j}: {row}", flush=True)
        t4 = time.perf_counter()
        m.setdefault("seconds", []).append(
            {
                "shards": batch,
                "download": round(t2 - t1, 1),
                "score_and_keep": round(t3 - t2, 1),
                "tokenize": round(t4 - t3, 1),
            }
        )
        i = batch[-1] + 1
    m["val_tokens"] = int((WORK / "val.bin").stat().st_size // 2)
    m["datatrove_filters"] = use_datatrove
    m["revision"] = data.FINEWEB[1]
    m["seconds_this_session"] = round(time.perf_counter() - t0, 1)
    write_manifest(m)
    return m


def load(name: str) -> np.ndarray:
    """A token file of WORK as a read-only memory map (the training file is several GB)."""
    return np.memmap(WORK / name, dtype=np.uint16, mode="r")


def eval_sets() -> dict[str, np.ndarray]:
    """The held-out sets every Tier 1 model is scored on at the end, besides val.bin."""
    edu_eval_tokens(tokenizer())
    return {"fineweb_edu": load("edu_eval.bin")}
