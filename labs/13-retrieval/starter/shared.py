# Same as solution/shared.py: nothing to write in this file.
"""What steps 2 to 5 share: the chunks, the questions, and cached rankings."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunk import MAX_TOKENS, chunk_page
from .corpus import load_pages
from .metrics import recall_at_k
from .retrieve import (
    bm25_index,
    bm25_search,
    embed,
    load_embedder,
    vector_search,
    vector_table,
)

SMALL = os.environ.get("FLAB_SMALL") == "1"
DATA = Path("outputs/data")
GOLD = Path(__file__).resolve().parents[1] / "gold" / "questions.jsonl"
TOKENIZER = "BAAI/bge-small-en-v1.5"  # only used to count tokens when chunking
EMBEDDERS = {"bge-small": "BAAI/bge-small-en-v1.5", "qwen3-0.6b": "Qwen/Qwen3-Embedding-0.6B"}
BATCH = {"bge-small": 16, "qwen3-0.6b": 4}  # small batches: this runs on a 16 GB laptop
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
KS = (1, 5, 10, 50)
POOL = 50  # how many results each retriever returns, and how many the re-ranker sees


@dataclass
class Data:
    pages: list[dict]
    chunks: list[dict]
    questions: list[dict]
    chunk_page: list[str]  # the page id of each chunk, by chunk number


def load_questions() -> list[dict]:
    return [json.loads(line) for line in GOLD.read_text().splitlines()]


def _chunker_source() -> str:
    """The chunker's own text, so editing it invalidates the chunk cache."""
    return (Path(__file__).parent / "chunk.py").read_text()


def token_counter():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    tok.model_max_length = 10**9  # counting only; the warning about 512 doesn't apply
    return lambda text: len(tok(text, add_special_tokens=False).input_ids)


def load_data(work: Path) -> Data:
    pages = load_pages(DATA)
    questions = load_questions()
    if SMALL:  # a few questions and their pages, plus some others, so every part runs
        questions = questions[:12]
        gold = {q["gold"] for q in questions}
        pages = [p for p in pages if p["id"] in gold] + [p for p in pages if p["id"] not in gold][
            :40
        ]
    cache = work / "chunks.jsonl"
    key = hashlib.sha256(
        json.dumps([p["id"] for p in pages] + [MAX_TOKENS, TOKENIZER, _chunker_source()]).encode()
    ).hexdigest()[:12]
    if cache.exists() and cache.with_suffix(".key").read_text() == key:
        chunks = [json.loads(line) for line in cache.read_text().splitlines()]
    else:
        count = token_counter()
        chunks = [c for p in pages for c in chunk_page(p, count)]
        work.mkdir(parents=True, exist_ok=True)
        cache.write_text("".join(json.dumps(c) + "\n" for c in chunks))
        cache.with_suffix(".key").write_text(key)
    return Data(pages, chunks, questions, [c["page"] for c in chunks])


def pages_of(data: Data, ranking: list[int]) -> list[str]:
    return [data.chunk_page[i] for i in ranking]


def bm25_rankings(data: Data, k: int = POOL) -> list[list[int]]:
    index = bm25_index([c["text"] for c in data.chunks])
    return bm25_search(index, [q["question"] for q in data.questions], k)


def dense_rankings(data: Data, name: str, device: str, work: Path, k: int = POOL):
    """Rankings from an embedding model; the chunk vectors are cached in `work`."""
    model_id = EMBEDDERS[name]
    key = hashlib.sha256(("".join(c["text"] for c in data.chunks) + model_id).encode()).hexdigest()[
        :12
    ]
    path = work / f"vectors_{name}_{key}.npy"
    model = load_embedder(model_id, device)
    if path.exists():
        vectors = np.load(path)
    else:
        vectors = embed(model, [c["text"] for c in data.chunks], "document", BATCH[name])
        work.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
    table = vector_table(work / f"lancedb_{name}", vectors)
    queries = embed(model, [q["question"] for q in data.questions], "query")
    return vector_search(table, queries, k)


def recalls(data: Data, rankings: list[list[int]], ks=KS) -> dict:
    """Recall at each k, overall and by question type, plus the per-question hits."""
    gold = [q["gold"] for q in data.questions]
    ranked = [pages_of(data, r) for r in rankings]
    out = {"hits": {}, "recall": {}, "by_type": {}}
    types = sorted({q["type"] for q in data.questions})
    for k in ks:
        hits = recall_at_k(ranked, gold, k)
        out["hits"][k] = hits
        out["recall"][k] = sum(hits) / len(hits)
        out["by_type"][k] = {
            t: sum(h for h, q in zip(hits, data.questions, strict=True) if q["type"] == t)
            / sum(q["type"] == t for q in data.questions)
            for t in types
        }
    out["first_rank"] = [
        next((i + 1 for i, p in enumerate(r) if p == g), None)
        for r, g in zip(ranked, gold, strict=True)
    ]
    return out


def print_recalls(label: str, r: dict) -> None:
    cells = " ".join(f"@{k} {r['recall'][k]:>5.1%}" for k in r["recall"])
    print(f"{label:<34} {cells}")


def print_by_type(label: str, r: dict, k: int) -> None:
    cells = " ".join(f"{t} {v:>5.0%}" for t, v in r["by_type"][k].items())
    print(f"  {label:<32} recall@{k} by type: {cells}")


def json_safe(r: dict) -> dict:
    return {
        "recall": {str(k): v for k, v in r["recall"].items()},
        "by_type": {str(k): v for k, v in r["by_type"].items()},
        "hits_at_10": r["hits"].get(10),
        "first_rank_of_gold_page": r["first_rank"],
    }


def final_rankings(data: Data, device: str, work: Path) -> list[list[int]]:
    """The full pipeline: BM25 + bge-small fused by RRF, then re-ranked by the cross-encoder."""
    from sentence_transformers import CrossEncoder

    from .metrics import rrf
    from .retrieve import rerank

    bm25 = bm25_rankings(data)
    dense = dense_rankings(data, "bge-small", device, work)
    ce = CrossEncoder(RERANKER, device=device)
    out = []
    for q, b, d in zip(data.questions, bm25, dense, strict=True):
        fused = rrf([b, d], k=60, top=POOL)
        order = rerank(ce, q["question"], [data.chunks[i]["text"] for i in fused])
        out.append([fused[i] for i in order])
    return out
