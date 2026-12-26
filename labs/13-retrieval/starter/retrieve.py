# Same as solution/retrieve.py: nothing to write in this file.
"""The retrieval parts: BM25, dense vectors in LanceDB, and a cross-encoder re-ranker."""

from __future__ import annotations

from pathlib import Path

import numpy as np

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def bm25_index(texts: list[str]):
    """A BM25 index (bm25s) over the chunk texts. Stop words are dropped; no stemming."""
    import bm25s

    index = bm25s.BM25()
    index.index(bm25s.tokenize(texts, stopwords="en", show_progress=False), show_progress=False)
    return index


def bm25_search(index, queries: list[str], k: int) -> list[list[int]]:
    """The k best chunk numbers for each query, best first."""
    import bm25s

    tokens = bm25s.tokenize(queries, stopwords="en", show_progress=False)
    ids, _ = index.retrieve(tokens, k=k, show_progress=False)
    return ids.tolist()


def load_embedder(name: str, device: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device=device)


def embed(model, texts: list[str], kind: str, batch_size: int = 16) -> np.ndarray:
    """Unit-length vectors for "query" or "document" texts.

    Uses the model's own query prompt when it has one (Qwen3-Embedding does); for models
    without one the bge query instruction is added by hand, as bge's model card says.
    """
    import torch

    if kind == "query" and not (model.prompts or {}).get("query"):
        texts = [BGE_QUERY_PREFIX + t for t in texts]
        encode = model.encode
    else:
        encode = model.encode_query if kind == "query" else model.encode_document
    out = encode(texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True)
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return out.astype(np.float32)


def vector_table(db_path: Path, vectors: np.ndarray):
    """A LanceDB table with one row per chunk: its number and its vector."""
    import lancedb

    db = lancedb.connect(str(db_path))
    rows = [{"chunk": i, "vector": v} for i, v in enumerate(vectors)]
    return db.create_table("chunks", data=rows, mode="overwrite")


def vector_search(table, query_vectors: np.ndarray, k: int) -> list[list[int]]:
    """The k nearest chunk numbers (by cosine distance) for each query vector."""
    return [
        [r["chunk"] for r in table.search(q).metric("cosine").limit(k).to_list()]
        for q in query_vectors
    ]


def rerank(model, query: str, texts: list[str]) -> list[int]:
    """Order of `texts` (indices, best first) by the cross-encoder's score for the query."""
    scores = model.predict([(query, t) for t in texts], show_progress_bar=False)
    return [int(i) for i in np.argsort(-np.asarray(scores), kind="stable")]
