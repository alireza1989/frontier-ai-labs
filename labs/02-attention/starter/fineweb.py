# Same as solution/fineweb.py: nothing to write in this file.
"""Tier 2's data: FineWeb-Edu's 10B-token sample, tokenized with GPT-2's tokenizer.

The sample has 14 parquet files at the pinned commit. Training reads files 000, 001, ... in
order until it has enough tokens; every model trains on the start of the same token stream.
The last file (013) is held out: its first documents make the validation stream, and its long
documents (at least 8,192 tokens, by FineWeb-Edu's own `token_count` column) the set for the
loss-by-position test. Documents are separated by GPT-2's <|endoftext|> token.

Tokens are stored as uint16 (GPT-2's largest id is 50,256) in data/tier2/, which git ignores.
With FLAB_SMALL=1 it reads a few row groups of two files over HTTP instead of whole files.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from .tier2 import EOS, SMALL

REPO = "HuggingFaceFW/fineweb-edu"
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"  # pinned so the data can't change
TRAIN_FILES = [f"sample/10BT/{i:03d}_00000.parquet" for i in range(13)]
VAL_FILE = "sample/10BT/013_00000.parquet"
TOKENIZER_REPO = "openai-community/gpt2"
TOKENIZER_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"  # pinned

DATA = Path("data") / ("tier2-small" if SMALL else "tier2")
SMALL_ROW_GROUPS = 2  # FLAB_SMALL: 2 row groups (2,000 documents) per file


def tokenizer():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    path = hf_hub_download(TOKENIZER_REPO, "tokenizer.json", revision=TOKENIZER_REVISION)
    return Tokenizer.from_file(path)


def with_eos(token_lists: Iterable[list[int]]) -> np.ndarray:
    """Concatenate documents' tokens, each followed by <|endoftext|>, as uint16."""
    out = []
    for ids in token_lists:
        out.extend(ids)
        out.append(EOS)
    return np.asarray(out, dtype=np.uint16)


def row_groups(filename: str) -> Iterator[list[str]]:
    """The texts of one parquet file, one row group (1,000 documents) at a time."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem, hf_hub_download

    if SMALL:
        f = HfFileSystem().open(f"datasets/{REPO}@{REVISION}/{filename}", "rb")
        n = SMALL_ROW_GROUPS
    else:
        f = open(hf_hub_download(REPO, filename, repo_type="dataset", revision=REVISION), "rb")
        n = None
    with f:
        pf = pq.ParquetFile(f)
        for i in range(pf.num_row_groups if n is None else n):
            yield pf.read_row_group(i, columns=["text"]).column("text").to_pylist()


def build_train(tok, tokens_needed: int, out: Path) -> dict:
    """Tokenize training files in order until `tokens_needed` tokens are written to `out`.
    Returns what was read. Writes to a temporary file and renames it at the end, so a run that
    stops halfway starts this part again rather than using half a file."""
    tmp = out.with_suffix(".tmp")
    written, files = 0, []
    with open(tmp, "wb") as f:
        for name in TRAIN_FILES:
            files.append(name)
            for texts in row_groups(name):
                arr = with_eos(e.ids for e in tok.encode_batch(texts, add_special_tokens=False))
                f.write(arr.tobytes())
                written += len(arr)
                if written >= tokens_needed:
                    break
            print(f"  {name}: {written:,} tokens so far", flush=True)
            if written >= tokens_needed:
                break
    if written < tokens_needed:
        raise SystemExit(
            f"FineWeb-Edu's sample has {written:,} tokens, fewer than {tokens_needed:,}"
        )
    tmp.replace(out)
    return {"files": files, "tokens": written}


def build_val(tok, val_tokens: int, long_len: int, long_docs: int) -> dict:
    """The validation stream (the first documents of the held-out file, `val_tokens` tokens
    or a little more) and up to `long_docs` long documents, each cut to `long_len` tokens."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem, hf_hub_download

    stream, n_stream, n_stream_docs = [], 0, 0
    long, n_seen = [], 0
    if SMALL:
        f = HfFileSystem().open(f"datasets/{REPO}@{REVISION}/{VAL_FILE}", "rb")
    else:
        f = open(hf_hub_download(REPO, VAL_FILE, repo_type="dataset", revision=REVISION), "rb")
    with f:
        pf = pq.ParquetFile(f)
        groups = range(SMALL_ROW_GROUPS if SMALL else pf.num_row_groups)
        for i in groups:
            table = pf.read_row_group(i, columns=["text", "token_count"])
            texts = table.column("text").to_pylist()
            counts = table.column("token_count").to_pylist()
            if n_stream < val_tokens:
                enc = tok.encode_batch(texts, add_special_tokens=False)
                for e in enc:
                    if n_stream >= val_tokens:
                        break
                    stream.append(e.ids)
                    n_stream += len(e.ids) + 1
                    n_stream_docs += 1
                continue  # documents in the stream's row groups are not reused as long ones
            # FineWeb-Edu's token_count is GPT-2's count too; check it after encoding anyway.
            picks = [t for t, c in zip(texts, counts, strict=True) if c >= long_len]
            n_seen += len(texts)
            for e in tok.encode_batch(picks, add_special_tokens=False):
                if len(e.ids) >= long_len and len(long) < long_docs:
                    long.append(e.ids[:long_len])
            if len(long) >= long_docs:
                break
    (DATA / "val.bin").write_bytes(with_eos(stream).tobytes())
    np.asarray(long, dtype=np.uint16).reshape(-1, long_len).tofile(DATA / "long_docs.bin")
    return {
        "file": VAL_FILE,
        "stream_tokens": n_stream,
        "stream_documents": n_stream_docs,
        "long_documents": len(long),
        "long_document_tokens": long_len,
        "documents_scanned_for_long_ones": n_seen,
    }


def prepare(tokens_needed: int, val_tokens: int, long_len: int, long_docs: int) -> dict:
    """Build (or reuse) the token files; returns their description, also kept in meta.json."""
    DATA.mkdir(parents=True, exist_ok=True)
    meta_path = DATA / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    tok = tokenizer()
    if meta.get("train", {}).get("tokens", 0) < tokens_needed:
        print(f"Tokenizing FineWeb-Edu for {tokens_needed:,} training tokens", flush=True)
        meta["train"] = build_train(tok, tokens_needed, DATA / "train.bin")
        meta_path.write_text(json.dumps(meta, indent=2))
    want_val = {"val_tokens": val_tokens, "long_len": long_len, "long_docs": long_docs}
    if meta.get("val_request") != want_val:
        print("Tokenizing the held-out file", flush=True)
        meta["val"] = build_val(tok, val_tokens, long_len, long_docs)
        meta["val_request"] = want_val
        meta_path.write_text(json.dumps(meta, indent=2))
    meta.update(
        repo=REPO,
        revision=REVISION,
        tokenizer=TOKENIZER_REPO,
        tokenizer_revision=TOKENIZER_REVISION,
    )
    return meta


def sha256(path: Path, n_bytes: int) -> str:
    """The SHA-256 of the first n_bytes of a file."""
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while n_bytes > 0:
            chunk = f.read(min(n_bytes, 1 << 24))
            if not chunk:
                break
            h.update(chunk)
            n_bytes -= len(chunk)
    return h.hexdigest()


def load(name: str) -> np.ndarray:
    return np.memmap(DATA / name, dtype=np.uint16, mode="r")


def long_docs(long_len: int) -> np.ndarray:
    return load("long_docs.bin").reshape(-1, long_len)
