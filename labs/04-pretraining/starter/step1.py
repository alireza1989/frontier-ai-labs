# Same as solution/step1.py: nothing to write in this file.
"""Step 1: get raw text.

Run with ./run.sh step1. Writes step1_raw_text.json to results/.

Downloads, into outputs/data/ (git ignores it):
  - one FineWeb shard (about 1M documents): the input of the filtering pipeline,
  - three Common Crawl WET files of the same crawl: the "unfiltered" text, which is plain
    text per page, so there is no HTML to extract (the brief's check),
  - 3,000 documents of FineWeb-Edu from a different crawl: the held-out evaluation sample,
  - one of eight files of FineWeb-Edu's LLM annotations: free stand-in labels for step 3,
  - HellaSwag's validation set, for step 4 and the leak check of step 5.
"""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download

from flab import results_dir, write_result

from . import data

OUT = results_dir(__package__)
EVAL_DOCS = 3000


def hub(repo: tuple[str, str], filename: str) -> Path:
    """Download one file of a pinned dataset (resumes, and skips a file already there)."""
    name, revision = repo
    local = data.DATA / name.split("/")[1]
    return Path(
        hf_hub_download(name, filename, repo_type="dataset", revision=revision, local_dir=local)
    )


def download(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)
    return dest


def edu_eval_sample(n_docs: int) -> Path:
    """The first n_docs documents of a FineWeb-Edu file, read through the Hub without
    downloading the whole 2 GB file (parquet can be read one row group at a time)."""
    dest = data.DATA / "eval" / "fineweb_edu_eval.parquet"
    if dest.exists():
        return dest
    name, revision = data.FINEWEB_EDU
    fs = HfFileSystem()
    with fs.open(f"datasets/{name}@{revision}/{data.EDU_EVAL_FILE}", "rb") as f:
        pf = pq.ParquetFile(f)
        tables, rows = [], 0
        for i in range(pf.num_row_groups):
            t = pf.read_row_group(i, columns=["text", "id", "url", "score"])
            tables.append(t)
            rows += t.num_rows
            if rows >= n_docs:
                break
    import pyarrow as pa

    table = pa.concat_tables(tables).slice(0, n_docs)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dest)
    return dest


def main() -> None:
    t0 = time.perf_counter()
    files: dict[str, dict] = {}

    def record(key: str, path: Path, **extra) -> None:
        files[key] = {"file": path.name, "bytes": path.stat().st_size, **extra}
        print(f"{key}: {path.name}, {path.stat().st_size / 1e6:.0f} MB", flush=True)

    p = hub(data.FINEWEB, data.FINEWEB_FILE)
    record(
        "fineweb_shard", p, documents=pq.ParquetFile(p).metadata.num_rows, revision=data.FINEWEB[1]
    )

    wet_docs = 0
    for i, rel in enumerate(data.WET_FILES):
        p = download(data.CC_BASE + rel, data.DATA / "wet" / Path(rel).name)
        n = sum(1 for _ in data.wet_documents(p))
        wet_docs += n
        record(f"wet_file_{i}", p, documents=n)

    p = edu_eval_sample(EVAL_DOCS)
    record(
        "fineweb_edu_eval_sample",
        p,
        documents=pq.ParquetFile(p).metadata.num_rows,
        source=data.EDU_EVAL_FILE,
        revision=data.FINEWEB_EDU[1],
    )

    p = hub(data.ANNOTATIONS, data.ANNOTATIONS_FILE)
    record(
        "llm_annotations",
        p,
        documents=pq.ParquetFile(p).metadata.num_rows,
        revision=data.ANNOTATIONS[1],
    )

    p = hub(data.HELLASWAG, data.HELLASWAG_FILE)
    record(
        "hellaswag_validation",
        p,
        documents=pq.ParquetFile(p).metadata.num_rows,
        revision=data.HELLASWAG[1],
    )

    result = {
        "note": (
            "seconds counts the downloads of this run only; the FineWeb shard was already on disk "
            "from an earlier run that stopped at the evaluation sample"
        ),
        "files": files,
        "wet_documents_total": wet_docs,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    print(write_result(OUT / "step1_raw_text.json", result))


if __name__ == "__main__":
    main()
