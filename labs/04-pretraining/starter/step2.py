# Same as solution/step2.py: nothing to write in this file.
"""Step 2: the datatrove cleaning pipeline.

Run with ./run.sh step2. Writes step2_pipeline.json to results/ and the cleaned text to
outputs/data/pipeline/ (git ignores it).

Both raw sources go through the same five stages (see pipeline.py): the FineWeb shard
from step 1, and, for comparison, the three Common Crawl WET files. FineWeb is the input of
the "filtered" corpus. The WET text is also what the "unfiltered" twin trains on, but it
goes through the pipeline here only to show how much of raw Common Crawl the stages remove.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from flab import results_dir, write_result

from . import data, pipeline

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"


def split_fineweb(dest: Path, parts: int, limit: int | None) -> None:
    """Cut the one 2 GB parquet file into `parts` files, because datatrove gives each task
    whole files, so one file would be one task on one core."""
    if (dest / "done").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    src = data.DATA / "fineweb" / data.FINEWEB_FILE
    n = pq.ParquetFile(src).metadata.num_rows if limit is None else limit
    per = -(-n // parts)
    writers: dict[int, pq.ParquetWriter] = {}
    seen = 0
    for batch in pq.ParquetFile(src).iter_batches(batch_size=20_000, columns=["text", "id", "url"]):
        for off in range(0, batch.num_rows, 500):
            piece = batch.slice(off, 500)
            if seen >= n:
                break
            piece = piece.slice(0, n - seen)
            i = seen // per
            if i not in writers:
                writers[i] = pq.ParquetWriter(dest / f"part_{i}.parquet", piece.schema)
            writers[i].write_table(pa.Table.from_batches([piece]))
            seen += piece.num_rows
    for w in writers.values():
        w.close()
    (dest / "done").write_text("")


def split_wet(dest: Path, limit: int | None) -> None:
    if (dest / "done").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    for i, rel in enumerate(data.WET_FILES):
        docs = []
        for n, d in enumerate(data.wet_documents(data.DATA / "wet" / Path(rel).name)):
            if limit is not None and n >= limit:
                break
            docs.append({"text": d["text"], "id": f"wet{i}-{n}", "url": d["url"]})
        pq.write_table(pa.Table.from_pylist(docs), dest / f"part_{i}.parquet")
    (dest / "done").write_text("")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--workers",
        type=int,
        default=4,
        help="processes; the Mac also runs other things, so not all cores",
    )
    ap.add_argument("--tasks", type=int, default=8, help="pieces the FineWeb shard is cut into")
    ap.add_argument(
        "--parts",
        type=int,
        default=4,
        help="how many of those pieces to run through the pipeline (the twins need about a third)",
    )
    ap.add_argument("--only", choices=["fineweb", "wet"], default=None)
    args = ap.parse_args()

    limit = 4000 if SMALL else None
    root = data.DATA / ("pipeline_small" if SMALL else "pipeline")
    tasks = 2 if SMALL else args.tasks
    inputs = root / "input"
    parts = min(args.parts, tasks)
    result: dict = {
        "settings": {
            "workers": args.workers,
            "pieces_of_the_shard": tasks,
            "pieces_run": parts,
            "documents_cap": limit,
        }
    }

    for source, n_tasks, prep in [
        ("fineweb", parts, lambda: split_fineweb(inputs / "fineweb", tasks, limit)),
        ("wet", len(data.WET_FILES), lambda: split_wet(inputs / "wet", limit)),
    ]:
        if args.only and args.only != source:
            continue
        t0 = time.perf_counter()
        prep()
        t1 = time.perf_counter()
        reader = pipeline.reader_for(inputs / source, n_tasks if source == "fineweb" else None)
        stages = pipeline.run(source, reader, root, n_tasks, args.workers)
        result[source] = {
            "stages": stages,
            "kept_share": round(stages[-1]["out"] / stages[0]["in"], 4),
            "seconds_split_input": round(t1 - t0, 1),
            "wall_seconds_by_stage": {
                p.name.removeprefix("logs_"): pipeline.stage_wall_seconds(p)
                for p in sorted((root / source).glob("logs_*"))
            },
        }
        print(f"\n{source}: documents at each stage")
        for s in stages:
            print(
                f"  {s['stage']:<48} in {s['in']:>9,}  dropped {s['dropped']:>8,}  "
                f"out {s['out']:>9,}"
            )
    print(write_result(OUT / "step2_pipeline.json", result))


if __name__ == "__main__":
    main()
