# Same as solution/pipeline.py: nothing to write in this file.
"""The cleaning pipeline of step 2, built from datatrove 0.11.0's own steps.

Order, as in FineWeb's recipe (datatrove's examples/fineweb.py):
  1. language filter (fastText lid.176, English with score 0.65 or more)
  2. Gopher repetition rules
  3. Gopher quality rules
  4. exact duplicates (a hash of the whole text)
  5. near duplicates (MinHash: 5-word shingles, 14 buckets of 8 hashes)

Steps 1 to 3 are one pass per document. Steps 4 and 5 look across documents, so each takes
several passes (signatures, matching, then removal), which datatrove runs as separate stages.
Every stage counts the documents it saw and dropped; those counts are the table of step 2.

datatrove: https://github.com/huggingface/datatrove/tree/v0.11.0
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from datatrove.data import Document
from datatrove.executor import LocalPipelineExecutor
from datatrove.pipeline.dedup import (
    MinhashDedupBuckets,
    MinhashDedupCluster,
    MinhashDedupFilter,
    MinhashDedupSignature,
)
from datatrove.pipeline.dedup.exact_dedup import (
    ExactDedupConfig,
    ExactDedupFilter,
    ExactDedupSignature,
    ExactFindDedups,
)
from datatrove.pipeline.dedup.minhash import MinhashConfig
from datatrove.pipeline.filters import GopherQualityFilter, GopherRepetitionFilter, LanguageFilter
from datatrove.pipeline.readers import JsonlReader, ParquetReader
from datatrove.pipeline.writers import JsonlWriter

FINDER_WORKERS = 2


def doc_text(doc: Document) -> bytes:
    return doc.text.encode("utf-8")


EXACT = ExactDedupConfig(content_getter=doc_text)
MINHASH = MinhashConfig()


def run(source: str, reader, root: Path, tasks: int, workers: int) -> dict:
    """Run every stage on `reader`'s documents. Returns a list of per-stage counts.

    Files go under root/<source>/: `filtered` (after the three per-document filters),
    `exact` (after exact dedup) and `final` (after MinHash), plus a `dropped_*` folder
    for each filter, so a dropped document can be read, and `logs_*` with datatrove's stats.
    """
    base = root / source

    def stage(name: str, steps: list, n_tasks: int, depends=None) -> LocalPipelineExecutor:
        return LocalPipelineExecutor(
            pipeline=steps,
            tasks=n_tasks,
            workers=min(workers, n_tasks),
            logging_dir=str(base / f"logs_{name}"),
            depends=depends,
            start_method="spawn",
        )

    def dropped(name: str) -> JsonlWriter:
        return JsonlWriter(str(base / f"dropped_{name}"))

    stage(
        "filters",
        [
            reader,
            LanguageFilter(
                languages=["en"], language_threshold=0.65, exclusion_writer=dropped("language")
            ),
            GopherRepetitionFilter(exclusion_writer=dropped("gopher_repetition")),
            GopherQualityFilter(exclusion_writer=dropped("gopher_quality")),
            JsonlWriter(str(base / "filtered")),
        ],
        tasks,
    ).run()

    sig = stage(
        "exact_sig",
        [
            JsonlReader(str(base / "filtered")),
            ExactDedupSignature(str(base / "exact_sigs"), EXACT, finder_workers=FINDER_WORKERS),
        ],
        tasks,
    )
    find = stage(
        "exact_find",
        [ExactFindDedups(str(base / "exact_sigs"), str(base / "exact_dups"), EXACT)],
        FINDER_WORKERS,
        depends=sig,
    )
    stage(
        "exact_filter",
        [
            JsonlReader(str(base / "filtered")),
            ExactDedupFilter(
                str(base / "exact_dups"), EXACT, exclusion_writer=dropped("exact_dup")
            ),
            JsonlWriter(str(base / "exact")),
        ],
        tasks,
        depends=find,
    ).run()

    sig = stage(
        "mh_sig",
        [JsonlReader(str(base / "exact")), MinhashDedupSignature(str(base / "mh_sigs"), MINHASH)],
        tasks,
    )
    buckets = stage(
        "mh_buckets",
        [MinhashDedupBuckets(str(base / "mh_sigs"), str(base / "mh_buckets"), config=MINHASH)],
        MINHASH.num_buckets,
        depends=sig,
    )
    cluster = stage(
        "mh_cluster",
        [MinhashDedupCluster(str(base / "mh_buckets"), str(base / "mh_clusters"), config=MINHASH)],
        1,
        depends=buckets,
    )
    stage(
        "mh_filter",
        [
            JsonlReader(str(base / "exact")),
            MinhashDedupFilter(str(base / "mh_clusters"), exclusion_writer=dropped("minhash")),
            JsonlWriter(str(base / "final")),
        ],
        tasks,
        depends=cluster,
    ).run()
    return stage_counts(base)


# (folder with datatrove's stats, a piece of the step's name in stats.json, label in the table)
STAGES = [
    ("logs_filters", "Language ID", "language filter (English, score 0.65 or more)"),
    ("logs_filters", "Gopher Repetition", "Gopher repetition rules"),
    ("logs_filters", "Gopher Quality", "Gopher quality rules"),
    ("logs_exact_filter", "exact-deduplication", "exact duplicates"),
    ("logs_mh_filter", "MinHash", "MinHash near duplicates"),
]


def read_stats(logs: Path) -> list[dict]:
    """datatrove's merged stats of one executor: a list of {"name", "stats": {...}} per step."""
    merged = logs / "stats.json"
    if not merged.exists():
        # datatrove writes this file when the whole stage finishes in one go. If the stage was
        # stopped and resumed (completed tasks are skipped), merge the tasks' own files, as its
        # LocalPipelineExecutor does at the end of run().
        from datatrove.utils.stats import PipelineStats

        total = PipelineStats()
        for task in sorted((logs / "stats").glob("*.json")):
            total = total + PipelineStats.from_json(json.loads(task.read_text()))
        with merged.open("w") as f:
            total.save_to_disk(f)
    return json.loads(merged.read_text())


def count(value) -> int:
    """A counter in stats.json: a plain number for one task, {"total": ..., "n": ...} once the
    tasks of a stage are added together."""
    return int(value["total"] if isinstance(value, dict) else value)


def stage_counts(base: Path) -> list[dict]:
    """Documents in, dropped and out of each stage, in order."""
    rows = []
    for folder, key, label in STAGES:
        step = next(s for s in read_stats(base / folder) if key in s["name"])
        stats = step["stats"]
        total, gone = count(stats["total"]), count(stats.get("dropped", 0))
        rows.append({"stage": label, "in": total, "dropped": gone, "out": total - gone})
    return rows


def stage_wall_seconds(logs: Path) -> float:
    """Wall-clock seconds one stage took: from the first line of its task logs to the last
    task's completion marker. Read from datatrove's own files, so it is right even if the
    pipeline was stopped and resumed (a completed stage is not run again)."""
    stamp = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
    starts = []
    for log in (logs / "logs").glob("task_*.log"):
        m = stamp.match(log.read_text(errors="replace")[:40])
        if m:
            starts.append(datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp())
    ends = [p.stat().st_mtime for p in (logs / "completions").glob("*")]
    return round(max(ends) - min(starts), 1) if starts and ends else 0.0


def reader_for(folder: Path, parts: int | None = None, limit: int = -1):
    """A parquet reader over the input pieces part_0 to part_<parts-1> (all of them if None).
    Task i reads piece i, so a smaller `parts` is the first pieces of the same split."""
    pattern = (
        "*.parquet"
        if parts is None
        else "part_[" + "".join(str(i) for i in range(parts)) + "].parquet"
    )
    return ParquetReader(str(folder), glob_pattern=pattern, limit=limit)
