# Same as solution/step3.py: nothing to write in this file.
"""Step 3: train the quality classifier, score the cleaned corpus, keep the top 20%.

Run with ./run.sh step3. Writes step3_classifier.json to results/, and the kept documents
to outputs/data/filtered/top20.jsonl.gz.

Labels: the brief has an LLM label 2,000 documents. That costs money, so by default this
step uses the educational scores that FineWeb-Edu published for 56,000 of its pages (made by
Llama-3-70B; the same sort of label, from the same kind of prompt). `./run.sh label` is the
LLM labelling; `--labels llm` trains on its output instead and writes step3_classifier_llm.json
and outputs/data/filtered_llm/, so the annotation run that step 4 uses is not replaced.

1. Train three fastText classifiers on 2,000, 10,000 and 50,000 labelled pages and score
   them on 1,000 held-out labelled pages (so the table says what more labels are worth).
2. Score every page that came out of step 2's pipeline with the biggest one, keep the top
   20%, and write them.
3. Save 20 random pages from the kept 20% and 20 from the lowest-scored 20%, to read.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import time

import orjson
from sklearn.metrics import roc_auc_score

from flab import results_dir, write_result

from . import classifier, data

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"
SIZES = [200, 1000, 5000] if SMALL else [2000, 10_000, 50_000]
HELD_OUT = 200 if SMALL else 1000
KEEP_SHARE = 0.2
WORK = data.DATA / ("classifier_small" if SMALL else "classifier")
FILTERED = data.DATA / ("filtered_small" if SMALL else "filtered")


def load_labelled(source: str) -> tuple[list[dict], list[dict]]:
    """(held-out, pool) of {"text", "label"}. The pool's order is fixed by a seed, so each
    smaller training set is the start of the next bigger one."""
    if source == "llm":
        rows = [
            json.loads(line) for line in (data.DATA / "llm_labels.jsonl").read_text().splitlines()
        ]
        rows = [
            {"text": r["text"], "label": classifier.to_label(r["llm_score"])}
            for r in rows
            if r["llm_score"] is not None
        ]
        held = load_labelled("annotations")[0]
        return held, rows
    rows = [
        {"text": r["text"], "label": classifier.to_label(r["score"])}
        for r in data.parquet_rows(
            data.DATA / "fineweb-edu-llama3-annotations" / data.ANNOTATIONS_FILE, ["text", "score"]
        )
    ]
    random.Random(0).shuffle(rows)
    return rows[:HELD_OUT], rows[HELD_OUT:]


def pages(split: str):
    """Pages that came out of step 2, as dicts, in file order."""
    base = data.DATA / ("pipeline_small" if SMALL else "pipeline") / "fineweb" / "final"
    for path in sorted(base.glob("*.jsonl.gz")):
        with gzip.open(path, "rb") as f:
            for line in f:
                yield orjson.loads(line)


def evaluate(model, held: list[dict]) -> dict:
    scores = [classifier.edu_probability(model, r["text"]) for r in held]
    labels = [r["label"] for r in held]
    return {
        "auc": round(float(roc_auc_score(labels, scores)), 4),
        "accuracy": round(
            sum((s >= 0.5) == bool(y) for s, y in zip(scores, labels, strict=True)) / len(labels), 4
        ),
        "precision_in_top_20_percent": round(
            classifier.precision_at_share(scores, labels, KEEP_SHARE), 4
        ),
        "share_educational_in_held_out": round(sum(labels) / len(labels), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", choices=["annotations", "llm"], default="annotations")
    args = ap.parse_args()
    held, pool = load_labelled(args.labels)
    WORK.mkdir(parents=True, exist_ok=True)
    # LLM labels get their own result file and kept pages, so they don't replace the
    # annotation run that step 4 trains on.
    suffix = "_llm" if args.labels == "llm" else ""
    filtered = FILTERED.with_name(FILTERED.name + suffix)

    sizes = [n for n in SIZES if n <= len(pool)] if args.labels == "annotations" else [len(pool)]
    table, models = [], {}
    for n in sizes:
        t0 = time.perf_counter()
        path = WORK / f"train_{n}.txt"
        classifier.write_training_file(
            path, [r["text"] for r in pool[:n]], [r["label"] for r in pool[:n]]
        )
        model = classifier.train(path)
        models[n] = model
        row = {
            "labelled_pages": n,
            "share_educational_in_training": round(sum(r["label"] for r in pool[:n]) / n, 4),
        }
        row |= evaluate(model, held) | {"seconds": round(time.perf_counter() - t0, 1)}
        table.append(row)
        print(row, flush=True)
    final = models[sizes[-1]]

    # Pass 1 keeps only each page's score (the pages are 2 GB of text, too much to hold at once).
    t0 = time.perf_counter()
    scores = [classifier.edu_probability(final, d["text"]) for d in pages("final")]
    keep = classifier.select_top(scores, KEEP_SHARE)
    cut = min(scores[i] for i in keep)

    # Pass 2 writes the kept pages, and collects the 20 + 20 pages to read.
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    rng = random.Random(1)
    n_pick = 20
    picked = {
        "top": rng.sample(order[: len(order) // 5], n_pick),
        "lowest": rng.sample(order[-(len(order) // 5) :], n_pick),
    }
    wanted = {i for ids in picked.values() for i in ids}
    excerpts: dict[int, dict] = {}
    keep_ids = set(keep)
    filtered.mkdir(parents=True, exist_ok=True)
    kept_words = 0
    with gzip.open(filtered / "top20.jsonl.gz", "wb") as f:
        for i, d in enumerate(pages("final")):
            if i in keep_ids:
                f.write(
                    orjson.dumps({"id": d["id"], "text": d["text"], "score": scores[i]}) + b"\n"
                )
                kept_words += len(d["text"].split())
            if i in wanted:
                excerpts[i] = {
                    "score": round(scores[i], 3),
                    "url": d.get("metadata", {}).get("url", ""),
                    "start": " ".join(d["text"].split())[:240],
                }
    print(
        f"scored {len(scores):,} pages, kept {len(keep):,}, cut at {cut:.3f}, "
        f"{time.perf_counter() - t0:.0f} s",
        flush=True,
    )

    # Sanity check against the FineWeb-Edu pages held out for step 4's evaluation: they all have
    # an educational score of 3 or more, so most should score above the cut.
    edu_path = data.DATA / "eval" / "fineweb_edu_eval.parquet"
    edu_eval = [r["text"] for r in data.parquet_rows(edu_path, ["text"])]
    above = sum(classifier.edu_probability(final, t) >= cut for t in edu_eval) / len(edu_eval)

    top = [excerpts[i] for i in picked["top"]]
    bottom = [excerpts[i] for i in picked["lowest"]]
    for name, group in [("TOP", top), ("LOWEST", bottom)]:
        print(f"\n--- 20 random pages of the {name} 20% ---")
        for g in group:
            print(f"{g['score']:.3f}  {g['start'][:150]}")

    result = {
        "labels": args.labels,
        "held_out_pages": len(held),
        "by_number_of_labels": table,
        "scored_pages": len(scores),
        "kept_pages": len(keep),
        "kept_words": kept_words,
        "score_cut": round(cut, 4),
        "share_of_held_out_fineweb_edu_pages_above_cut": round(above, 4),
        "read_top": top,
        "read_lowest": bottom,
    }
    print(write_result(OUT / f"step3_classifier{suffix}.json", result))


if __name__ == "__main__":
    main()
