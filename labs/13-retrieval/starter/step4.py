# Same as solution/step4.py: nothing to write in this file.
"""Step 4: re-rank the fused top 50 with an open cross-encoder, and measure recall@5.

Run with ./run.sh step4 (a few minutes on an M1 Pro; downloads
cross-encoder/ms-marco-MiniLM-L6-v2, 90 MB, and reuses step 3's vectors if they are
cached). Writes step4_rerank.json.

The fused list is BM25 plus bge-small, chosen before I saw any recall numbers because it
is the smaller model. The cross-encoder only
reorders the 50 chunks it is given, so recall@50 of the fused list caps what it can do.
The last table is the one the course asks for: recall@10 after each part, and the gain
each part added.
"""

from __future__ import annotations

import time

import torch
from sentence_transformers import CrossEncoder

from flab import results_dir, write_result

from .metrics import paired_gain, rrf
from .retrieve import rerank
from .shared import (
    DATA,
    RERANKER,
    SMALL,
    bm25_rankings,
    dense_rankings,
    json_safe,
    load_data,
    print_by_type,
    print_recalls,
    recalls,
)

OUT = results_dir(__package__)
WORK = DATA.parent / "work" / (__package__ or "script")


def main() -> int:
    started = time.perf_counter()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    data = load_data(WORK)
    bm25 = bm25_rankings(data)
    ce = CrossEncoder(RERANKER, device=device)
    queries = [q["question"] for q in data.questions]
    table, result = {}, {"models": {}}
    table["BM25"] = recalls(data, bm25)
    for name in ["bge-small"]:
        dense = dense_rankings(data, name, device, WORK)
        fused = [rrf([b, d], k=60, top=50) for b, d in zip(bm25, dense, strict=True)]
        t = time.perf_counter()
        reranked = []
        for q, ranking in zip(queries, fused, strict=True):
            order = rerank(ce, q, [data.chunks[i]["text"] for i in ranking])
            reranked.append([ranking[i] for i in order])
        seconds = time.perf_counter() - t
        table[f"dense, {name}"] = recalls(data, dense)
        table[f"BM25 + {name}, RRF"] = recalls(data, fused)
        table[f"BM25 + {name}, RRF, re-ranked"] = recalls(data, reranked)
        final = reranked
        print(
            f"\nRe-ranking 50 chunks for each of {len(queries)} questions "
            f"took {seconds:.0f} s on {device}."
        )
        result["models"][name] = {"rerank_seconds": seconds}

    print("\nRecall by stage")
    for label, r in table.items():
        print_recalls(label, r)
    print("\nRecall@10 by question type, and what each part added")
    base = table["BM25"]
    for label, r in table.items():
        print_by_type(label, r, 10)
    print()
    prev = None
    for label in table:
        r = table[label]
        if label == "BM25" or label.startswith("dense"):
            continue
        if prev is not None and label.endswith("re-ranked"):
            g, l_, low, high = paired_gain(table[prev]["hits"][10], r["hits"][10])
            print(
                f"{label}: against {prev} at recall@10, {g} gained, {l_} lost "
                f"({low:+.1%} to {high:+.1%})"
            )
        elif label.endswith("RRF"):
            g, l_, low, high = paired_gain(base["hits"][10], r["hits"][10])
            print(
                f"{label}: against BM25 at recall@10, {g} gained, {l_} lost "
                f"({low:+.1%} to {high:+.1%})"
            )
        prev = label
    main_name = "bge-small"
    fused_label, rr_label = f"BM25 + {main_name}, RRF", f"BM25 + {main_name}, RRF, re-ranked"
    cap = table[fused_label]["recall"][50]
    checks = {
        "the_reranker_never_exceeds_recall_at_50_of_the_fused_list": all(
            table[label]["recall"][5] <= cap + 1e-9
            for label in table
            if label.endswith("re-ranked")
        ),
    }
    if not SMALL:  # with the 12 small-mode questions every recall is already 100%
        checks["reranking_changes_recall_at_5"] = (
            table[rr_label]["recall"][5] != table[fused_label]["recall"][5]
        )
    for name, ok in checks.items():
        print(f"Check {'passed' if ok else 'FAILED'}: {name.replace('_', ' ')}.")
    result["table"] = {label: json_safe(r) for label, r in table.items()}
    result["gain_rerank_vs_fusion"] = dict(
        zip(
            ("gained", "lost", "low", "high"),
            paired_gain(table[fused_label]["hits"][10], table[rr_label]["hits"][10]),
            strict=True,
        )
    )
    result["missed_by_final_pipeline_at_10"] = [
        q["id"] for q, h in zip(data.questions, table[rr_label]["hits"][10], strict=True) if not h
    ]
    result["top3_pages_of_missed_at_10"] = {
        q["id"]: [data.chunk_page[c] for c in final[i][:3]]
        for i, q in enumerate(data.questions)
        if not table[rr_label]["hits"][10][i]
    }
    write_result(
        OUT / "step4_rerank.json",
        {
            "step": "13-retrieval step4",
            "checks": checks,
            **result,
            "seconds": time.perf_counter() - started,
        },
    )
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
