# Same as solution/step2.py: nothing to write in this file.
"""Step 2: the keyword baseline. BM25 over chunks of about 400 tokens, with the title first.

Run with ./run.sh step2 (about a minute on a CPU). Writes step2_bm25.json.

Recall@k is the share of the 100 questions whose gold page has a chunk among the top k
results. The index is bm25s 0.3.17 with its default parameters (k1 1.5, b 0.75), English
stop words removed and no stemming. Nothing here was tuned on the questions.
"""

from __future__ import annotations

import time

from flab import results_dir, write_result

from .shared import DATA, bm25_rankings, json_safe, load_data, print_by_type, print_recalls, recalls

OUT = results_dir(__package__)


def main() -> int:
    started = time.perf_counter()
    data = load_data(DATA)
    t = time.perf_counter()
    rankings = bm25_rankings(data)
    search_seconds = time.perf_counter() - t
    r = recalls(data, rankings)
    print(
        f"{len(data.chunks)} chunks, {len(data.questions)} questions; "
        f"index and search took {search_seconds:.1f} s.\n"
    )
    print_recalls("BM25", r)
    for k in (10,):
        print_by_type("BM25", r, k)
    missed = [q for q, h in zip(data.questions, r["hits"][10], strict=True) if not h]
    print(f"\nMissed at 10: {len(missed)} questions.")
    for q in missed[:12]:
        print(f"  {q['id']} ({q['type']}): {q['question']}  [gold {q['gold']}]")
    checks = {"bm25_recall_at_10_is_far_above_chance": r["recall"][10] > 0.3}
    for name, ok in checks.items():
        print(f"Check {'passed' if ok else 'FAILED'}: {name.replace('_', ' ')}.")
    write_result(
        OUT / "step2_bm25.json",
        {
            "step": "13-retrieval step2",
            "checks": checks,
            "bm25": json_safe(r),
            "search_seconds": search_seconds,
            "missed_at_10": [q["id"] for q in missed],
            "seconds": time.perf_counter() - started,
        },
    )
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
