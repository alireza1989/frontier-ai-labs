# Same as solution/step1.py: nothing to write in this file.
"""Step 1: the corpus, and a check on the 100 questions' gold labels.

Run with ./run.sh step1 (about 20 s; downloads the PostgreSQL 18.7 documentation, 4 MB).
Writes step1_corpus.json.

The corpus is the PostgreSQL 18.7 documentation: one page per HTML file. The 100
questions in gold/questions.jsonl were written, with the page that answers each, before
any retrieval code in this lab existed (the git history shows it). This step checks the
labels against the text, not against any retrieval system: the page named for each
question must exist, and the question's evidence phrase must be on it.
"""

from __future__ import annotations

import collections
import hashlib
import re
import statistics
import time

from flab import results_dir, write_result

from .corpus import SHA256, URL
from .shared import DATA, GOLD, SMALL, load_data, token_counter

OUT = results_dir(__package__)


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower())


def main() -> int:
    started = time.perf_counter()
    data = load_data(DATA)
    pages = {p["id"]: norm(p["text"]) for p in data.pages}
    types = collections.Counter(q["type"] for q in data.questions)
    bad = []
    shared_evidence = 0
    for q in data.questions:
        if q["gold"] not in pages:
            bad.append((q["id"], "gold page missing"))
        elif norm(q["evidence"]) not in pages[q["gold"]]:
            bad.append((q["id"], "evidence not on the gold page"))
        elsewhere = sum(
            norm(q["evidence"]) in text for pid, text in pages.items() if pid != q["gold"]
        )
        shared_evidence += elsewhere > 0
    count = token_counter()
    sizes = [count(c["text"]) for c in data.chunks]
    print(
        f"{len(data.pages)} pages, "
        f"{sum(len(p['text']) for p in data.pages) / 1e6:.1f} million characters."
    )
    print(
        f"{len(data.chunks)} chunks of at most 400 tokens (median {statistics.median(sizes):.0f}, "
        f"largest {max(sizes)}), title first."
    )
    print(f"{len(data.questions)} questions: {dict(types)}")
    print(
        f"Gold labels checked against the text: {len(data.questions) - len(bad)} of "
        f"{len(data.questions)} fine."
    )
    print(
        f"{shared_evidence} questions' evidence phrase also appears on at least one other page; "
        "those pages are not counted as hits (see the README)."
    )
    for qid, why in bad:
        print(f"  {qid}: {why}")
    checks = {
        "100_questions_each_with_an_existing_gold_page": len(data.questions)
        == (12 if SMALL else 100)
        and not bad,
        "every_evidence_phrase_is_on_its_gold_page": not bad,
    }
    for name, passed in checks.items():
        print(f"Check {'passed' if passed else 'FAILED'}: {name.replace('_', ' ')}.")
    write_result(
        OUT / "step1_corpus.json",
        {
            "step": "13-retrieval step1",
            "checks": checks,
            "corpus": {
                "source": URL,
                "sha256": SHA256,
                "pages": len(data.pages),
                "characters": sum(len(p["text"]) for p in data.pages),
            },
            "chunks": {
                "n": len(data.chunks),
                "median_tokens": statistics.median(sizes),
                "max_tokens": max(sizes),
            },
            "questions": {
                "n": len(data.questions),
                "by_type": dict(types),
                "file_sha256": hashlib.sha256(GOLD.read_bytes()).hexdigest(),
                "with_evidence_also_on_another_page": shared_evidence,
            },
            "seconds": time.perf_counter() - started,
        },
    )
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
