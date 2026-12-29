# Same as solution/label.py: nothing to write in this file.
"""Label documents with a cheap LLM: "is this page educational?" on a 0 to 5 scale.

Status: ran on 29 December 2026 with claude-haiku-5-5 ($0.18). It calls a paid API, so it
needs `--model`.
Run: ./run.sh label --model claude-haiku-5-5   (add --dry-run for the estimated cost, no API call)

This is the brief's labelling step. Step 3 works without it, using the LLM scores FineWeb-Edu
published for its own pages (see NOTES.md). `./run.sh step3 --labels llm` trains the
classifier on this step's 2,000 labels instead.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re

from flab import results_dir, write_result

from . import data
from .llm import LLM, FakeLLM, Meter

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"
LABELS = data.DATA / "llm_labels.jsonl"
N_DOCS = 20 if SMALL else 2000
MAX_TOKENS = 1000
PAGE_CHARS = 1500  # the start of the page; about 400 tokens

PROMPT = """You are rating web pages for a school curriculum project.

Rate how useful the web page below is for teaching a student, from 0 to 5:
0 = no educational value (ads, spam, shop listings, navigation only)
1 = a little: some facts, but mixed with promotion or noise
2 = some educational content, not organised for learning
3 = clearly useful for teaching: explains a topic, even if it has some noise
4 = well suited to a classroom: clear, organised, accurate
5 = excellent: like a good textbook chapter

Reply with only the number.

Page:
{page}"""


def build_messages(text: str) -> list[dict]:
    return [{"role": "user", "content": PROMPT.format(page=text[:PAGE_CHARS])}]


def parse_score(reply: str) -> int | None:
    """The 0 to 5 score in a reply, or None if there is none."""
    m = re.search(r"\b([0-5])\b", reply)
    return int(m.group(1)) if m else None


def sample_documents(n: int, seed: int = 0) -> list[dict]:
    """n random documents of the cleaned FineWeb shard (step 2's output)."""
    import gzip

    files = sorted(
        (data.DATA / ("pipeline_small" if SMALL else "pipeline") / "fineweb" / "final").glob(
            "*.jsonl.gz"
        )
    )
    rng = random.Random(seed)
    docs = []
    for path in files:
        with gzip.open(path, "rt") as f:
            for line in f:
                if rng.random() < 0.01:
                    docs.append(json.loads(line))
    rng.shuffle(docs)
    return docs[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        help="a litellm model id, such as claude-haiku-5-5; its API key must be in the environment",
    )
    ap.add_argument("--budget-usd", type=float, default=1.0, help="stop if the spend passes this")
    ap.add_argument("--dry-run", action="store_true", help="estimate the cost, call no API")
    args = ap.parse_args()

    docs = sample_documents(N_DOCS)
    if args.dry_run:
        fake = FakeLLM(lambda m: "3")
        for d in docs:
            fake.complete(build_messages(d["text"]))
        # Output is a guess: the number itself, plus whatever thinking the model chooses to do
        # (assumed 200 tokens a page; the cap is MAX_TOKENS).
        in_tok, out_tok = fake.prompt_chars / 4, fake.calls * 200
        import litellm

        info = litellm.model_cost.get(args.model or "claude-haiku-5-5", {})
        cost = in_tok * info.get("input_cost_per_token", 0) + out_tok * info.get(
            "output_cost_per_token", 0
        )
        print(
            f"{fake.calls} calls, about {in_tok:,.0f} input and {out_tok:,.0f} output tokens, "
            f"about ${cost:.3f}"
        )
        return
    if not args.model:
        raise SystemExit(
            "This step calls a paid model API. Pass --model <litellm model id>, "
            "or --dry-run to estimate the cost."
        )
    import litellm

    info = litellm.model_cost.get(args.model, {})
    if not (info.get("input_cost_per_token") and info.get("output_cost_per_token")):
        raise SystemExit(f"litellm has no price for {args.model}, so the spending cap cannot work.")

    meter = Meter(args.budget_usd)
    # With max_tokens 20, 758 of 2,000 claude-haiku-5-5 replies hit the limit with no text: it
    # thinks before answering, and the thinking counts against max_tokens (see dev_runs.json).
    llm = LLM(args.model, meter, max_tokens=MAX_TOKENS)
    rows, stopped = [], None
    try:
        for d in docs:
            score = parse_score(llm.complete(build_messages(d["text"])))
            rows.append({"id": d["id"], "text": d["text"], "llm_score": score})
    except Exception as e:  # keep what was labelled and the cost of a run that stopped
        stopped = f"{type(e).__name__}: {e}"
        print("stopped:", stopped)
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    LABELS.write_text("\n".join(json.dumps(r) for r in rows))
    scores = [r["llm_score"] for r in rows if r["llm_score"] is not None]
    result = {
        "documents": len(rows),
        "unparsed_replies": len(rows) - len(scores),
        "score_counts": {str(k): scores.count(k) for k in range(6)},
        "share_educational": round(sum(s >= 3 for s in scores) / max(len(scores), 1), 4),
        "stopped_by": stopped,
        "llm": meter.summary(),
    }
    print(write_result(OUT / "label_llm.json", result))


if __name__ == "__main__":
    main()
