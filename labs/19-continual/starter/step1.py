# Same as solution/step1.py: nothing to write in this file.
"""Step 1: make knowledge the model cannot already have, and check that it doesn't.

Run with ./run.sh step1 (about 1 minute). Writes step1_handbook.json.

The handbook is 500 made-up facts (handbook.py). The untouched Qwen3-0.6B is asked the 200
held-out questions, with no handbook in front of it. The brief's check asks for 20; the
first 20 are listed in the result file with the replies, and all 200 are scored.
"""

from __future__ import annotations

import collections

from flab import results_dir, write_result

from . import handbook, modelio
from .shared import SMALL, handbook_data, score_handbook

OUT = results_dir(__package__)


def main() -> None:
    data = handbook_data()
    facts, train, test = data["facts"], data["train_qa"], data["test_qa"]
    print(f"{len(facts)} facts, {len(train)} training questions, {len(test)} held-out questions")
    model, tokenizer = modelio.load(modelio.fetch_model())
    asked = test[:20] if SMALL else test
    accuracy, replies = score_handbook(model, tokenizer, asked)
    first20 = sum(
        handbook.is_correct(r, q.answer) for r, q in zip(replies[:20], asked[:20], strict=False)
    )
    print(f"untouched model: {first20} of the first 20 right, {accuracy:.1%} of {len(asked)}")
    for q, r in list(zip(asked, replies, strict=True))[:5]:
        print(f"  Q: {q.question}\n  A: {r[:100]!r}  (answer: {q.answer})")
    result = {
        "model": modelio.MODEL,
        "model_revision": modelio.MODEL_REVISION,
        "facts": len(facts),
        "facts_by_kind": dict(collections.Counter(f.kind for f in facts)),
        "training_questions": len(train),
        "held_out_questions": len(test),
        "test_facts": len(data["test_ids"]),
        "untouched_correct_of_first_20": first20,
        "untouched_accuracy_all_held_out": accuracy,
        "questions_asked": len(asked),
        "first_20": [
            {"question": q.question, "answer": q.answer, "reply": r}
            for q, r in zip(asked[:20], replies[:20], strict=True)
        ],
        "sample_facts": [
            {"statements": list(f.statements), "questions": list(f.questions)}
            for f in facts[:3] + facts[400:402]
        ],
    }
    print(f"wrote {write_result(OUT / 'step1_handbook.json', result)}")


if __name__ == "__main__":
    main()
