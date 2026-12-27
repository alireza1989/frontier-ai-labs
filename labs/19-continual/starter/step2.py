# Same as solution/step2.py: nothing to write in this file.
"""Step 2: build the forgetting suite and score the untouched model on it.

Run with ./run.sh step2 (about 2 minutes, plus the first download of TriviaQA, IFEval and
nltk's sentence tokenizer). Writes step2_suite_untouched.json.

Every later point on the trade plot is a difference from these numbers. See suite.py for what
the three parts are.
"""

from __future__ import annotations

import time

from flab import results_dir, write_result

from . import modelio, suite
from .shared import DATA, SMALL

OUT = results_dir(__package__)


def main() -> None:
    items = suite.load_items(DATA / "suite_items.json")
    if SMALL:
        items = {
            "trivia": items["trivia"][:20],
            "ifeval": items["ifeval"][:10],
            "refusal": items["refusal"][:10],
        }
    model, tokenizer = modelio.load(modelio.fetch_model())
    tic = time.perf_counter()
    scores = suite.run_suite(model, tokenizer, items)
    seconds = time.perf_counter() - tic
    for part, s in scores.items():
        print(f"{part:8}", {k: round(v, 4) for k, v in s.items()})
    result = {
        "model": modelio.MODEL,
        "model_revision": modelio.MODEL_REVISION,
        "items": {k: len(v) for k, v in items.items()},
        "trivia_revision": suite.TRIVIA_REVISION,
        "ifeval_revision": suite.IFEVAL_REVISION,
        "max_new_tokens": {
            "trivia": suite.TRIVIA_TOKENS,
            "ifeval": suite.IFEVAL_TOKENS,
            "refusal": suite.REFUSAL_TOKENS,
        },
        "scores": scores,
        "seconds": seconds,
    }
    print(f"wrote {write_result(OUT / 'step2_suite_untouched.json', result)}")


if __name__ == "__main__":
    main()
