# Same as solution/step1.py: nothing to write in this file.
"""Step 1: set up. Fix the 200 problems, load Qwen3-0.6B, and check both work.

Run with ./run.sh step1 (about 1 minute). Writes problems.json the first time, then
results/step1_setup.json.

problems.json holds the ids of 100 GSM8K and 100 MATH-500 problems, chosen with a fixed seed.
It is committed, and every later step (and every later tier) loads the problems from it. If the
file already exists this step only checks it against the datasets and does not rewrite it.
"""

from __future__ import annotations

import collections
import hashlib

from flab import results_dir, write_result

from . import data, modelio

OUT = results_dir(__package__)


def main() -> None:
    created = not data.PROBLEMS_FILE.exists()
    if created:
        data.make_problem_file()
    problems = data.load_problems()
    by_source = collections.Counter(p.source for p in problems)
    ids_hash = hashlib.sha256("\n".join(p.id for p in problems).encode()).hexdigest()[:16]
    print(f"{len(problems)} problems {dict(by_source)}; id hash {ids_hash}; created: {created}")
    assert len(set(p.id for p in problems)) == len(problems) == 200

    model, tok = modelio.load(modelio.fetch_model())
    sample = problems[0]
    gen = modelio.generate(model, tok, [modelio.chat_ids(tok, sample.prompt, False)], 400)[0]
    print(f"{sample.id}: gold {sample.answer!r}\n{tok.decode(gen.ids)[:400]}")
    result = {
        "problems": len(problems),
        "by_source": dict(by_source),
        "ids_sha256_16": ids_hash,
        "problems_file_created_by_this_run": created,
        "seed": data.SEED,
        "datasets": {"gsm8k": list(data.GSM8K), "math500": list(data.MATH500)},
        "model": modelio.MODEL,
        "model_revision": modelio.MODEL_REVISION,
        "first_problem": {"id": sample.id, "gold": sample.answer},
        "first_reply": tok.decode(gen.ids),
        "first_reply_tokens": gen.n_tokens,
    }
    print(f"wrote {write_result(OUT / 'step1_setup.json', result)}")


if __name__ == "__main__":
    main()
