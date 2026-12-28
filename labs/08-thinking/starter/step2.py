# Same as solution/step2.py: nothing to write in this file.
"""Step 2: build the verifier first, and test it on 30 hand-checked cases.

Run with ./run.sh step2 (a few seconds). Writes step2_verifier.json.

Three checks: the 30 cases in cases.py; the same cases with plain string matching, to show what
the SymPy check adds; and all 200 gold answers, each wrapped in \\boxed{} as a model would write
it, which the verifier must accept.
"""

from __future__ import annotations

from flab import results_dir, write_result

from . import data
from .cases import CASES
from .verifier import extract_answer, is_correct, is_equivalent

OUT = results_dir(__package__)


def main() -> None:
    rows = []
    for pred, gold, expected in CASES:
        got = is_equivalent(pred, gold)
        rows.append(
            {
                "pred": pred,
                "gold": gold,
                "expected": expected,
                "verifier": got,
                "string_match": pred.strip() == gold.strip(),
            }
        )
    right = sum(r["verifier"] == r["expected"] for r in rows)
    naive = sum(r["string_match"] == r["expected"] for r in rows)
    wrong = [r for r in rows if r["verifier"] != r["expected"]]
    print(f"verifier: {right} of {len(rows)} cases right; plain string matching: {naive}")
    for r in wrong:
        print("  WRONG:", r)

    problems = data.load_problems()
    failures = [
        p.id
        for p in problems
        if not is_correct(f"So the answer is \\boxed{{{p.answer}}}", p.answer)
    ]
    print(f"gold answers accepted when boxed: {len(problems) - len(failures)} of {len(problems)}")
    assert extract_answer("so \\boxed{\\frac{1}{2}} done") == "\\frac{1}{2}"
    result = {
        "cases": len(rows),
        "verifier_right": right,
        "string_matching_right": naive,
        "cases_table": rows,
        "gold_accepted": len(problems) - len(failures),
        "gold_rejected_ids": failures,
    }
    print(f"wrote {write_result(OUT / 'step2_verifier.json', result)}")


if __name__ == "__main__":
    main()
