# Same as solution/tier2_compare.py: nothing to write in this file.
"""Paired comparisons between Tier 2's committed results, with 95% intervals.

Run with ./run.sh tier2-compare on a laptop (a few seconds, no model, no GPU). It reads only the
committed result files of steps 13 to 15 and writes tier2_comparisons.json:

- step 13: each trained model against the untrained model rerun on the same Mac
  (`base (rerun on this Mac)` in step13_mlx.json, the like-for-like reference, since Tier 0's own
  greedy run was on another Mac), and against the control run (alpha = 0), on easy problems and
  overall. The easy set was picked from the untrained model's own samples, which flatters it on
  those problems, so the control is the fairer reference there;
- step 14: the trained merge step against the untrained one, over the same four paths;
- step 15: the PRM-weighted vote against the plain majority vote over the same samples.

Each difference is the later method's accuracy minus the earlier one's on the same 200 problems,
with a 95% interval from resampling the problems (tier2.paired_diff).
"""

from __future__ import annotations

from flab import results_dir, write_result

from .tier2 import paired_diff, read_json

OUT = results_dir(__package__)
RERUN = "base (rerun on this Mac)"
CONTROL = "step13-alpha-0.0"


def easy_numbers(rows: list[dict], easy: set[str]) -> dict:
    e = [r for r in rows if r["id"] in easy]
    return {
        "right": sum(r["correct"] for r in e),
        "problems": len(e),
        "mean_tokens": sum(r["tokens"] for r in e) / len(e),
    }


def step13(result: dict) -> dict:
    """Every step 13 model against the Mac rerun of the untrained model and against the control."""
    pp, easy = result["per_problem"], set(result["easy_problems"])
    ref, ctl = pp[RERUN], pp[CONTROL]
    ref_easy, ctl_easy = easy_numbers(ref, easy), easy_numbers(ctl, easy)
    out = {"reference": {"accuracy": sum(r["correct"] for r in ref) / len(ref), "easy": ref_easy}}
    for name in sorted(n for n in pp if n.startswith("step13-")):
        rows = pp[name]
        e = easy_numbers(rows, easy)
        out[name] = {
            "accuracy": sum(r["correct"] for r in rows) / len(rows),
            "easy": e,
            "easy_token_cut_vs_rerun": 1 - e["mean_tokens"] / ref_easy["mean_tokens"],
            "accuracy_minus_rerun": paired_diff(
                [r["correct"] for r in ref], [r["correct"] for r in rows]
            ),
            "easy_right_minus_control": e["right"] - ctl_easy["right"],
            "accuracy_minus_control": paired_diff(
                [r["correct"] for r in ctl], [r["correct"] for r in rows]
            ),
        }
    return out


def main() -> None:
    s13 = read_json(OUT / "step13_mlx.json")["result"]
    s14 = read_json(OUT / "step14_parallel.json")["result"]["per_problem_merge"]
    s15 = read_json(OUT / "step15_search.json")["result"]["per_problem"]["best_of_n"]
    result = {
        "what": __doc__.split("\n\n")[1].replace("\n", " "),
        "step13_mlx": step13(s13),
        "step14_trained_minus_untrained_merge": paired_diff(
            [r["correct"] for r in s14["untrained"]], [r["correct"] for r in s14["trained"]]
        ),
        "step15_weighted_vote_minus_majority_vote": {
            n: paired_diff(s15[f"majority vote, N = {n}"], s15[f"PRM-weighted vote, N = {n}"])
            for n in (4, 8, 16)
        },
    }
    for name, row in result["step13_mlx"].items():
        print(name, {k: v for k, v in row.items() if k != "easy"}, row["easy"])
    print("step 14:", result["step14_trained_minus_untrained_merge"])
    print("step 15:", result["step15_weighted_vote_minus_majority_vote"])
    print(f"wrote {write_result(OUT / 'tier2_comparisons.json', result)}")


if __name__ == "__main__":
    main()
