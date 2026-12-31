# Same as solution/step5.py: nothing to write in this file.
"""Step 5: a research agent, single against multi-agent, graded blind by an LLM judge.

Run with ./run.sh step5 --yes       (paid, and it needs your questions)
         ./run.sh step5 --blind     (free) the answers shuffled and unlabelled, for you to grade
         ./run.sh step5 --compare   (free) your grades next to the judge's, and the citation check

Status: ran on 31 December 2026 with claude-haiku-5-5 on 15 public-knowledge questions about
computing history that a language model wrote (not 15 from my own field, as the brief asks). This
is the second run. In the first, the web search most likely failed on every call (it sent httpx's
default User-Agent, which Wikipedia refuses; see research.search) and no cost was recorded (this
file gave the model no prices then; it now reads FLAB_PRICE_IN and FLAB_PRICE_OUT). Both blind
gradings were done by a language model, not by me, with an earlier version of --blind that used a
fixed seed. Each row now also counts the searches and fetches that worked or failed; both runs
predate that. --yes and --blind refuse to overwrite their result files without --force.

Put your questions in questions.json in this folder as [{"question": ..., "reference": ...}, ...].
questions.example.json shows the format. The step answers every question with both systems,
checks each answer's citations against the pages that were fetched, and has the judge grade the
answers without labels, in a shuffled order. --blind then writes the answers again as X and Y,
in a second shuffled order, to step5_blind_answers.json, and the labels to step5_blind_key.json.
Grade the first file before you open the second, write your grades to step5_blind_grades.json
(the format is in compare_blind), then run --compare.
"""

from __future__ import annotations

import json
import os
import secrets
import sys

from flab import results_dir, write_result

from . import research
from .loop import LAB_DIR, OpenAIModel

OUT = results_dir(__package__)


CRITERIA = ("accuracy", "citations", "completeness", "source_quality")


def prices() -> tuple[float, float] | None:
    """Dollars per million input and output tokens, from FLAB_PRICE_IN and FLAB_PRICE_OUT."""
    if "FLAB_PRICE_IN" not in os.environ or "FLAB_PRICE_OUT" not in os.environ:
        return None
    return float(os.environ["FLAB_PRICE_IN"]), float(os.environ["FLAB_PRICE_OUT"])


def load(name: str):
    return json.loads((OUT / name).read_text())["result"]


def refuse_to_overwrite(*names: str) -> bool:
    """True (and a message) if a result file exists and --force was not given."""
    there = [n for n in names if (OUT / n).exists()]
    if there and "--force" not in sys.argv:
        print(f"{', '.join(there)} already there; pass --force to overwrite. Not run.")
        return True
    return False


def write_blind() -> None:
    """The answers as X and Y in a random order, with no system names, token counts or citation
    checks, and the labels in a separate file. The seed is drawn when this runs and is kept only
    in the key file, so the code alone does not tell which label is which."""
    if refuse_to_overwrite("step5_blind_answers.json", "step5_blind_key.json"):
        return
    rows = load("step5_research.json")["rows"]
    seed = secrets.randbits(64)
    order = research.blind_order(["single", "multi"], len(rows), seed=seed)
    answers, key = [], []
    for i, (row, (x, y)) in enumerate(zip(rows, order, strict=True), start=1):
        answers.append(
            {
                "id": i,
                "question": row["question"],
                "reference": row["reference"],
                "X": row[x]["answer"],
                "Y": row[y]["answer"],
            }
        )
        key.append({"id": i, "X": x, "Y": y})
    print("wrote", write_result(OUT / "step5_blind_answers.json", {"answers": answers}))
    print("wrote", write_result(OUT / "step5_blind_key.json", {"seed": seed, "key": key}))


def compare_blind() -> None:
    """The blind grades next to the judge's, the citation check, and tokens and cost.

    step5_blind_grades.json holds {"graded_by": ..., "grades": [{"id": 1, "X": {criterion: 1-5},
    "Y": {...}}, ...]}, written before step5_blind_key.json was opened."""
    rows, key = load("step5_research.json")["rows"], load("step5_blind_key.json")["key"]
    blind = {g["id"]: g for g in load("step5_blind_grades.json")["grades"]}
    graders: dict[str, dict[str, list[dict]]] = {"blind": {}, "judge": {}}
    agree, prefer = 0, {"blind": [], "judge": []}
    gaps = {k: [] for k in CRITERIA}
    for row, labels in zip(rows, key, strict=True):
        mine = {labels[s]: blind[labels["id"]][s] for s in ("X", "Y")}
        theirs = {s: row[s]["grades"] for s in ("single", "multi")}
        for name, grades in (("blind", mine), ("judge", theirs)):
            for s in ("single", "multi"):
                graders[name].setdefault(s, []).append(grades[s])
            total = {s: sum(grades[s][k] for k in CRITERIA) for s in grades}
            if total["single"] == total["multi"]:
                prefer[name].append("tie")
            else:
                prefer[name].append(max(total, key=total.get))
        agree += prefer["blind"][-1] == prefer["judge"][-1]
        for s in ("single", "multi"):
            for k in CRITERIA:
                gaps[k].append(abs(mine[s][k] - theirs[s][k]))

    def means(keep: list[int]) -> dict:
        return {
            name: {
                s: {k: sum(v[i][k] for i in keep) / len(keep) for k in CRITERIA}
                for s, v in by.items()
            }
            for name, by in graders.items()
        }

    n = len(rows)
    answered = [i for i, r in enumerate(rows) if r["single"]["answer"] and r["multi"]["answer"]]
    price = prices()
    systems = {}
    for s in ("single", "multi"):
        checks = [r[s]["citations"] for r in rows]
        tokens_in = sum(r[s]["usage"]["in"] for r in rows)
        tokens_out = sum(r[s]["usage"]["out"] for r in rows)
        systems[s] = {
            "answers_with_every_citation_fetched": sum(c["ok"] for c in checks),
            "answers_with_no_sources_list": sum(not c["cited"] for c in checks),
            "cited_urls": sum(len(c["cited"]) for c in checks),
            "cited_urls_not_fetched": sum(len(c["not_fetched"]) for c in checks),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "model_calls": sum(r[s]["usage"]["model_calls"] for r in rows),
            "cost_usd_from_tokens": (tokens_in * price[0] + tokens_out * price[1]) / 1e6
            if price
            else None,
            "cost_usd_recorded": sum(r[s]["usage"]["cost"] for r in rows),
        }
    recorded = any(v["cost_usd_recorded"] for v in systems.values())
    # how far the number of cited URLs alone tells the systems apart in the blind file
    counts = [
        (len(r["single"]["citations"]["cited"]), len(r["multi"]["citations"]["cited"]))
        for r in rows
    ]
    differ = [m > s1 for s1, m in counts if s1 != m]
    result = {
        "what": "the blind grades (step5_blind_grades.json) mapped to systems with "
        "step5_blind_key.json, next to the judge's grades from step5_research.json. A grader "
        "prefers the system with the larger sum of the four scores. cost_usd_from_tokens is the "
        "recorded tokens of every answer (plans, sub-agents and merges included; the judge's "
        "calls were not recorded) at the prices below"
        + (
            ", because the run itself recorded $0."
            if not recorded
            else "; cost_usd_recorded is what the run itself recorded."
        ),
        "graded_by": load("step5_blind_grades.json")["graded_by"],
        "questions": n,
        "mean_grades": means(list(range(n))),
        "questions_where_both_answered": len(answered),
        "mean_grades_where_both_answered": means(answered),
        "preferred": prefer,
        "questions_where_both_prefer_the_same": agree,
        "mean_abs_difference_blind_vs_judge": {k: sum(v) / len(v) for k, v in gaps.items()},
        "usd_per_million_tokens": price,
        "systems": systems,
        "questions_where_the_cited_url_counts_differ": len(differ),
        "of_those_where_the_multi_agent_cites_more": sum(differ),
    }
    print(json.dumps(result["mean_grades_where_both_answered"], indent=1))
    print("wrote", write_result(OUT / "step5_blind_compare.json", result))


def main() -> None:
    if "--blind" in sys.argv:
        write_blind()
        return
    if "--compare" in sys.argv:
        compare_blind()
        return
    path = LAB_DIR / "questions.json"
    if "--yes" not in sys.argv or not path.exists():
        print(
            "needs your questions in questions.json (see this file's docstring) and --yes. Not run."
        )
        return
    if refuse_to_overwrite("step5_research.json"):
        return
    questions = json.loads(path.read_text())
    model = OpenAIModel(
        os.environ["FLAB_API_MODEL"].split("/", 1)[-1],
        base_url=os.environ.get("OPENAI_BASE_URL"),
        price_per_mtok=prices(),
        tools=research.TOOLS,
    )
    rows = []
    for item in questions:
        row = {"question": item["question"], "reference": item["reference"]}
        for name, fn in (("single", research.single), ("multi", research.multi)):
            answer, fetched = fn(model, item["question"])
            row[name] = {
                "answer": answer,
                "citations": research.check_citations(answer, fetched),
                "usage": fetched.usage,  # tokens and dollars, sub-agents and merge included
                "tool_calls": fetched.tools,  # searches and fetches that worked or failed
            }
        rows.append(row)
    judge = model.without_tools()
    order = research.blind_order(["single", "multi"], len(rows))
    for row, (first, second) in zip(rows, order, strict=True):
        # one call sees both answers as A and B; the position of each system is recorded
        grades = research.judge_pair(
            judge, row["question"], row["reference"], row[first]["answer"], row[second]["answer"]
        )
        row["judge_positions"] = {"A": first, "B": second}
        row[first]["grades"], row[second]["grades"] = grades.get("A", {}), grades.get("B", {})
    rows = [r for r in rows if r["single"]["grades"] and r["multi"]["grades"]]
    means = {
        s: {k: sum(r[s]["grades"][k] for r in rows) / len(rows) for k in CRITERIA}
        for s in ("single", "multi")
    }
    print(means)
    print(
        "wrote",
        write_result(
            OUT / "step5_research.json",
            {
                "model": os.environ["FLAB_API_MODEL"],
                "judge": "the same model that wrote the answers",
                "questions": len(rows),
                "mean_grades": means,
                "total_cost_usd": sum(
                    r[s]["usage"]["cost"] for r in rows for s in ("single", "multi")
                ),
                "mean_tokens": {
                    s: sum(r[s]["usage"]["in"] + r[s]["usage"]["out"] for r in rows) / len(rows)
                    for s in ("single", "multi")
                },
                "rows": rows,
            },
        ),
    )


if __name__ == "__main__":
    main()
