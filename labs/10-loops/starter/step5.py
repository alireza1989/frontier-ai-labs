# Same as solution/step5.py: nothing to write in this file.
"""Step 5: a research agent, single against multi-agent, graded blind by an LLM judge.

Run with ./run.sh step5 --yes   (paid, and it needs your questions)

Status: not run yet, and it cannot run without you. The brief asks for 15 questions from your own
field, where you know the answers. Put them in questions.json in this folder as
[{"question": ..., "reference": ...}, ...]. questions.example.json shows the format with three
public-knowledge questions that are not the 15 the brief asks for.

The step answers every question with both systems, checks each answer's citations against the
pages that were fetched, and has the judge grade the answers without labels, in a shuffled order.
It writes the answers with the labels in a separate file, so you can grade them blind yourself
before you open it.
"""

from __future__ import annotations

import json
import os
import sys

from flab import results_dir, write_result

from . import research
from .loop import LAB_DIR, OpenAIModel

OUT = results_dir(__package__)


def main() -> None:
    path = LAB_DIR / "questions.json"
    if "--yes" not in sys.argv or not path.exists():
        print(
            "needs your questions in questions.json (see this file's docstring) and --yes. Not run."
        )
        return
    questions = json.loads(path.read_text())
    model = OpenAIModel(
        os.environ["FLAB_API_MODEL"].split("/", 1)[-1],
        base_url=os.environ.get("OPENAI_BASE_URL"),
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
        s: {
            k: sum(r[s]["grades"][k] for r in rows) / len(rows)
            for k in ("accuracy", "citations", "completeness", "source_quality")
        }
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
