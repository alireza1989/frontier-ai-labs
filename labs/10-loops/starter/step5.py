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
            row[name] = {"answer": answer, "citations": research.check_citations(answer, fetched)}
        rows.append(row)
    order = research.blind_order(["single", "multi"], len(rows))
    for row, systems in zip(rows, order, strict=True):
        for s in systems:  # graded in a shuffled order, with no label in the prompt
            row[s]["grades"] = research.judge_blind(
                model, row["question"], row["reference"], row[s]["answer"]
            )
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
            {"questions": len(rows), "mean_grades": means, "rows": rows},
        ),
    )


if __name__ == "__main__":
    main()
