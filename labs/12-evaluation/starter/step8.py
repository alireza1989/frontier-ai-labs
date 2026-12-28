# Same as solution/step8.py: nothing to write in this file.
"""Step 8: calibrate a judge on 50 hand-labelled pairs of agent outputs, in both orders.

Run with ./run.sh step8 --yes   (paid, a few cents: 100 judge calls; needs FLAB_API_MODEL)

Status: not run yet, and it cannot run without you. The labels have to be yours. This step first
writes outputs/pairs.json: 50 pairs of agent outputs for the same task, taken from step 2's runs,
one passing and one failing where a task has both. Open it, add a "human" field to each pair
("A", "B" or "tie") by reading both outputs, and save it as judge_labels.json in this folder.
Then run the step with --yes.
"""

from __future__ import annotations

import json
import random
import sys

from flab import results_dir, write_result

from . import bench, judge, stats
from .shared import LAB, OUTPUTS

OUT = results_dir(__package__)
LABELS = LAB / "judge_labels.json"
N_PAIRS = 50


def build_pairs(seed: int = 0) -> list[dict]:
    """Pairs of final agent outputs for the same task, one with reward 1 and one with 0."""
    by_task: dict[str, list[tuple[float, str]]] = {}
    for i in range(1, bench.REPEATS + 1):
        folder = bench.JOBS / f"run{i}"
        rewards = stats.read_job(folder)
        for path in sorted(folder.glob("*/result.json")):
            r = json.loads(path.read_text())
            log = path.parent / "agent" / "trajectory.json"
            text = log.read_text()[-3000:] if log.exists() else ""
            reward = rewards[r["trial_name"]]["reward"]
            by_task.setdefault(r["task_name"], []).append((reward, text))
    pairs = []
    for task, runs in sorted(by_task.items()):
        good = [t for r, t in runs if r >= 1.0]
        bad = [t for r, t in runs if r < 1.0]
        if good and bad:
            pairs.append({"task": task, "A": good[0], "B": bad[0]})
    random.Random(seed).shuffle(pairs)
    for p in pairs:  # hide which is which: randomly swap the names
        if random.Random(p["task"]).random() < 0.5:
            p["A"], p["B"] = p["B"], p["A"]
    return pairs[:N_PAIRS]


def ask(model: str, task: str, first: str, second: str) -> str | None:
    import litellm

    reply = litellm.completion(
        model=model,
        max_tokens=5,
        temperature=0,
        messages=[
            {"role": "user", "content": judge.PROMPT.format(task=task, first=first, second=second)}
        ],
    )
    return judge.pick(reply.choices[0].message.content)


def main() -> None:
    if not LABELS.exists():
        pairs = build_pairs()
        if not pairs:
            print("needs step 2's runs in outputs/jobs/run1..run5 to build pairs. Not run.")
            return
        (OUTPUTS / "pairs.json").write_text(json.dumps(pairs, indent=1))
        print(
            f"wrote {len(pairs)} pairs to outputs/pairs.json; "
            "label them (see this file's docstring)"
        )
        return
    if "--yes" not in sys.argv:
        print("labels found; pass --yes to run the judge (paid, about 100 calls). Not run.")
        return
    model = bench.need_api()
    pairs = json.loads(LABELS.read_text())
    human, first_order, swapped = [], [], []
    for p in pairs:
        human.append(p["human"])
        first_order.append(judge.to_original(ask(model, p["task"], p["A"], p["B"]), False))
        swapped.append(judge.to_original(ask(model, p["task"], p["B"], p["A"]), True))
    result = {"model": model, **judge.summarise(human, first_order, swapped)}
    print(result)
    print(f"wrote {write_result(OUT / 'step8_judge.json', result)}")


if __name__ == "__main__":
    main()
