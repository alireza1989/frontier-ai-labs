# Same as solution/tier1_extras.py: nothing to write in this file.
"""Two Tier 1 numbers worked out on a laptop from committed files, with no GPU.

Run with ./run.sh tier1-extras (needs the network once, for Qwen3-1.7B's tokenizer).

- step7_prompt_lengths.json: the length in tokens of the single-turn prompt and of the
  multi-turn prompt (which adds the run_sql tool's description), with the pinned tokenizer, for
  every training task step 6 kept. Step 7's runs differ in this length.
- step11_seen_unseen.json: step 11's greedy held-out answers (step11_answers.json), split by level
  and by whether the task's template was among the templates of the 44 training tasks
  (step6_train.json). Later runs of step 11 write the same split themselves.
"""

from __future__ import annotations

import argparse
import json
import statistics

from flab import results_dir, write_result

from . import loop, rlconfig, step11
from . import rollout as R

OUT = results_dir(__package__)


def prompt_lengths(cfg: dict, selected: list[str]) -> dict:
    tok = loop.load_tokenizer((cfg["model"]["name"], cfg["model"]["revision"]))
    tasks = [t for t in loop.read_tasks("train") if t["id"] in set(selected)]
    out = {"model": cfg["model"], "tasks": len(tasks)}
    for name, multi in (("single_turn", False), ("multi_turn_with_tool", True)):
        n = [len(R.prompt_ids(tok, t, multi)) for t in tasks]
        out[name] = {"min": min(n), "mean": statistics.mean(n), "max": max(n)}
    return out


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    cfg = rlconfig.load()
    selected = json.loads((OUT / "step6_train.json").read_text())["result"]["calibration"][
        "selected"
    ]
    lengths = prompt_lengths(cfg, selected)
    print(lengths)
    print(f"wrote {write_result(OUT / 'step7_prompt_lengths.json', lengths)}")
    answers = json.loads((OUT / "step11_answers.json").read_text())
    trained = [t for t in loop.read_tasks("train") if t["id"] in set(selected)]
    heldout = loop.read_tasks("heldout")
    split = {m: step11.seen_unseen(r, heldout, trained) for m, r in answers.items()}
    for m, s in split.items():
        print(m, s)
    print(f"wrote {write_result(OUT / 'step11_seen_unseen.json', {'greedy': split})}")


if __name__ == "__main__":
    main()
