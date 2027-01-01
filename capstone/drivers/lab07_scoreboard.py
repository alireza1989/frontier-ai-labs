"""The train stage's scoreboard: lab 07's GSM8K, MATH-500 and IFEval for one model.

Lab 07's `scoreboard.evaluate` with lab 07's own prompt format, greedy decoding and answer
extraction, so the base and the trained model are scored exactly alike (vLLM on the GPU,
transformers on a CPU). With --small, lab 07's smoke benchmarks: a few made-up items. The
label carries the model's digest (see stages/train.py), because lab 07 reuses a saved score by
label and settings.

The work runs under `if __name__ == "__main__"`: vLLM starts its engine in a spawned process,
which imports this file again, and the work must not start a second time there.
"""

from __future__ import annotations

import _spec


def main(spec: dict) -> None:
    from solution import config as C
    from solution import scoreboard

    small = spec["small"]
    cfg = C.load(smoke=small)
    root = C.root("solution", small)
    ref = (_spec.local(spec["model"]), None)
    benchmarks = scoreboard.benchmarks_for(cfg)
    records = scoreboard.evaluate(spec["label"], ref, cfg, root, benchmarks)
    result = {
        "label": spec["label"],
        "row": spec.get("row", spec["label"]),
        "benchmarks": {
            name: {
                "headline": scoreboard.headline(name, r["summary"]),
                "summary": r["summary"],
                "items": len(r["items"]),
                "seconds": r["seconds"],
            }
            for name, r in records.items()
        },
        "eval_settings": cfg["eval"],
    }
    _spec.finish(spec, result)


if __name__ == "__main__":
    main(_spec.load())
