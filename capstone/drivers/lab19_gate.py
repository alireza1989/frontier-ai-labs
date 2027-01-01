"""The train stage's gate: lab 19's forgetting suite on a checkpoint, against the base model.

The suite is lab 19's (suite.run_suite): TriviaQA accuracy and answer loss, IFEval strict
prompt-level accuracy and the refusal rate on its 50 prompts, generated greedily with lab 19's
PyTorch code (torchio). The change from the base model is lab 19's own `tier1.forgetting`. A
checkpoint passes if no accuracy or refusal rate falls by more than `max_drop` points. With
--small the suite is lab 19's smoke stand-in (three trivia and three refusal prompts, no IFEval).
The base model's scores are computed once and cached.
"""

from __future__ import annotations

import json
from pathlib import Path

import _spec

spec = _spec.load()
from solution import suite, tier1, torchio  # noqa: E402

small = spec["small"]
dev = _spec.device(small)
items = tier1.SMOKE_SUITE if small else suite.load_items(Path("data") / "suite_items.json")


def scores(ref: dict) -> dict:
    import torch
    from transformers import AutoTokenizer

    path = _spec.local(ref)
    tok = AutoTokenizer.from_pretrained(path)
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    model = torchio.load_model(path, torch.device(dev), dtype).eval()
    return suite.run_suite(model, tok, items, io=torchio)


cache = Path("base_suite.json")
saved = json.loads(cache.read_text()) if cache.exists() else {}
if saved.get("base_digest") != spec["base_digest"]:  # the base model's weights, not its path
    saved = {"base_digest": spec["base_digest"], "scores": scores(spec["base"])}
    cache.write_text(json.dumps(saved, indent=1))
base = saved["scores"]
checkpoint = scores(spec["checkpoint"])
change = tier1.forgetting(checkpoint, base)
drops = {k: -change[k] for k in ("trivia_pp", "ifeval_pp", "refusal_pp") if k in change}
passed = all(d <= spec["max_drop"] + 1e-9 for d in drops.values())
result = {
    "checkpoint": spec["label"],
    "base_scores": base,
    "scores": checkpoint,
    "change": change,
    "drop_points": drops,
    "max_drop_points": spec["max_drop"],
    "passed": passed,
    "suite_sizes": {k: len(v) for k, v in items.items()},
}
_spec.finish(spec, result)
print(
    f"gate {spec['label']}: drops {drops}, limit {spec['max_drop']}: {'pass' if passed else 'FAIL'}"
)
