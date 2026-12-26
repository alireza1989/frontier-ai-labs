# Same as solution/step2.py: nothing to write in this file.
"""Step 2: switch off the intermediate feature in the two-hop graph and see the answer change.

Ran on 26 December 2026 (see the README). It needs google/gemma-2-2b, which is gated on
Hugging Face: accept the licence on the model page first. The code follows
circuit-tracer 0.5.5's API (ReplacementModel.from_pretrained, get_activations,
feature_intervention), and the features come from the pinned Neuronpedia graph in
circuit-tracer's tutorial notebook:
https://github.com/safety-research/circuit-tracer/blob/main/demos/circuit_tracing_tutorial.ipynb
It re-implements the notebook's intervention with the library calls; it is not the
notebook run unchanged.

The prompt is "Fact: the capital of the state containing Dallas is". The model answers
" Austin" by two hops: Dallas gives a "Texas" feature at the " Dallas" token's position
(the "of Dallas" step), and Texas plus "say a capital" gives "Austin" at the last token.
The paper's prediction, and the tutorial's: scale the Texas features to -2 times their
usual value and " Austin" is replaced by the capitals of other states.

A control switches off the same number of randomly chosen active features at the same
layers and positions; the answer should stay " Austin".

Run with ./run.sh step2 --device cpu (it fit in 16 GB and took about 10.5 minutes; MPS is
not used because TransformerLens warns it may give wrong results). Writes step2_two_hop.json.
"""

from __future__ import annotations

import argparse
import random
import time

import torch

from flab import results_dir, seed_everything, write_result

OUT = results_dir(__package__)
PROMPT = "Fact: the capital of the state containing Dallas is"
# "layer_feature_position" ids from the tutorial's pinned graph, grouped as its supernodes.
SUPERNODES = {
    "Texas": ["20_15589_9", "19_7477_9", "16_25_9", "4_13154_9", "14_2268_9", "7_6861_9"],
    "say a capital": ["21_5943_10", "17_7178_10", "7_691_10", "16_4298_10"],
    "capital": ["15_4494_4", "6_4662_4", "4_7671_4", "3_13984_4", "1_1000_4"],
    "state": ["6_4012_7", "0_13727_7"],
}
SCALE = -2.0  # the tutorial sets a supernode to -2 times its usual activation
SEED = 0


def parse(ids: list[str]) -> list[tuple[int, int, int]]:
    """(layer, position, feature) for each "layer_feature_position" id."""
    out = []
    for text in ids:
        layer, feature, pos = (int(x) for x in text.split("_"))
        out.append((layer, pos, feature))
    return out


def top(model, logits: torch.Tensor, k: int = 5) -> list[tuple[str, float]]:
    probs = logits.squeeze(0)[-1].float().softmax(-1)
    values, ids = probs.topk(k)
    return [(model.tokenizer.decode(i), float(v)) for v, i in zip(values, ids, strict=True)]


def intervene(model, activations, feats: list[tuple[int, int, int]], scale: float):
    values = [(layer, pos, f, scale * float(activations[layer, pos, f])) for layer, pos, f in feats]
    logits, _ = model.feature_intervention(PROMPT, values)
    return logits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    started = time.perf_counter()
    seed_everything(SEED)
    from circuit_tracer import ReplacementModel

    model = ReplacementModel.from_pretrained(
        "google/gemma-2-2b",
        "gemma",
        device=torch.device(args.device) if args.device else None,
        dtype=torch.bfloat16,
        backend="transformerlens",
    )
    logits, activations = model.get_activations(PROMPT)
    baseline = top(model, logits)
    print(f"No intervention: {baseline}")
    austin = model.tokenizer.encode(" Austin", add_special_tokens=False)[0]

    def p_austin(lg):
        return float(lg.squeeze(0)[-1].float().softmax(-1)[austin])

    rows = {"none": {"top": baseline, "p_austin": p_austin(logits)}}
    for name, ids in SUPERNODES.items():
        feats = parse(ids)
        lg = intervene(model, activations, feats, SCALE)
        rows[name] = {"top": top(model, lg), "p_austin": p_austin(lg), "n_features": len(feats)}
        print(f"Switch off {name!r} ({len(feats)} features): {rows[name]['top']}")

    rng = random.Random(SEED)
    texas = parse(SUPERNODES["Texas"])
    random_feats = []
    for layer, pos, _ in texas:
        active = (activations[layer, pos] > 0).nonzero().flatten().tolist()
        random_feats.append((layer, pos, rng.choice(active)))
    lg = intervene(model, activations, random_feats, SCALE)
    rows["random control"] = {"top": top(model, lg), "p_austin": p_austin(lg)}
    print(f"Switch off {len(random_feats)} random active features: {rows['random control']['top']}")

    changed = rows["Texas"]["top"][0][0].strip() != "Austin"
    held = rows["random control"]["top"][0][0].strip() == "Austin"
    checks = {
        "the_model_answers_austin": baseline[0][0].strip() == "Austin",
        "switching_off_texas_changes_the_answer": changed,
        "switching_off_random_features_does_not": held,
    }
    for name, ok in checks.items():
        print(f"Check {'passed' if ok else 'FAILED'}: {name.replace('_', ' ')}.")
    write_result(
        OUT / "step2_two_hop.json",
        {
            "step": "20-interpretability step2",
            "checks": checks,
            "prompt": PROMPT,
            "rows": rows,
            "seconds": time.perf_counter() - started,
        },
    )
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
