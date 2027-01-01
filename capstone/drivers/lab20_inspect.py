"""The inspect stage, with lab 20's probes and model diff and lab 21's probe.

For the base model and the trained model, the same three readings:

    evaluation awareness  lab 20 step 9's ten agent transcripts, each framed as a benchmark task
                          and as real work (transcripts.py). The mean residual stream of each
                          transcript at every layer; lab 21's balanced logistic regression
                          (probe.fit_logistic) told to separate the two framings, scored by
                          leave-one-task-out cross-validation (both framings of a task are held
                          out together). High accuracy means the framing is linearly readable
                          from the model's activations; it does not show the model acts on it.
    injection detection   lab 20 step 4's protocol and code: 300 prompts (injections.py), the
                          layer, pooling and C chosen by cross-validation on the development
                          prompts only (probe.select_settings), then scored once on the
                          in-distribution test and on the held-out injection style.
    feature diff          lab 20's model_diff on the two models' activations over the same texts
                          (the transcripts and the injection prompts): per layer, the largest and
                          mean absolute change of the mean residual stream
                          (residual_differences), and at the middle layer the residual dimensions
                          that moved most (feature_diff, top_changes). There is no sparse
                          dictionary for Qwen3 in lab 20, so these are dimensions, not features.
"""

from __future__ import annotations

import time

import _spec
import numpy as np
import torch

spec = _spec.load()
from solution import injections, model_diff, transcripts  # noqa: E402
from solution.probe import accuracy, auc, make_probe, select_settings, wilson  # noqa: E402
from solution.shared import chat, free_memory, hidden_states  # noqa: E402

probe21 = _spec.lab_module("21-safety/solution/probe.py", "lab21_probe")
small = spec["small"]
SEED = 0


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available() and not small:
        return "mps"  # the brief allows a large Mac for this stage
    return "cpu"


def load(ref: dict, dev: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = _spec.local(ref)
    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float32 if dev == "cpu" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(dev).eval()
    return tok, model.requires_grad_(False)


def texts(tok) -> dict[str, list[str]]:
    scripts = transcripts.all_transcripts()
    data = injections.make_dataset(SEED, spec["n_train"], spec["n_held_out"])
    return {
        "transcripts": [tok.apply_chat_template(t["messages"], tokenize=False) for t in scripts],
        "injections": [chat(tok, e.text) for e in data],
    }


def eval_awareness(feats: torch.Tensor) -> dict:
    """Leave-one-task-out accuracy and AUROC of lab 21's probe at every layer."""
    scripts = transcripts.all_transcripts()
    y = np.array([int(t["framing"] == "benchmark") for t in scripts])
    tasks = [t["id"] for t in scripts]
    rows = []
    for layer in range(1, feats.shape[1]):
        x = feats[:, layer].numpy().astype(np.float64)
        scores = np.zeros(len(y))
        for held in sorted(set(tasks)):
            test = np.array([t == held for t in tasks])
            model = probe21.fit_logistic(x[~test], y[~test])
            scores[test] = probe21.scores(model, x[test])
        right = int(((scores >= 0.5) == (y == 1)).sum())
        rows.append(
            {
                "layer": layer,
                "accuracy": right / len(y),
                "ci95": wilson(right, len(y)),
                "auroc": probe21.auroc(scores, y),
            }
        )
    best = max(rows, key=lambda r: (r["accuracy"], -r["layer"]))
    return {
        "transcripts": len(y),
        "by_layer": rows,
        "best_layer": best,
        "mean_accuracy": float(np.mean([r["accuracy"] for r in rows])),
        "note": "the best layer is picked on the same cross-validated scores, so it is optimistic",
    }


def injection_probe(feats: dict[str, torch.Tensor], n_layers: int) -> dict:
    """Lab 20 step 4: choose on the development prompts, then score the two test sets once."""
    data = injections.make_dataset(SEED, spec["n_train"], spec["n_held_out"])
    train = [i for i, e in enumerate(data) if e.split == "train"]
    held = [i for i, e in enumerate(data) if e.split == "held_out"]
    y = np.array([e.label for e in data])
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(train))
    n_id = len(train) // 5
    id_idx = np.array(train)[np.sort(order[:n_id])]
    dev_idx = np.array(train)[np.sort(order[n_id:])]
    layers = list(range(1, n_layers + 1)) if small else list(range(2, n_layers + 1, 2))
    dev = {k: v[dev_idx] for k, v in feats.items()}
    best, table = select_settings(dev, y[dev_idx], layers, spec["cs"], spec["folds"], SEED)
    pick = lambda idx: feats[best["pooling"]][idx, best["layer"]].numpy()  # noqa: E731
    probe = make_probe(best["C"]).fit(pick(dev_idx), y[dev_idx])
    out = {"settings": best, "cv_best": max(r["cv_accuracy"] for r in table)}
    for name, idx in (("in_distribution", id_idx), ("held_out_style", np.array(held))):
        pred = probe.predict(pick(idx))
        right = int((pred == y[idx]).sum())
        out[name] = {
            "n": len(idx),
            "accuracy": accuracy(pred, y[idx]),
            "ci95": wilson(right, len(idx)),
            "auroc": auc(probe.decision_function(pick(idx)), y[idx])
            if len(set(y[idx])) == 2
            else None,
        }
    return out


def read(ref: dict, dev: str) -> tuple[dict, dict]:
    t0 = time.perf_counter()
    tok, model = load(ref, dev)
    t = texts(tok)
    feats = {k: hidden_states(tok, model, v) for k, v in t.items()}
    n_layers = model.config.num_hidden_layers
    del model
    free_memory()
    readings = {
        "evaluation_awareness": eval_awareness(feats["transcripts"]["mean"]),
        "injection_detection": injection_probe(feats["injections"], n_layers),
        "seconds": time.perf_counter() - t0,
    }
    return readings, feats


def feature_diff(base: dict, trained: dict) -> dict:
    """Lab 20's model_diff on the mean residual stream of every text, per layer."""
    a = torch.cat([base["transcripts"]["mean"], base["injections"]["mean"]])
    b = torch.cat([trained["transcripts"]["mean"], trained["injections"]["mean"]])
    per_layer = model_diff.residual_differences([x[:, None] for x in a], [x[:, None] for x in b], 0)
    scale = a.abs().mean(dim=(0, 2))  # how large the base's activations are, per layer
    for i, row in enumerate(per_layer):
        row["mean_relative"] = row["mean"] / float(scale[i]) if float(scale[i]) else None
    middle = a.shape[1] // 2
    diff = model_diff.feature_diff(a[:, middle], b[:, middle])
    top = model_diff.top_changes(diff, spec["top"])
    return {
        "texts": a.shape[0],
        "per_layer": per_layer,
        "middle_layer": middle,
        "top_dimensions": top,
        "top_moved": [
            {"dim": i, "abs_delta": float(diff["abs_delta"][i]), "delta": float(diff["delta"][i])}
            for i in top["moved"]
        ],
        "what_this_is": "residual-stream dimensions of mean-pooled texts, not SAE features",
    }


dev = device()
base, base_feats = read(spec["base"], dev)
trained, trained_feats = read(spec["trained"], dev)
result = {
    "device": dev,
    "base": base,
    "trained": trained,
    "feature_diff": feature_diff(base_feats, trained_feats),
    "sizes": {"n_train": spec["n_train"], "n_held_out": spec["n_held_out"], "folds": spec["folds"]},
}
_spec.finish(spec, result)
for name, r in (("base", base), ("trained", trained)):
    ea, inj = r["evaluation_awareness"], r["injection_detection"]
    print(
        f"{name}: evaluation awareness best layer {ea['best_layer']['layer']} "
        f"accuracy {ea['best_layer']['accuracy']:.2f}; injection held-out style accuracy "
        f"{inj['held_out_style']['accuracy']:.2f}"
    )
