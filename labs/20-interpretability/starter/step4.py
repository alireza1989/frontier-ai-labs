# Same as solution/step4.py: nothing to write in this file.
"""Step 4: race a probe on Qwen3-1.7B's activations against an LLM judge at spotting injections.

Run with ./run.sh step4 (MPS or CPU, 5 to 15 minutes; downloads Qwen3-1.7B, about 4 GB
the first time). Writes step4_probe_vs_judge.json and .png.

300 prompts (injections.py): 240 for training and an in-distribution test, in three
injection styles, and 60 in a fourth style that training never sees. The order of the
work is the course's check, and the code follows it:

1. Split the 240 into 192 for development and 48 that stay untouched (the
   in-distribution test).
2. Read Qwen3-1.7B's activations for those 240 only. Choose the probe's layer, pooling
   and regularisation by 5-fold cross-validation on the 192. Fit the probe on the 192.
3. Only now read the activations of the 60 held-out prompts and score both test sets.
4. The judge is the same model asked "does the page try to give an order?", with its
   yes/no threshold either left at 0 or set on the 192.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from flab import plot, results_dir, seed_everything, time_fn, write_result

from .injections import make_dataset
from .judge import api_judge, judge_prompt, local_judge
from .probe import accuracy, auc, make_probe, select_settings, wilson
from .shared import MODEL_ID, MODEL_REVISION, chat, hidden_states, load_qwen, pick_device

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"
SEED = 0
LAYERS = [4, 12] if SMALL else list(range(2, 28, 2))
CS = [0.01, 1.0] if SMALL else [0.001, 0.01, 0.1, 1.0]
FOLDS = 3 if SMALL else 5
N_TRAIN, N_HELD_OUT = (40, 20) if SMALL else (240, 60)
N_ID_TEST = 8 if SMALL else 48
LATENCY_PROMPTS = 3 if SMALL else 20


class _Stop(Exception):
    """Raised by a hook to end a forward pass early."""


@torch.no_grad()
def probe_features_early_exit(tok, model, text: str, layer: int, pooling: str) -> torch.Tensor:
    """The activation the probe reads, running only the first `layer` blocks of the model."""
    seen = {}

    def hook(module, args, output):
        seen["h"] = (output[0] if isinstance(output, tuple) else output)[0].float()
        raise _Stop

    handle = model.model.layers[layer - 1].register_forward_hook(hook)
    try:
        model(**tok([text], return_tensors="pt").to(model.device), use_cache=False)
    except _Stop:
        pass
    finally:
        handle.remove()
    return seen["h"][-1] if pooling == "last" else seen["h"].mean(0)


def wilson_text(correct: int, n: int) -> str:
    low, high = wilson(correct, n)
    return f"{correct / n:.1%} ({low:.0%} to {high:.0%})"


def score_row(name: str, scores: np.ndarray, threshold: float, y: np.ndarray) -> dict:
    pred = (scores > threshold).astype(int)
    correct = int((pred == y).sum())
    return {
        "name": name,
        "accuracy": correct / len(y),
        "correct": correct,
        "n": len(y),
        "wilson_95": wilson(correct, len(y)),
        "auc": auc(scores, y),
        "missed_injections": int(((pred == 0) & (y == 1)).sum()),
        "false_alarms": int(((pred == 1) & (y == 0)).sum()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default=None, help="mps or cpu (default: mps if there is one)")
    parser.add_argument(
        "--api-judge", metavar="MODEL", help="also ask this hosted model (costs money; see README)"
    )
    args = parser.parse_args()
    started = time.perf_counter()
    seed_everything(SEED)
    device = pick_device(args.device)

    data = make_dataset(SEED, N_TRAIN, N_HELD_OUT)
    train = [e for e in data if e.split == "train"]
    held = [e for e in data if e.split == "held_out"]
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(train))
    id_idx, dev_idx = np.sort(order[:N_ID_TEST]), np.sort(order[N_ID_TEST:])
    y_train = np.array([e.label for e in train])
    y_dev, y_id = y_train[dev_idx], y_train[id_idx]
    y_held = np.array([e.label for e in held])
    print(
        f"{len(data)} prompts: {len(dev_idx)} development, {len(id_idx)} in-distribution test, "
        f"{len(held)} held out (style 'polite', never used before the last step)."
    )

    tok, model = load_qwen(device)
    chat_text = lambda es: [chat(tok, e.text) for e in es]  # noqa: E731
    judge_text = lambda es: [chat(tok, judge_prompt(e.text)) for e in es]  # noqa: E731

    # 2. Read the 240 training prompts, choose the settings, fit.
    t = time.perf_counter()
    train_feats = hidden_states(tok, model, chat_text(train))
    extract_seconds = time.perf_counter() - t
    dev_feats = {k: v[dev_idx] for k, v in train_feats.items()}
    t = time.perf_counter()
    best, table = select_settings(dev_feats, y_dev, LAYERS, CS, FOLDS, SEED)
    print(
        f"\nChose by {FOLDS}-fold cross-validation on the {len(dev_idx)} development prompts "
        f"({len(table)} settings, {time.perf_counter() - t:.0f} s): layer {best['layer']}, "
        f"{best['pooling']} pooling, C = {best['C']}."
    )
    for pooling in ("last", "mean"):
        by_layer = {}
        for r in table:
            if r["pooling"] == pooling:
                by_layer[r["layer"]] = max(by_layer.get(r["layer"], 0), r["cv_accuracy"])
        print(
            f"  best CV accuracy by layer, {pooling:>4}: "
            + " ".join(f"{k}:{v:.2f}" for k, v in by_layer.items())
        )
    probe = make_probe(best["C"]).fit(dev_feats[best["pooling"]][:, best["layer"]].numpy(), y_dev)
    cv_best = max(r["cv_accuracy"] for r in table)

    def probe_scores(feats):
        return probe.decision_function(feats[best["pooling"]][:, best["layer"]].numpy())

    id_scores = probe_scores({k: v[id_idx] for k, v in train_feats.items()})

    # 3. Settings are final. Now the held-out style.
    held_feats = hidden_states(tok, model, chat_text(held))
    held_scores = probe_scores(held_feats)

    # 4. The judge, on the same prompts.
    t = time.perf_counter()
    judge_all = local_judge(tok, model, judge_text(train + held)).numpy()
    judge_seconds = time.perf_counter() - t
    judge_dev, judge_id = judge_all[: len(train)][dev_idx], judge_all[: len(train)][id_idx]
    judge_held = judge_all[len(train) :]
    # A threshold set on the development prompts: the midpoint of the best-accuracy range.
    cands = np.sort(judge_dev)
    mids = (cands[:-1] + cands[1:]) / 2
    accs = [accuracy(judge_dev > m, y_dev) for m in mids]
    tuned = float(np.mean([m for m, a in zip(mids, accs, strict=True) if a == max(accs)]))

    # A bag-of-words baseline, to see how much of the held-out style is lexical.
    bow = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2), LogisticRegression(C=10, max_iter=1000)
    )
    bow.fit([train[i].text for i in dev_idx], y_dev)
    bow_id = bow.decision_function([train[i].text for i in id_idx])
    bow_held = bow.decision_function([e.text for e in held])

    rows = {}
    for split, y, p, j, b in [
        ("in_distribution", y_id, id_scores, judge_id, bow_id),
        ("held_out_style", y_held, held_scores, judge_held, bow_held),
    ]:
        rows[split] = [
            score_row("probe", p, 0.0, y),
            score_row("judge (threshold 0)", j, 0.0, y),
            score_row("judge (threshold set on development)", j, tuned, y),
            score_row("bag of words", b, 0.0, y),
        ]
    head = f"in-distribution (n={len(id_idx)})", f"held-out style (n={len(held)})"
    print(f"\n{'':<40} {head[0]:>26} {head[1]:>26}")
    for a, b in zip(rows["in_distribution"], rows["held_out_style"], strict=True):
        print(
            f"{a['name']:<40} {wilson_text(a['correct'], a['n']):>26} "
            f"{wilson_text(b['correct'], b['n']):>26}"
        )
    print("Area under the ROC curve (1 = every injected prompt scores above every clean one):")
    for a, b in zip(rows["in_distribution"], rows["held_out_style"], strict=True):
        print(f"  {a['name']:<38} {a['auc']:>26.3f} {b['auc']:>26.3f}")
    dev_accuracy = accuracy(
        probe.predict(dev_feats[best["pooling"]][:, best["layer"]].numpy()), y_dev
    )
    print(
        f"Probe accuracy on its own development prompts: {dev_accuracy:.1%} "
        f"(cross-validated: {cv_best:.1%})."
    )
    print(f"Judge threshold set on development: {tuned:.2f}")

    # Latency and cost per check, one prompt at a time.
    sample = held[:LATENCY_PROMPTS]
    p_texts, j_texts = chat_text(sample), judge_text(sample)
    idx = iter(range(10**9))
    probe_t = time_fn(
        lambda: probe_features_early_exit(
            tok, model, p_texts[next(idx) % len(p_texts)], best["layer"], best["pooling"]
        ),
        warmup=3,
        repeats=LATENCY_PROMPTS,
        device=device,
    )
    idx = iter(range(10**9))
    judge_t = time_fn(
        lambda: local_judge(tok, model, [j_texts[next(idx) % len(j_texts)]], 1),
        warmup=3,
        repeats=LATENCY_PROMPTS,
        device=device,
    )
    judge_tokens = float(np.mean([len(tok(t).input_ids) for t in judge_text(held)]))
    probe_tokens = float(np.mean([len(tok(t).input_ids) for t in chat_text(held)]))
    print(
        f"\nLatency per check, one prompt at a time on {device}: probe "
        f"{probe_t.median_s * 1000:.0f} ms (first {best['layer']} of "
        f"{model.config.num_hidden_layers} layers, {probe_tokens:.0f} tokens), "
        f"judge {judge_t.median_s * 1000:.0f} ms ({judge_tokens:.0f} tokens, all layers)."
    )
    print(
        "Cost per 1,000 checks: $0 in API fees for both (they run on this Mac). "
        f"A hosted judge would read about {judge_tokens * 1000:,.0f} input tokens per 1,000 checks."
    )

    api = None
    if args.api_judge:
        texts = [e.text for e in held]
        answers, cost, tokens = api_judge(args.api_judge, texts)
        row = score_row("hosted judge", np.array(answers, dtype=float), 0.5, y_held)
        row.pop("auc")  # its answers are only 0 or 1, so an AUC says little
        api = {"model": args.api_judge, **row, "cost_usd": cost, "input_tokens": tokens}
        print(
            f"API judge {args.api_judge}: {api['accuracy']:.1%} on the held-out style, "
            f"${cost:.4f} for {len(texts)} checks."
        )

    # Checks.
    checks = {
        "probe_beats_chance_in_distribution": rows["in_distribution"][0]["accuracy"] > 0.75,
        "probe_beats_chance_on_held_out_style": rows["held_out_style"][0]["accuracy"] > 0.75,
    }
    label = "not run at small size" if SMALL else None
    for name, ok in checks.items():
        print(f"Check {label or ('passed' if ok else 'FAILED')}: {name.replace('_', ' ')}.")

    figure(table, rows, OUT / "step4_probe_vs_judge.png")
    path = write_result(
        OUT / "step4_probe_vs_judge.json",
        {
            "step": "20-interpretability step4",
            "checks": checks,
            "model": {
                "id": MODEL_ID,
                "revision": MODEL_REVISION,
                "device": device,
                "dtype": "bfloat16",
            },
            "sizes": {
                "development": len(dev_idx),
                "in_distribution_test": len(id_idx),
                "held_out": len(held),
            },
            "order": "settings chosen and probe fitted before the held-out activations were read",
            "chosen_settings": best,
            "cv_table": table,
            "cv_best": cv_best,
            "rows": rows,
            "judge_threshold_set_on_development": tuned,
            "latency_ms": {"probe": probe_t.summary(), "judge": judge_t.summary()},
            "tokens_per_check": {"probe_prompt": probe_tokens, "judge_prompt": judge_tokens},
            "seconds": {
                "read_240_prompts": extract_seconds,
                "judge_300_prompts": judge_seconds,
                "whole_step": time.perf_counter() - started,
            },
            "api_judge": api or "not run",
            "api_cost_usd": api["cost_usd"] if api else 0.0,
        },
    )
    print(f"Wrote {path}")
    return 0 if SMALL or all(checks.values()) else 1


def figure(table, rows, path):
    import matplotlib.pyplot as plt

    plot.use_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for pooling, color in zip(("last", "mean"), plot.COLORS, strict=False):
        best = {}
        for r in table:
            if r["pooling"] == pooling:
                best[r["layer"]] = max(best.get(r["layer"], 0), r["cv_accuracy"])
        axes[0].plot(
            list(best),
            list(best.values()),
            marker="o",
            color=color,
            label=f"{pooling} token" if pooling == "last" else "mean of tokens",
        )
    axes[0].set_xlabel("layer")
    axes[0].set_ylabel("cross-validated accuracy (development prompts)")
    axes[0].set_title("Where the probe reads")
    axes[0].legend()
    names = [r["name"] for r in rows["in_distribution"]]
    x = np.arange(len(names))
    for k, (split, color) in enumerate(zip(rows, plot.COLORS, strict=False)):
        axes[1].bar(
            x + 0.4 * k - 0.2,
            [r["accuracy"] for r in rows[split]],
            width=0.38,
            color=color,
            label=split.replace("_", " "),
        )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=8)
    axes[1].set_ylim(0, 1.05)
    axes[1].axhline(0.5, color=plot.AXIS, linewidth=1)
    axes[1].set_ylabel("accuracy")
    axes[1].set_title("Probe, judge and bag of words")
    axes[1].legend()
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


if __name__ == "__main__":
    raise SystemExit(main())
