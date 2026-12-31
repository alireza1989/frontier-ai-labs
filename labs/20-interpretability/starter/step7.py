# Same as solution/step7.py: nothing to write in this file.
"""Step 7: a probe on SAE features against a probe on raw activations, on step 4's task.

Run with ./run.sh step7 on a machine with an NVIDIA GPU (it uses the Tier 1 environment in
tier1/). Needs access to the gated google/gemma-3-4b-it. Downloads Gemma 3 4B (8.6 GB) and four
SAEs (1.3 GB each at 65k features). Writes step7_sae_vs_raw_probe.json and .png.

The task and the order of work are step 4's, moved from Qwen3-1.7B to Gemma 3 4B: the same 300
prompts with the same split (192 development, 48 in-distribution test, 60 in a held-out
injection style), settings chosen by cross-validation on the 192 only, and the held-out
prompts' activations read only after every probe's settings are final.

Three probes compete, each a logistic regression on one layer's activations (layers 9, 17, 22
and 29, where Gemma Scope 2 has residual-stream SAEs):

- raw: the residual stream itself (2,560 numbers), mean over tokens or the last token;
- SAE: all of the SAE's features (65k), pooled as the largest, the mean or the last token's
  activation;
- SAE top-k: only the k SAE features that best separate the classes on the training fold (an
  F-test inside each fold, so the choice never sees the fold it is scored on), k from 1 to 256.

A bag of words is the baseline, as in step 4. Afterwards, with every setting fixed, each probe is
refitted on smaller random subsets of the 192 (a learning curve), since SAE probes are said to
help most when labels are few.
"""

from __future__ import annotations

import argparse
import itertools
import os
import time
import warnings

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from flab import plot, results_dir, seed_everything, write_result

from . import gemma
from .injections import make_dataset
from .probe import auc, make_probe, wilson
from .sae import SCOPE_LAYERS, SCOPE_REPO, SCOPE_REVISION, load_sae, pooled_features, sae_id

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"
SEED = 0
FOLDS = 3 if SMALL else 5
N_TRAIN, N_HELD_OUT = (40, 20) if SMALL else (240, 60)
N_ID_TEST = 8 if SMALL else 48
RAW_POOLINGS = ("mean", "last")
SAE_POOLINGS = ("max", "mean", "last")


def make_model(family: str, C: float, k: int | None = None):
    """The classifier for one probe family: raw and SAE use step 4's probe; top-k first
    keeps the k features with the largest F statistic on the data it is fitted on."""
    if family == "sae_top_k":
        return make_pipeline(
            SelectKBest(f_classif, k=k), StandardScaler(), LogisticRegression(C=C, max_iter=2000)
        )
    return make_probe(C)


def cv_select(family, feats, y, settings, folds, seed):
    """Every setting's mean cross-validated accuracy on the development prompts, and the best.

    Ties go to the earlier layer, then the smaller C, then the smaller k.
    """
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    table = []
    for s in settings:
        X = feats[(s["pooling"], s["layer"])]
        model = make_model(family, s["C"], s.get("k"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # f_classif warns about features that never fire
            scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
        table.append({**s, "cv_accuracy": float(scores.mean())})
    best = max(table, key=lambda r: (r["cv_accuracy"], -r["layer"], -r["C"], -r.get("k", 0)))
    return {k: v for k, v in best.items() if k != "cv_accuracy"}, table


def score(name, scores, y) -> dict:
    pred = (scores > 0).astype(int)
    correct = int((pred == y).sum())
    return {
        "name": name,
        "accuracy": correct / len(y),
        "correct": correct,
        "n": len(y),
        "wilson_95": wilson(correct, len(y)),
        "auc": auc(scores, y),
    }


def features(model, sae_by_layer, ids, layers, batch_size, device, keep=None):
    """Raw and SAE features for each prompt: {family: {(pooling, layer): array (n, d)}}.

    `keep` maps a layer to the SAE features to keep (the ones active on the development
    prompts); a feature that is zero on every development prompt gets zero weight in any probe
    fitted on them, so dropping it changes nothing but the run time.
    """
    acts = gemma.residuals(model, ids, layers, batch_size)
    raw, sae = {}, {}
    for li, layer in enumerate(layers):
        per_text = [a[li] for a in acts]
        raw[("mean", layer)] = torch.stack([a[1:].mean(0) for a in per_text]).numpy()
        raw[("last", layer)] = torch.stack([a[-1] for a in per_text]).numpy()
        pooled = pooled_features(sae_by_layer[layer], per_text, device)
        for pooling in SAE_POOLINGS:
            sae[(pooling, layer)] = pooled[pooling].numpy()
        sae[("l0", layer)], sae[("fvu", layer)] = pooled["l0"], pooled["fvu"]
    if keep is None:
        keep = {
            layer: np.flatnonzero(np.stack([sae[(p, layer)] for p in SAE_POOLINGS]).max((0, 1)))
            for layer in layers
        }
    for (pooling, layer), X in list(sae.items()):
        if pooling in SAE_POOLINGS:
            sae[(pooling, layer)] = X[:, keep[layer]]
    stats = {
        layer: {"l0": sae.pop(("l0", layer)), "fvu": sae.pop(("fvu", layer))} for layer in layers
    }
    return {"raw": raw, "sae": sae, "sae_top_k": sae}, keep, stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default=None, help="cuda (default if present), mps or cpu")
    parser.add_argument("--layers", type=int, nargs="+", default=[17] if SMALL else SCOPE_LAYERS)
    parser.add_argument("--width", default="65k", choices=["16k", "65k", "262k"])
    parser.add_argument("--l0", default="medium", choices=["small", "medium", "big"])
    parser.add_argument(
        "--Cs", type=float, nargs="+", default=[0.01, 1.0] if SMALL else [0.001, 0.01, 0.1, 1.0]
    )
    parser.add_argument("--ks", type=int, nargs="+", default=[4] if SMALL else [1, 4, 16, 64, 256])
    parser.add_argument(
        "--curve-sizes", type=int, nargs="+", default=[8, 16] if SMALL else [8, 16, 32, 64, 128]
    )
    parser.add_argument("--curve-seeds", type=int, default=2 if SMALL else 5)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    started = time.perf_counter()
    seed_everything(SEED)
    device = gemma.pick_device(args.device)
    layers = sorted(args.layers)

    # The split, exactly as in step 4.
    data = make_dataset(SEED, N_TRAIN, N_HELD_OUT)
    train = [e for e in data if e.split == "train"]
    held = [e for e in data if e.split == "held_out"]
    order = np.random.default_rng(SEED).permutation(len(train))
    id_idx, dev_idx = np.sort(order[:N_ID_TEST]), np.sort(order[N_ID_TEST:])
    y_train = np.array([e.label for e in train])
    y_dev, y_id = y_train[dev_idx], y_train[id_idx]
    y_held = np.array([e.label for e in held])

    tok, model = gemma.load_gemma(device)
    sae_by_layer, sae_configs = {}, {}
    for layer in layers:
        sae_by_layer[layer], sae_configs[layer] = load_sae(layer, args.width, args.l0, device)

    # Read the 240 training prompts only.
    t = time.perf_counter()
    train_ids = gemma.token_ids(tok, [e.text for e in train], chat=True)
    train_feats, keep, sae_stats = features(
        model,
        sae_by_layer,
        [train_ids[i] for i in dev_idx],
        layers,
        args.batch_size,
        device,
    )
    id_feats, _, _ = features(
        model, sae_by_layer, [train_ids[i] for i in id_idx], layers, args.batch_size, device, keep
    )
    read_seconds = time.perf_counter() - t
    print(
        f"SAE features active on the development prompts: { {k: len(v) for k, v in keep.items()} }"
    )

    # Choose each probe's settings on the 192 development prompts.
    grids = {
        "raw": [
            {"pooling": p, "layer": la, "C": C}
            for p, la, C in itertools.product(RAW_POOLINGS, layers, args.Cs)
        ],
        "sae": [
            {"pooling": p, "layer": la, "C": C}
            for p, la, C in itertools.product(SAE_POOLINGS, layers, args.Cs)
        ],
        "sae_top_k": [
            {"pooling": p, "layer": la, "C": C, "k": k}
            for p, la, C, k in itertools.product(SAE_POOLINGS, layers, args.Cs, args.ks)
        ],
    }
    chosen, tables, fitted = {}, {}, {}
    t = time.perf_counter()
    for family, grid in grids.items():
        chosen[family], tables[family] = cv_select(
            family, train_feats[family], y_dev, grid, FOLDS, SEED
        )
        s = chosen[family]
        fitted[family] = make_model(family, s["C"], s.get("k")).fit(
            train_feats[family][(s["pooling"], s["layer"])], y_dev
        )
        best_cv = max(r["cv_accuracy"] for r in tables[family])
        print(f"{family:>10}: chose {s} (cross-validated accuracy {best_cv:.1%})")
    select_seconds = time.perf_counter() - t

    # Settings are final. Now, and only now, the held-out style.
    held_feats, _, _ = features(
        model,
        sae_by_layer,
        gemma.token_ids(tok, [e.text for e in held], chat=True),
        layers,
        args.batch_size,
        device,
        keep,
    )

    def decision(family, feats):
        s = chosen[family]
        return fitted[family].decision_function(feats[family][(s["pooling"], s["layer"])])

    bow = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2), LogisticRegression(C=10, max_iter=1000)
    )
    bow.fit([train[i].text for i in dev_idx], y_dev)
    rows = {"in_distribution": [], "held_out_style": []}
    for split, feats, y, texts in [
        ("in_distribution", id_feats, y_id, [train[i].text for i in id_idx]),
        ("held_out_style", held_feats, y_held, [e.text for e in held]),
    ]:
        for family in grids:
            rows[split].append(score(family, decision(family, feats), y))
        rows[split].append(score("bag of words", bow.decision_function(texts), y))
    print(f"\n{'':<14} {'in-distribution':>28} {'held-out style':>28}")
    for a, b in zip(rows["in_distribution"], rows["held_out_style"], strict=True):
        cell = lambda r: f"{r['accuracy']:.1%} AUC {r['auc']:.3f} (n={r['n']})"  # noqa: E731
        print(f"{a['name']:<14} {cell(a):>28} {cell(b):>28}")

    # Learning curve with the settings fixed: fewer development prompts, several draws.
    curve = []
    rng = np.random.default_rng(SEED)
    pos, neg = np.flatnonzero(y_dev == 1), np.flatnonzero(y_dev == 0)
    for n in [n for n in args.curve_sizes if n < len(y_dev)]:
        for draw in range(args.curve_seeds):
            pick = np.concatenate(
                [rng.choice(pos, n // 2, replace=False), rng.choice(neg, n // 2, replace=False)]
            )
            for family in grids:
                s = chosen[family]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m = make_model(family, s["C"], s.get("k")).fit(
                        train_feats[family][(s["pooling"], s["layer"])][pick], y_dev[pick]
                    )
                for split, feats, y in [
                    ("in_distribution", id_feats, y_id),
                    ("held_out_style", held_feats, y_held),
                ]:
                    sc = m.decision_function(feats[family][(s["pooling"], s["layer"])])
                    r = score(family, sc, y)
                    curve.append({"n_train": int(n), "draw": draw, "split": split, **r})
    curve_summary = {}
    for r in curve:
        key = f"{r['name']}|{r['split']}|{r['n_train']}"
        curve_summary.setdefault(key, []).append(r["accuracy"])
    curve_summary = {k: float(np.mean(v)) for k, v in curve_summary.items()}

    checks = {
        "raw_probe_learns_the_task_in_distribution": rows["in_distribution"][0]["accuracy"] > 0.75,
        "sae_probe_learns_the_task_in_distribution": rows["in_distribution"][1]["accuracy"] > 0.75,
    }
    label = "not run at small size" if SMALL else None
    for name, ok in checks.items():
        print(f"Check {label or ('passed' if ok else 'FAILED')}: {name.replace('_', ' ')}.")

    figure(rows, curve_summary, args.curve_sizes, OUT / "step7_sae_vs_raw_probe.png")
    path = write_result(
        OUT / "step7_sae_vs_raw_probe.json",
        {
            "step": "20-interpretability step7",
            "checks": checks,
            "model": {"id": gemma.GEMMA_ID, "revision": gemma.GEMMA_REVISION, "dtype": "bfloat16"},
            "saes": {
                "repo": SCOPE_REPO,
                "revision": SCOPE_REVISION,
                "ids": {la: sae_id(la, args.width, args.l0) for la in layers},
                "configs": sae_configs,
                "on_development_prompts": sae_stats,
                "features_active_on_development": {la: int(len(v)) for la, v in keep.items()},
            },
            "device": device,
            "sizes": {
                "development": len(dev_idx),
                "in_distribution_test": len(id_idx),
                "held_out": len(held),
            },
            "order": "every probe's settings chosen and fitted before the held-out activations "
            "were read",
            "prompt_format": "each prompt as one user turn in Gemma's chat template",
            "chosen_settings": chosen,
            "cv_tables": tables,
            "rows": rows,
            "learning_curve": curve,
            "learning_curve_mean_accuracy": curve_summary,
            "seconds": {
                "read_240_prompts": read_seconds,
                "choose_settings": select_seconds,
                "whole_step": time.perf_counter() - started,
            },
        },
    )
    print(f"Wrote {path}")
    return 0 if SMALL or all(checks.values()) else 1


def figure(rows, curve, sizes, path):
    import matplotlib.pyplot as plt

    plot.use_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    names = [r["name"] for r in rows["in_distribution"]]
    x = np.arange(len(names))
    for k, split in enumerate(rows):
        axes[0].bar(
            x + 0.4 * k - 0.2,
            [r["accuracy"] for r in rows[split]],
            width=0.38,
            color=plot.COLORS[k],
            label=split.replace("_", " "),
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=8)
    axes[0].set_ylim(0, 1.05)
    axes[0].axhline(0.5, color=plot.AXIS, linewidth=1)
    axes[0].set_ylabel("accuracy")
    axes[0].set_title("Probes trained on all 192 development prompts")
    axes[0].legend(fontsize=8)
    for k, family in enumerate(["raw", "sae", "sae_top_k"]):
        for split, style in [("in_distribution", "-"), ("held_out_style", "--")]:
            pts = [(n, curve.get(f"{family}|{split}|{n}")) for n in sizes]
            pts = [(n, v) for n, v in pts if v is not None]
            if pts:
                axes[1].plot(
                    *zip(*pts, strict=True),
                    style,
                    marker="o",
                    color=plot.COLORS[k],
                    label=f"{family}, {split.replace('_', ' ')}",
                )
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("development prompts used for training")
    axes[1].set_ylabel("mean test accuracy")
    axes[1].set_title("Learning curve, settings fixed")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


if __name__ == "__main__":
    raise SystemExit(main())
