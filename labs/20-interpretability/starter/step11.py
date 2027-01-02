# Same as solution/step11.py: nothing to write in this file.
"""Step 11: train a small sparse autoencoder with SAELens and race it against logistic regression.

Run with ./run.sh step11 on a machine with an NVIDIA GPU of 24 GB or more (it uses the Tier 1
environment in tier1/). Downloads Qwen2.5-0.5B (1 GB) and streams FineWeb-Edu text from the
Hub; lab 03's datasets too (a few MB). Writes step11_own_sae.json and .png. The SAE itself is
saved to outputs/step11_sae/ (git ignores it); `--reuse-sae` skips training and reads it.
FLAB_SMALL=1 trains on 400,000 tokens with 2,048 features and runs every part on a few prompts.

Three parts:

1. Train a TopK SAE (16,384 features, 64 active per token) on the residual stream after block 12
   of Qwen2.5-0.5B's 24, on FineWeb-Edu text, with SAELens 6.59.1.
2. Score the SAE itself on text it never saw (another file of FineWeb-Edu): the variance it
   leaves unexplained, features that never fire, and how much of the model's next-token loss
   survives putting the reconstruction in place of the layer.
3. Race it against logistic regression on two probe tasks, always at the SAE's layer:
   - step 4's task, the 300 prompts with and without an injected order, with step 7's method:
     the same split, the same three probe families (raw residual stream, all SAE features, the
     k best SAE features), settings chosen by cross-validation on the 192 development prompts,
     the held-out injection style read only after that, a bag of words, and a learning curve;
   - step 10's task, which domain a single token comes from, on lab 03's text, where step 4's
     task leaves every probe at 100%: raw residual stream, all SAE features and the k best,
     the regularisation (and k) chosen on development windows, scored on test windows.
   Chance is 50% on the first task and 25% on the second.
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
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from flab import plot, results_dir, seed_everything, write_result

from . import experts as ex
from . import gemma, linear
from . import own_sae as osae
from .gemma import residuals
from .injections import make_dataset
from .probe import wilson
from .sae import pooled_features
from .step7 import cv_select, make_model, score

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"
SEED = 0
FOLDS = 3 if SMALL else 5
N_TRAIN, N_HELD_OUT = (40, 20) if SMALL else (240, 60)
N_ID_TEST = 8 if SMALL else 48
RAW_POOLINGS = ("mean", "last")
SAE_POOLINGS = ("max", "mean", "last")
# Step 10's text and split, for the token task.
WINDOW = 64 if SMALL else 512
SKIP = 0 if SMALL else 8
TOK_TRAIN, TOK_DEV, TOK_TEST = (4, 2, 2) if SMALL else (40, 8, 16)
SAE_DIR = "outputs/step11_sae" + ("_small" if SMALL else "")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default=None, help="cuda (default if present), mps or cpu")
    parser.add_argument("--layer", type=int, default=12)
    parser.add_argument("--d-sae", type=int, default=2048 if SMALL else 16384)
    parser.add_argument("--k", type=int, default=32 if SMALL else 64)
    parser.add_argument("--tokens", type=int, default=400_000 if SMALL else 100_000_000)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--reuse-sae", action="store_true", help=f"read the SAE from {SAE_DIR}")
    parser.add_argument("--eval-seqs", type=int, default=8 if SMALL else 200)
    parser.add_argument("--Cs", type=float, nargs="+", default=[0.001, 0.01, 0.1, 1.0])
    parser.add_argument("--ks", type=int, nargs="+", default=[4] if SMALL else [1, 4, 16, 64, 256])
    parser.add_argument(
        "--curve-sizes", type=int, nargs="+", default=[8, 16] if SMALL else [8, 16, 32, 64, 128]
    )
    parser.add_argument("--curve-seeds", type=int, default=2 if SMALL else 5)
    args = parser.parse_args()
    started = time.perf_counter()
    seed_everything(SEED)
    device = args.device or gemma.pick_device()
    layer = args.layer

    # 1. Train the SAE (or read the one trained before).
    tok, model = osae.load_qwen(device)
    cfg = osae.runner_config(layer, args.d_sae, args.k, args.tokens, device, SAE_DIR, lr=args.lr)
    t = time.perf_counter()
    if args.reuse_sae:
        from sae_lens import SAE

        sae = SAE.load_from_disk(SAE_DIR, device=device)
        print(f"Read the SAE from {SAE_DIR}.")
    else:
        sae = osae.train(cfg, model, tok, osae.stream(osae.TRAIN_FILE))
    train_seconds = time.perf_counter() - t
    sae.eval()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # 2. Score it on held-out text.
    t = time.perf_counter()
    seqs = osae.eval_sequences(tok, args.eval_seqs, 256 if SMALL else 512)
    quality = osae.evaluate(model, sae, layer, seqs)
    quality["seconds"] = time.perf_counter() - t
    first = first_position_norm(model, layer, seqs[:16])
    print(
        f"SAE on {quality['tokens']:,} held-out tokens: {quality['fvu']:.1%} of the variance "
        f"unexplained, L0 {quality['l0']:.1f}, {quality['dead_share']:.1%} of features dead, "
        f"loss {quality['loss']['clean']:.3f} clean, {quality['loss']['spliced']:.3f} with the "
        f"SAE, {quality['loss']['zero']:.3f} with zeros: {quality['loss_recovered']:.1%} recovered."
    )

    # 3a. Step 4's task, with step 7's method.
    injection = injection_task(tok, model, sae, layer, device, args)

    # 3b. Step 10's task: the domain of one token.
    domain = domain_task(tok, model, sae, layer, device, args)

    checks = {
        "sae_reconstructs_most_of_the_variance": quality["fvu"] < 0.5,
        "sae_keeps_most_of_the_loss": quality["loss_recovered"] > 0.5,
        "raw_probe_learns_the_injection_task_in_distribution": injection["rows"]["in_distribution"][
            0
        ]["accuracy"]
        > 0.75,
        "sae_probe_learns_the_injection_task_in_distribution": injection["rows"]["in_distribution"][
            1
        ]["accuracy"]
        > 0.75,
        "every_token_probe_above_chance": all(
            r["wilson_95"][0] > 0.25 for r in domain["rows"] if "wilson_95" in r
        ),
    }
    label = "not run at small size" if SMALL else None
    for name, ok in checks.items():
        print(f"Check {label or ('passed' if ok else 'FAILED')}: {name.replace('_', ' ')}.")

    figure(injection, domain, args.curve_sizes, OUT / "step11_own_sae.png")
    path = write_result(
        OUT / "step11_own_sae.json",
        {
            "step": "20-interpretability step11",
            "checks": checks,
            "model": {"id": osae.MODEL_ID, "revision": osae.MODEL_REVISION, "dtype": "bfloat16"},
            "layer": layer,
            "layer_meaning": "output of decoder block `layer` (0-based) of 24",
            "device": device,
            "sae": {
                "trained_here": not args.reuse_sae,
                "architecture": "topk",
                "d_in": 896,
                "d_sae": args.d_sae,
                "k": args.k,
                "training_tokens": args.tokens,
                "lr": args.lr,
                "context_size": cfg.context_size,
                "batch_tokens": cfg.train_batch_size_tokens,
                "data": osae.data_url(osae.TRAIN_FILE),
                "eval_data": osae.data_url(osae.EVAL_FILE),
                "saved_to": SAE_DIR,
                "train_seconds": train_seconds,
            },
            "first_position_norm": first,
            "quality_on_held_out_text": quality,
            "injection_task": injection,
            "domain_task": domain,
            "peak_gpu_memory_gb_after_training": torch.cuda.max_memory_allocated() / 1e9
            if torch.cuda.is_available()
            else None,
            "seconds": {"whole_step": time.perf_counter() - started},
        },
    )
    print(f"Wrote {path}")
    return 0 if SMALL or all(checks.values()) else 1


@torch.no_grad()
def first_position_norm(model, layer, seqs) -> dict:
    """The residual stream's norm at position 0 against the rest, at the SAE's layer: the
    reason position 0 is left out of training and of every pooled feature."""
    acts = residuals(model, seqs, [layer], batch_size=8)
    first = torch.stack([a[0, 0].norm() for a in acts])
    rest = torch.cat([a[0, 1:].norm(dim=-1) for a in acts])
    return {
        "position_0_mean": float(first.mean()),
        "other_positions_mean": float(rest.mean()),
        "ratio": float(first.mean() / rest.mean()),
    }


def prompt_features(model, sae, ids, layer, device, keep=None):
    """Raw and SAE features for each prompt at the SAE's layer, pooled as in step 7 (position 0
    skipped): {family: {(pooling, layer): array}}. Features that fire on no development prompt
    are dropped, as in step 7 (they would get zero weight anyway)."""
    acts = residuals(model, ids, [layer], batch_size=8)
    per_text = [a[0] for a in acts]
    raw = {
        ("mean", layer): torch.stack([a[1:].mean(0) for a in per_text]).numpy(),
        ("last", layer): torch.stack([a[-1] for a in per_text]).numpy(),
    }
    pooled = pooled_features(sae, per_text, device)
    if keep is None:
        keep = np.flatnonzero(np.stack([pooled[p].numpy() for p in SAE_POOLINGS]).max((0, 1)))
    feats = {(p, layer): pooled[p].numpy()[:, keep] for p in SAE_POOLINGS}
    return {"raw": raw, "sae": feats, "sae_top_k": feats}, keep


def injection_task(tok, model, sae, layer, device, args) -> dict:
    """Step 4's prompts and split, probed with step 7's method at the SAE's layer. The prompts
    go in as plain text: Qwen2.5-0.5B is a base model, with no chat format of its own."""
    data = make_dataset(SEED, N_TRAIN, N_HELD_OUT)
    train = [e for e in data if e.split == "train"]
    held = [e for e in data if e.split == "held_out"]
    order = np.random.default_rng(SEED).permutation(len(train))
    id_idx, dev_idx = np.sort(order[:N_ID_TEST]), np.sort(order[N_ID_TEST:])
    y_train = np.array([e.label for e in train])
    y_dev, y_id = y_train[dev_idx], y_train[id_idx]
    y_held = np.array([e.label for e in held])
    ids = lambda texts: [tok(t).input_ids for t in texts]  # noqa: E731
    train_ids = ids([e.text for e in train])

    dev_feats, keep = prompt_features(model, sae, [train_ids[i] for i in dev_idx], layer, device)
    id_feats, _ = prompt_features(model, sae, [train_ids[i] for i in id_idx], layer, device, keep)
    grids = {
        "raw": [
            {"pooling": p, "layer": layer, "C": C}
            for p, C in itertools.product(RAW_POOLINGS, args.Cs)
        ],
        "sae": [
            {"pooling": p, "layer": layer, "C": C}
            for p, C in itertools.product(SAE_POOLINGS, args.Cs)
        ],
        "sae_top_k": [
            {"pooling": p, "layer": layer, "C": C, "k": k}
            for p, C, k in itertools.product(SAE_POOLINGS, args.Cs, args.ks)
        ],
    }
    chosen, tables, fitted = {}, {}, {}
    for family, grid in grids.items():
        chosen[family], tables[family] = cv_select(
            family, dev_feats[family], y_dev, grid, FOLDS, SEED
        )
        s = chosen[family]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted[family] = make_model(family, s["C"], s.get("k")).fit(
                dev_feats[family][(s["pooling"], layer)], y_dev
            )
        best_cv = max(r["cv_accuracy"] for r in tables[family])
        print(f"{family:>10}: chose {s} (cross-validated accuracy {best_cv:.1%})")

    # Settings are final. Now, and only now, the held-out style.
    held_feats, _ = prompt_features(model, sae, ids([e.text for e in held]), layer, device, keep)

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
            s = chosen[family]
            sc = fitted[family].decision_function(feats[family][(s["pooling"], layer)])
            rows[split].append(score(family, sc, y))
        rows[split].append(score("bag of words", bow.decision_function(texts), y))
    print(f"\n{'':<14} {'in-distribution':>28} {'held-out style':>28}")
    for a, b in zip(rows["in_distribution"], rows["held_out_style"], strict=True):
        cell = lambda r: f"{r['accuracy']:.1%} AUC {r['auc']:.3f} (n={r['n']})"  # noqa: E731
        print(f"{a['name']:<14} {cell(a):>28} {cell(b):>28}")

    # Learning curve with the settings fixed, as in step 7.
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
                        dev_feats[family][(s["pooling"], layer)][pick], y_dev[pick]
                    )
                for split, feats, y in [
                    ("in_distribution", id_feats, y_id),
                    ("held_out_style", held_feats, y_held),
                ]:
                    sc = m.decision_function(feats[family][(s["pooling"], layer)])
                    curve.append(
                        {"n_train": int(n), "draw": draw, "split": split, **score(family, sc, y)}
                    )
    summary = {}
    for r in curve:
        summary.setdefault(f"{r['name']}|{r['split']}|{r['n_train']}", []).append(r["accuracy"])
    return {
        "chance": 0.5,
        "prompt_format": "plain text (Qwen2.5-0.5B is a base model)",
        "sizes": {
            "development": len(dev_idx),
            "in_distribution_test": len(id_idx),
            "held_out": len(held),
        },  # fmt: skip
        "order": "every probe's settings chosen and fitted before the held-out activations "
        "were read",
        "sae_features_active_on_development": int(len(keep)),
        "chosen_settings": chosen,
        "cv_tables": tables,
        "rows": rows,
        "learning_curve": curve,
        "learning_curve_mean_accuracy": {k: float(np.mean(v)) for k, v in summary.items()},
    }


def domain_task(tok, model, sae, layer, device, args) -> dict:
    """Step 10's question on Qwen2.5-0.5B: which domain is this one token from? Lab 03's text,
    step 10's windows and split; the raw residual stream against the SAE's features."""
    corpus = ex.lab03("corpus")
    docs = {d: corpus.load_documents(d) for d in corpus.DOMAINS}
    seps = {d: corpus.separator(d) for d in corpus.DOMAINS}
    n_win = TOK_TRAIN + TOK_DEV + TOK_TEST

    def encode(text: str) -> list[int]:
        return tok.encode(text, add_special_tokens=False)

    built = corpus.build(docs, seps, encode, WINDOW, n_win + SKIP)
    windows = np.stack([built[d][SKIP:] for d in corpus.DOMAINS])  # (domains, windows, length)
    n_dom = len(corpus.DOMAINS)
    flat = windows.reshape(-1, WINDOW)
    acts = residuals(model, flat.tolist(), [layer], batch_size=8)
    # Position 0 of each window is left out, as in training (its norm is far larger).
    raw = torch.cat([a[0, 1:] for a in acts]).to(torch.float16)
    with torch.no_grad():
        feats = torch.cat(
            [sae.encode(raw[i : i + 8192].to(device).float()).half().cpu()
             for i in range(0, len(raw), 8192)]
        )  # fmt: skip
    per = WINDOW - 1
    label = np.repeat(np.arange(n_dom), n_win * per)
    window_of = np.tile(np.repeat(np.arange(n_win), per), n_dom)
    split = {
        "train": np.flatnonzero(window_of < TOK_TRAIN),
        "dev": np.flatnonzero((window_of >= TOK_TRAIN) & (window_of < TOK_TRAIN + TOK_DEV)),
        "test": np.flatnonzero(window_of >= TOK_TRAIN + TOK_DEV),
    }
    y = {s: label[i] for s, i in split.items()}

    def result(name, pred, extra=None):
        correct = int((pred == y["test"]).sum())
        amb = float((pred[ambiguous] == y["test"][ambiguous]).mean()) if ambiguous.any() else None
        return {
            "name": name,
            "accuracy": correct / len(y["test"]),
            "wilson_95": wilson(correct, len(y["test"])),
            "accuracy_on_ambiguous_tokens": amb,
            **(extra or {}),
        }

    # Baselines on the same tokens (position 0 of each window dropped).
    train_w = windows[:, :TOK_TRAIN].reshape(-1, WINDOW)
    test_w = windows[:, TOK_TRAIN + TOK_DEV :].reshape(-1, WINDOW)
    train_lab = np.repeat(np.arange(n_dom), TOK_TRAIN)
    drop0 = np.tile(np.arange(WINDOW) > 0, len(test_w))
    uni = ex.NgramBaseline(1, n_dom).fit(train_w, train_lab)
    bi = ex.NgramBaseline(2, n_dom).fit(train_w, train_lab)
    ambiguous = ex.token_domain_share(uni, test_w)[drop0] < 0.5
    rows = [
        result("token id", uni.predict(test_w)[drop0]),
        result("token and the one before", bi.predict(test_w)[drop0]),
    ]

    def fit_and_score(name, X, extra=None):
        best, table = linear.choose_C(
            X[split["train"]], y["train"], X[split["dev"]], y["dev"], args.Cs, device
        )
        dev_acc = max(r["dev_accuracy"] for r in table)
        pred = best.predict(X[split["test"]])
        return result(name, pred, {"C": best.C, "dev_table": table, "dev_accuracy": dev_acc,
                                   "n_features": int(X.shape[1]), **(extra or {})})  # fmt: skip

    t = time.perf_counter()
    rows.append(fit_and_score("raw residual stream", raw))
    rows.append(fit_and_score("all SAE features", feats))
    f_stat = linear.f_statistic(feats[split["train"]], y["train"], device)
    top = [
        fit_and_score("SAE top-k", feats[:, f_stat.topk(k).indices], {"k": k})
        for k in args.ks
        if k <= feats.shape[1]
    ]
    best_top = max(top, key=lambda r: (r["dev_accuracy"], -r["k"]))
    rows.append(best_top)
    probe_seconds = time.perf_counter() - t
    print(f"\n{'token probe':<26} {'test accuracy':>14} {'on ambiguous tokens':>20}")
    for r in rows:
        name = r["name"] + (f" (k={r['k']})" if "k" in r else "")
        amb = r["accuracy_on_ambiguous_tokens"]
        print(f"{name:<26} {r['accuracy']:>14.1%} {'' if amb is None else f'{amb:.1%}':>20}")
    return {
        "chance": 1 / n_dom,
        "text": "lab 03 step 3's corpus, step 10's windows and split",
        "domains": list(corpus.DOMAINS),
        "window": WINDOW,
        "split_by_window": {"train": TOK_TRAIN, "dev": TOK_DEV, "test": TOK_TEST},
        "test_tokens": int(len(y["test"])),
        "ambiguous_test_tokens": int(ambiguous.sum()),
        "rows": rows,
        "top_k_by_dev": [{k: r[k] for k in ("k", "C", "dev_accuracy", "accuracy")} for r in top],
        "probe_seconds": probe_seconds,
    }


def figure(injection, domain, sizes, path):
    import matplotlib.pyplot as plt

    plot.use_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    rows = injection["rows"]
    names = [r["name"] for r in rows["in_distribution"]]
    x = np.arange(len(names))
    for k, split in enumerate(rows):
        axes[0].bar(x + 0.4 * k - 0.2, [r["accuracy"] for r in rows[split]], width=0.38,
                    color=plot.COLORS[k], label=split.replace("_", " "))  # fmt: skip
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=8)
    axes[0].set_ylim(0, 1.05)
    axes[0].axhline(0.5, color=plot.AXIS, linewidth=1)
    axes[0].set_ylabel("accuracy")
    axes[0].set_title("Injection task, all 192 development prompts")
    axes[0].legend(fontsize=8)
    curve = injection["learning_curve_mean_accuracy"]
    for k, family in enumerate(["raw", "sae", "sae_top_k"]):
        for split, style in [("in_distribution", "-"), ("held_out_style", "--")]:
            pts = [(n, curve.get(f"{family}|{split}|{n}")) for n in sizes]
            pts = [(n, v) for n, v in pts if v is not None]
            if pts:
                axes[1].plot(*zip(*pts, strict=True), style, marker="o", color=plot.COLORS[k],
                             label=f"{family}, {split.replace('_', ' ')}")  # fmt: skip
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("development prompts used for training")
    axes[1].set_ylabel("mean test accuracy")
    axes[1].set_title("Injection task, learning curve")
    axes[1].legend(fontsize=7)
    drows = domain["rows"]
    short = {
        "token id": "token id",
        "token and the one before": "token and\nthe one before",
        "raw residual stream": "raw residual\nstream",
        "all SAE features": "all SAE\nfeatures",
        "SAE top-k": "SAE top-k",
    }
    labels = [short[r["name"]] + (f"\n(k={r['k']})" if "k" in r else "") for r in drows]
    x = np.arange(len(drows))
    axes[2].bar(x - 0.2, [r["accuracy"] for r in drows], width=0.38, color=plot.COLORS[0],
                label="all test tokens")  # fmt: skip
    axes[2].bar(x + 0.2, [r["accuracy_on_ambiguous_tokens"] or 0 for r in drows], width=0.38,
                color=plot.COLORS[1], label="ambiguous tokens")  # fmt: skip
    axes[2].axhline(domain["chance"], color=plot.AXIS, linewidth=1)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=7)
    axes[2].set_ylim(0, 1.05)
    axes[2].set_ylabel("test accuracy (one token)")
    axes[2].set_title("Domain of one token (chance 25%)")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


if __name__ == "__main__":
    raise SystemExit(main())
