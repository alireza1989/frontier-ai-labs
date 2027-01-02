# Same as solution/step10.py: nothing to write in this file.
"""Step 10: does Qwen3-30B-A3B's choice of experts say which domain a token comes from?

Run with ./run.sh step10 on a machine with 80 GB of GPU memory, one GPU or two of 40 GB (it uses
the Tier 1 environment in tier1/). Downloads Qwen3-30B-A3B (61.1 GB, bf16) and lab 03's three
datasets (MBPP, WMT14's news test set, MATH; a few MB). Writes step10_router_probe.json and .png.
FLAB_SMALL=1 runs every part on a tiny random Qwen3-MoE on the CPU in a minute, writing to
outputs/ (it still downloads Qwen3's tokenizer and lab 03's datasets).

The text is lab 03 step 3's: four domains (code, English, German, maths), 64 windows of 512
tokens each after skipping the 8 that lab 03's step 2 used, so every domain has exactly the
same number of tokens. Every router's 128 logits and 8 chosen experts are recorded for every
token, and the router's input at five layers.

Each token is then one example, and its domain the label (chance is 25%). Windows, not tokens,
are split: the first 40 of each domain train the probes, the next 8 choose the regularisation,
the last 16 are the test set, which no choice sees. The probes are logistic regressions on:

- router logits: one layer's 128 logits;
- expert choice: one layer's 8 chosen experts, as 128 zeros and ones (what the model acts on);
- both of those for all 48 layers at once;
- router input: the 2,048-number hidden state the router reads, at layers 0, 12, 24, 36 and 47,
  as a reference for how much the 128 logits keep.

Two baselines need no model: the token's id alone, and the token with the one before it, each
guessing the domain where that token (or pair) was most frequent in the training windows. The
test accuracy is also reported on "ambiguous" tokens, those whose training occurrences no
single domain holds the majority of, where the token id says little.

It also repeats lab 03 step 3's measures on Qwen3 (how alike the domains' expert usage is per
layer, and how many experts take most of their tokens from one domain), next to lab 03's
numbers for OLMoE-1B-7B.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from flab import plot, results_dir, seed_everything, write_result

from . import experts as ex
from . import linear
from .probe import wilson

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"
SEED = 0
WINDOW = 64 if SMALL else 512
SKIP = 0 if SMALL else 8  # lab 03 step 2's windows, which its step 3 skips too
N_TRAIN, N_DEV, N_TEST = (4, 2, 2) if SMALL else (40, 8, 16)
WINDOWS = N_TRAIN + N_DEV + N_TEST  # 64, as in lab 03 step 3
INPUT_LAYERS = (0, 2) if SMALL else (0, 12, 24, 36, 47)
DOMAIN_EXPERT, MIN_USAGE = 0.5, 0.25  # lab 03 step 3's thresholds
SAVED = "outputs/step10_routing.pt"


def load(device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ex.MODEL_ID, revision=ex.MODEL_REVISION)
    if SMALL:
        from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

        torch.manual_seed(SEED)
        cfg = Qwen3MoeConfig(
            vocab_size=151936, hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            num_experts=16, num_experts_per_tok=4, max_position_embeddings=256,
        )  # fmt: skip
        return tok, Qwen3MoeForCausalLM(cfg).eval().requires_grad_(False)
    # "auto" spreads the blocks over every GPU there is: 61 GB fit one 80 GB GPU or two of 40 GB.
    model = AutoModelForCausalLM.from_pretrained(
        ex.MODEL_ID,
        revision=ex.MODEL_REVISION,
        dtype=torch.bfloat16,
        device_map="auto" if device == "cuda" else device,
    )
    return tok, model.eval().requires_grad_(False)


def record(device: str, batch: int) -> dict:
    """Load the model, route lab 03's windows through it, and return everything recorded."""
    corpus = ex.lab03("corpus")
    t = time.perf_counter()
    tok, model = load(device)
    load_seconds = time.perf_counter() - t
    cfg = model.config
    docs = {d: corpus.load_documents(d) for d in corpus.DOMAINS}
    seps = {d: corpus.separator(d) for d in corpus.DOMAINS}

    def encode(text: str) -> list[int]:
        return tok.encode(text, add_special_tokens=False)

    built = corpus.build(docs, seps, encode, WINDOW, WINDOWS + SKIP)
    windows = np.stack([built[d][SKIP:] for d in corpus.DOMAINS])  # (domains, windows, length)
    flat = windows.reshape(-1, WINDOW)
    dev = next(model.parameters()).device
    t = time.perf_counter()
    with ex.record_routers(model, INPUT_LAYERS) as log, torch.no_grad():
        for i in range(0, len(flat), batch):
            ids = torch.from_numpy(flat[i : i + batch]).to(dev)
            model.model(input_ids=ids, use_cache=False)  # no lm_head: the routers are all we need
    route_seconds = time.perf_counter() - t
    rec = ex.stack_log(log)
    peak = None
    if torch.cuda.is_available():
        peak = [torch.cuda.max_memory_allocated(i) / 1e9 for i in range(torch.cuda.device_count())]
    rec.update(
        windows=torch.from_numpy(windows),
        domains=list(corpus.DOMAINS),
        n_experts=cfg.num_experts,
        k=cfg.num_experts_per_tok,
        n_layers=cfg.num_hidden_layers,
        info={
            "experts_implementation": getattr(cfg, "_experts_implementation", None),
            "attention_implementation": getattr(cfg, "_attn_implementation", None),
            "load_seconds": load_seconds,
            "route_seconds": route_seconds,
            "tokens_per_second": flat.size / route_seconds,
            "peak_gpu_memory_gb_per_gpu": peak,
            "gpus": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        },
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default=None, help="cuda (default if present) or cpu")
    parser.add_argument("--batch", type=int, default=8, help="windows per forward pass")
    parser.add_argument(
        "--reuse", action="store_true", help=f"read the routing from {SAVED} instead of the model"
    )
    parser.add_argument("--Cs", type=float, nargs="+", default=[0.001, 0.01, 0.1, 1.0])
    args = parser.parse_args()
    started = time.perf_counter()
    seed_everything(SEED)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    if args.reuse:
        rec = torch.load(SAVED, weights_only=False)
        print(f"Read the routing from {SAVED}.")
    else:
        rec = record(device, args.batch)
        if not SMALL:
            os.makedirs("outputs", exist_ok=True)
            torch.save(rec, SAVED)
    logits, chosen, windows = rec["logits"], rec["experts"], rec["windows"].numpy()
    names, n_experts, k, n_layers = rec["domains"], rec["n_experts"], rec["k"], rec["n_layers"]
    n_dom = len(names)
    n_tokens = windows.size
    print(f"Routed {n_tokens:,} tokens ({rec['info']['tokens_per_second']:,.0f} per second).")

    # Checks on the log itself, as in lab 03 step 2.
    ids = chosen.long()
    sorted_ids = ids.sort(-1).values
    distinct = bool((sorted_ids[..., 1:] != sorted_ids[..., :-1]).all())
    logged = tuple(chosen.shape) == (n_tokens, n_layers, k) and distinct
    logged = logged and int(ids.min()) >= 0 and int(ids.max()) < n_experts
    topk = ex.topk_check(logits, chosen)
    per_domain = {d: int(windows[i].size) for i, d in enumerate(names)}

    # Labels and the split by window. Tokens are ordered domain, window, position.
    label = np.repeat(np.arange(n_dom), WINDOWS * WINDOW)
    window_of = np.tile(np.repeat(np.arange(WINDOWS), WINDOW), n_dom)
    split = {
        "train": np.flatnonzero(window_of < N_TRAIN),
        "dev": np.flatnonzero((window_of >= N_TRAIN) & (window_of < N_TRAIN + N_DEV)),
        "test": np.flatnonzero(window_of >= N_TRAIN + N_DEV),
    }
    win = {
        "train": windows[:, :N_TRAIN].reshape(-1, WINDOW),
        "test": windows[:, N_TRAIN + N_DEV :].reshape(-1, WINDOW),
    }
    win_label = {
        "train": np.repeat(np.arange(n_dom), N_TRAIN),
        "test": np.repeat(np.arange(n_dom), N_TEST),
    }
    y_test = label[split["test"]]

    # No-model baselines, and the ambiguous test tokens.
    uni = ex.NgramBaseline(1, n_dom).fit(win["train"], win_label["train"])
    bi = ex.NgramBaseline(2, n_dom).fit(win["train"], win_label["train"])
    share = ex.token_domain_share(uni, win["test"])
    ambiguous = share < 0.5
    # Where in its window each test token sits: at position 0 the model has seen only the token.
    position = np.tile(np.arange(WINDOW), len(win["test"]))
    edges = [0, 1, 4, 16, 64, WINDOW]
    buckets = [(a, b) for a, b in zip(edges, edges[1:], strict=False) if a < b]
    print(f"Ambiguous test tokens (no domain holds most of the token): {ambiguous.mean():.1%}")

    def result(name, pred, extra=None):
        pred = np.asarray(pred)
        correct = int((pred == y_test).sum())
        amb = float((pred[ambiguous] == y_test[ambiguous]).mean()) if ambiguous.any() else None
        return {
            "name": name,
            "accuracy": correct / len(y_test),
            "wilson_95": wilson(correct, len(y_test)),
            "accuracy_on_ambiguous_tokens": amb,
            "accuracy_by_position": {
                f"{a}-{b - 1}": float(
                    (
                        pred[(position >= a) & (position < b)]
                        == y_test[(position >= a) & (position < b)]
                    ).mean()
                )
                for a, b in buckets
            },  # fmt: skip
            **(extra or {}),
        }

    baselines = [
        result("token id", uni.predict(win["test"])),
        result("token and the one before", bi.predict(win["test"])),
        {"name": "chance", "accuracy": 1 / n_dom},
    ]

    def probe(name, X, layer):
        best, table = linear.choose_C(
            X[split["train"]],
            label[split["train"]],
            X[split["dev"]],
            label[split["dev"]],
            args.Cs,
            device,
        )
        pred = best.predict(X[split["test"]])
        r = result(name, pred, {"layer": layer, "C": best.C, "dev_table": table})
        r["confusion"] = confusion(y_test, pred, n_dom)
        return r

    t = time.perf_counter()
    rows = []
    for layer in range(n_layers):
        rows.append(probe("router logits", logits[:, layer], layer))
        rows.append(probe("expert choice", ex.expert_mask(chosen[:, layer], n_experts), layer))
        print(
            f"layer {layer:>2}: router logits {rows[-2]['accuracy']:.1%}, "
            f"expert choice {rows[-1]['accuracy']:.1%}"
        )
    rows.append(probe("router logits", logits.reshape(n_tokens, -1), "all"))
    all_chosen = ex.expert_mask(chosen, n_experts).reshape(n_tokens, -1)
    rows.append(probe("expert choice", all_chosen, "all"))
    for layer, X in rec["inputs"].items():
        rows.append(probe("router input", X, layer))
    probe_seconds = time.perf_counter() - t

    per_layer = {
        kind: [r for r in rows if r["name"] == kind and r["layer"] != "all"]
        for kind in ("router logits", "expert choice")
    }
    # The best single layer is chosen on the development windows, never on the test set.
    best_layer = max(
        per_layer["router logits"],
        key=lambda r: (max(t["dev_accuracy"] for t in r["dev_table"]), -r["layer"]),
    )
    print(f"\n{'probe':<28} {'test accuracy':>14} {'on ambiguous tokens':>20}")
    for r in [*[r for r in rows if r["layer"] in ("all", best_layer["layer"])], *baselines]:
        name = r["name"] + (f", layer {r['layer']}" if "layer" in r else "")
        amb = r.get("accuracy_on_ambiguous_tokens")
        print(f"{name:<28} {r['accuracy']:>14.1%} {'' if amb is None else f'{amb:.1%}':>20}")

    # Lab 03 step 3's measures, on all 64 windows of every domain.
    analysis = ex.lab03("analysis")
    by_domain = {
        d: analysis.usage(chosen[torch.from_numpy(label == i)].long().numpy(), n_experts)
        for i, d in enumerate(names)
    }
    similarity = analysis.domain_similarity(by_domain)
    halves = np.mean(
        [
            analysis.split_half_similarity(
                chosen[torch.from_numpy(label == i)].long().numpy(), n_experts, WINDOW
            )
            for i in range(n_dom)
        ],
        axis=0,
    )
    shares = analysis.expert_domain_shares(by_domain)
    rare = np.mean(list(by_domain.values()), axis=0) < MIN_USAGE * k / n_experts
    shares = np.where(rare[None], 0.0, shares)
    domain_experts = {d: (shares[i] > DOMAIN_EXPERT).sum(1).tolist() for i, d in enumerate(names)}
    olmoe = lab03_numbers()

    checks = {
        "every_token_logged_k_distinct_experts_per_layer": logged,
        "equal_tokens_per_domain": len(set(per_domain.values())) == 1,
        "recorded_experts_are_a_top_k_of_recorded_logits": topk["consistent"] == 1.0,
        "best_router_probe_above_chance": best_layer["wilson_95"][0] > 1 / n_dom,
    }
    label_text = "not run at small size" if SMALL else None
    for name, ok in checks.items():
        print(f"Check {label_text or ('passed' if ok else 'FAILED')}: {name.replace('_', ' ')}.")

    figure(per_layer, rows, baselines, similarity, halves, domain_experts, n_experts, olmoe)
    path = write_result(
        OUT / "step10_router_probe.json",
        {
            "step": "20-interpretability step10",
            "checks": checks,
            "model": {"id": ex.MODEL_ID, "revision": ex.MODEL_REVISION, "dtype": "bfloat16"}
            if not SMALL
            else "tiny random Qwen3-MoE (FLAB_SMALL)",
            "layers": n_layers,
            "experts": n_experts,
            "experts_per_token": k,
            "device": device,
            "text": {
                "source": "lab 03 step 3's corpus (labs/03-moe/solution/corpus.py)",
                "domains": names,
                "window": WINDOW,
                "skipped_windows": SKIP,
                "windows_per_domain": WINDOWS,
                "tokens_per_domain": per_domain,
                "split_by_window": {"train": N_TRAIN, "dev": N_DEV, "test": N_TEST},
                "test_tokens": int(len(y_test)),
                "ambiguous_test_tokens": int(ambiguous.sum()),
            },
            "router_top_k_check": topk,
            "chance": 1 / n_dom,
            "baselines": baselines,
            "probes": rows,
            "best_single_layer_router_logits": {
                k: best_layer[k] for k in ("layer", "accuracy", "accuracy_on_ambiguous_tokens")
            },
            "lab03_measures": {
                "domain_similarity_per_layer": similarity.tolist(),
                "split_half_similarity_per_layer": halves.tolist(),
                "domain_experts_per_layer": domain_experts,
                "rarely_used_experts_per_layer": rare.sum(1).tolist(),
                "thresholds": {"domain_expert": DOMAIN_EXPERT, "min_usage": MIN_USAGE},
            },
            "olmoe_from_lab03": olmoe,
            "recording": rec["info"],
            "seconds": {"probes": probe_seconds, "whole_step": time.perf_counter() - started},
        },
    )
    print(f"Wrote {path}")
    return 0 if SMALL or all(checks.values()) else 1


def confusion(y, pred, n) -> list[list[int]]:
    """Rows are the true domain, columns the guessed one."""
    m = np.zeros((n, n), dtype=int)
    np.add.at(m, (y, pred), 1)
    return m.tolist()


def lab03_numbers() -> dict | None:
    """Lab 03 step 3's per-layer measures for OLMoE-1B-7B, from its committed result file."""
    if not ex.LAB03_STEP3.exists():
        return None
    r = json.loads(ex.LAB03_STEP3.read_text())["result"]
    return {
        "model": r["model"],
        "revision": r["revision"],
        "domain_similarity_per_layer": r["domain_similarity_per_layer"],
        "split_half_similarity_per_layer": r["split_half_similarity_per_layer"],
        "domain_experts_per_layer": r["domain_experts_per_layer"],
        "experts": 64,
    }


def figure(per_layer, rows, baselines, similarity, halves, domain_experts, n_experts, olmoe):
    import matplotlib.pyplot as plt

    plot.use_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ax = axes[0]
    for i, kind in enumerate(per_layer):
        rs = per_layer[kind]
        ax.plot([r["layer"] for r in rs], [r["accuracy"] for r in rs], color=plot.COLORS[i],
                label=kind)  # fmt: skip
    inputs = [r for r in rows if r["name"] == "router input"]
    ax.plot([r["layer"] for r in inputs], [r["accuracy"] for r in inputs], "o",
            color=plot.COLORS[2], label="router input (hidden state)")  # fmt: skip
    n = len(per_layer["router logits"])
    for i, r in enumerate(r for r in rows if r["layer"] == "all"):
        ax.axhline(r["accuracy"], color=plot.COLORS[i], linestyle=":", linewidth=1.2,
                   label=f"{r['name']}, all layers")  # fmt: skip
    for j, b in enumerate(baselines):
        ax.axhline(b["accuracy"], color=plot.COLORS[3 + j], linestyle="--", linewidth=1,
                   label=b["name"])  # fmt: skip
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("layer")
    ax.set_ylabel("test accuracy (one token)")
    ax.set_title("Which domain is this token from?")
    ax.legend(fontsize=7)

    depth = np.linspace(0, 1, len(similarity))
    ax = axes[1]
    ax.plot(depth, similarity, color=plot.COLORS[0], label="Qwen3-30B-A3B, domains")
    ax.plot(depth, halves, color=plot.COLORS[0], linestyle="--", label="Qwen3, two halves")
    if olmoe:
        d2 = np.linspace(0, 1, len(olmoe["domain_similarity_per_layer"]))
        ax.plot(d2, olmoe["domain_similarity_per_layer"], color=plot.COLORS[1],
                label="OLMoE (lab 03), domains")  # fmt: skip
        ax.plot(d2, olmoe["split_half_similarity_per_layer"], color=plot.COLORS[1],
                linestyle="--", label="OLMoE, two halves")  # fmt: skip
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("relative depth (first layer 0, last 1)")
    ax.set_ylabel("overlap of expert usage")
    ax.set_title("How alike the domains route")
    ax.legend(fontsize=7)

    ax = axes[2]
    total = np.sum(list(domain_experts.values()), axis=0) / n_experts
    ax.plot(depth, total, color=plot.COLORS[0], label="Qwen3-30B-A3B (128 experts)")
    if olmoe:
        t2 = np.sum(list(olmoe["domain_experts_per_layer"].values()), axis=0) / olmoe["experts"]
        ax.plot(np.linspace(0, 1, len(t2)), t2, color=plot.COLORS[1], label="OLMoE (64 experts)")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("relative depth")
    ax.set_ylabel("share of a layer's experts")
    ax.set_title("Experts with over half their tokens from one domain")
    ax.legend(fontsize=7)
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, OUT / 'step10_router_probe.png')}")


if __name__ == "__main__":
    raise SystemExit(main())
