# Same as solution/step3.py: nothing to write in this file.
"""Step 3: which experts OLMoE uses for code, English, German and math, layer by layer,
and two claims about what experts specialise in.

Run with ./run.sh step3 on a Mac with Apple silicon, after step 2 has converted the
model. Writes step3_specialization.json, step3_usage.png, step3_claims.png and
step3_domain_experts.png. --add-domain NAME=FOLDER adds the .txt and .md files of a
folder as one more domain (your own documents, as the brief asks).

1. Text: 64 windows of 512 tokens from each domain (corpus.py), 32,768 tokens each:
   equal counts, so no domain outweighs another.
2. Routing: the 8 experts of each of the 16 layers for every token (routing.py).
3. Usage: each domain's share of tokens per expert and layer, drawn as heatmaps.

Claim 1, "experts track operations rather than domains". A domain can't be measured
apart from its tokens, so the test asks whether a token routes the same way wherever
it appears (analysis.same_token_test): the same token in two domains is compared with
two samples of that token in one domain (the most alike two samples get) and with two
different tokens in one domain. The token is the closest measurable thing to "what the
model is doing" at that position; it is a proxy, not a definition of an operation. The
same claim fails where an expert takes most of its tokens from one domain, so the step
also counts experts that get more than half their tokens from a single domain, against
a quarter for an expert indifferent to domain.

Claim 2, "deep layers route alike across unrelated inputs": per layer, how alike the
domains' expert usage is (the mean overlap over pairs of domains), against how alike two
halves of the same domain are.

Check: every domain has exactly the same number of tokens. The verdicts are not checks;
the step prints the numbers for them.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np

from flab import plot, results_dir, write_result

from . import analysis, corpus, routing
from .step2 import WINDOWS_PER_DOMAIN as STEP2_WINDOWS

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"
WINDOW = 64 if SMALL else 512
WINDOWS_PER_DOMAIN = 4 if SMALL else 64
BATCH = 8
SAME_TOKEN_N = 3 if SMALL else 40  # occurrences on each side of a same-token comparison
DOMAIN_EXPERT = 0.5  # an expert taking more than this share of its tokens from one domain
# Experts used less than this fraction of the balanced share, averaged over domains, are
# left out of the domain-expert counts: a handful of tokens says little about a domain.
MIN_USAGE = 0.25


def usage_figure(by_domain: dict[str, np.ndarray], top_k: int, path) -> None:
    """One heatmap per domain: layer by expert, share of tokens relative to balanced."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    plot.use_style()
    names = list(by_domain)
    n_experts = next(iter(by_domain.values())).shape[1]
    balanced = top_k / n_experts
    # A share can be at most 1, which is 8 = 2**3 times balanced for 8 of 64, so the
    # scale runs from 8 times less than balanced to 8 times more; rarer is clipped.
    lim = np.log2(1 / balanced)
    ratios = {d: np.log2(np.maximum(u, 1e-9) / balanced) for d, u in by_domain.items()}
    fig, axes = plt.subplots(len(names), 1, figsize=(12, 2.6 * len(names)), sharex=True)
    for ax, d in zip(axes, names, strict=True):
        im = ax.imshow(
            np.clip(ratios[d], -lim, lim),
            aspect="auto",
            cmap="RdBu_r",
            norm=TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim),
        )
        ax.set_title(d)
        ax.set_ylabel("layer")
        ax.grid(False)
    axes[-1].set_xlabel("expert")
    fig.colorbar(im, ax=axes, label="log2(share / balanced): red busier, blue idler")
    for ax in axes:
        ax.set_yticks(range(next(iter(by_domain.values())).shape[0]))
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle(f"Expert usage by domain and layer (balanced share {balanced:.3f})")
    print(f"Wrote {plot.save(fig, path)}")


def claims_figure(sim, halves, test, path) -> None:
    import matplotlib.pyplot as plt

    plot.use_style()
    layers = np.arange(len(sim))
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
    left.plot(layers, halves, marker="o", color=plot.COLORS[0], label="two halves of one domain")
    left.plot(layers, sim, marker="o", color=plot.COLORS[1], label="two different domains")
    left.set_title("Claim 2: do layers route domains alike?")
    left.set_xlabel("layer")
    left.set_ylabel("overlap of expert usage (1 = identical)")
    left.set_ylim(0, 1)
    left.set_xticks(layers)
    left.legend(loc="lower right")
    for i, (key, label) in enumerate(
        [
            ("same_token_same_domain", "same token, same domain"),
            ("same_token_other_domain", "same token, other domain"),
            ("other_token_same_domain", "other token, same domain"),
        ]
    ):
        right.plot(layers, test[key], marker="o", color=plot.COLORS[i], label=label)
    right.set_title(f"Claim 1: does a token route alike everywhere? ({test['n']} each side)")
    right.set_xlabel("layer")
    right.set_ylabel("overlap of the token's experts")
    right.set_ylim(0, 1)
    right.set_xticks(layers)
    right.legend(loc="lower right")
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


def domain_experts_figure(shares: np.ndarray, names: list[str], path) -> None:
    """Per layer, how many experts take more than half their tokens from one domain."""
    import matplotlib.pyplot as plt

    plot.use_style()
    counts = (shares > DOMAIN_EXPERT).sum(axis=2)  # (domains, layers)
    layers = np.arange(counts.shape[1])
    fig, ax = plt.subplots(figsize=(9, 3.8))
    bottom = np.zeros(len(layers))
    for i, d in enumerate(names):
        ax.bar(layers, counts[i], bottom=bottom, color=plot.COLORS[i], label=d)
        bottom += counts[i]
    ax.set_xlabel("layer")
    ax.set_ylabel("experts")
    ax.set_xticks(layers)
    ax.set_title(f"Experts that get more than {DOMAIN_EXPERT:.0%} of their tokens from one domain")
    ax.legend(title="domain")
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--add-domain",
        action="append",
        default=[],
        metavar="NAME=FOLDER",
        help="add the .txt and .md files of FOLDER as a domain called NAME",
    )
    args = parser.parse_args()
    extra = dict(item.split("=", 1) for item in args.add_domain)

    started = time.perf_counter()
    if not SMALL and not (routing.MLX_MODEL / "config.json").exists():
        raise SystemExit(f"{routing.MLX_MODEL} doesn't exist. Run step 2 first.")
    model, tokenizer = routing.load_model(SMALL)
    logs = routing.install_recorders(model)
    k, n_experts = model.args.num_experts_per_tok, model.args.num_experts

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    docs = {d: corpus.load_documents(d) for d in corpus.DOMAINS}
    seps = {d: corpus.separator(d) for d in corpus.DOMAINS}
    for name, folder in extra.items():
        docs[name], seps[name] = corpus.folder_documents(Path(folder)), "\n\n"
    # Skip the windows step 2 used, so the two steps see different text.
    skip = 0 if SMALL else STEP2_WINDOWS
    windows = {
        d: w[skip:]
        for d, w in corpus.build(docs, seps, encode, WINDOW, WINDOWS_PER_DOMAIN + skip).items()
    }
    names = list(windows)
    sizes = {d: int(w.size) for d, w in windows.items()}
    equal = len(set(sizes.values())) == 1

    experts, ids, speed = {}, {}, []
    for d in names:
        run = routing.record(model, logs, windows[d], BATCH)
        experts[d], ids[d] = run["experts"], windows[d].reshape(-1)
        speed.append(run["tokens_per_second"])
        print(f"Routed {sizes[d]:,} {d} tokens ({run['tokens_per_second']:,.0f} per second).")

    by_domain = {d: analysis.usage(experts[d], n_experts) for d in names}
    sim = analysis.domain_similarity(by_domain)
    halves = np.mean(
        [analysis.split_half_similarity(experts[d], n_experts, WINDOW) for d in names], axis=0
    )
    shares = analysis.expert_domain_shares(by_domain)
    balanced = k / n_experts
    rare = np.mean(list(by_domain.values()), axis=0) < MIN_USAGE * balanced  # (layers, experts)
    shares = np.where(rare[None], 0.0, shares)
    test = analysis.same_token_test(ids, experts, n_experts, n=SAME_TOKEN_N)

    # Tokens whose routing changes most between two domains, at the last layer, as
    # counterexamples to "a token routes the same way everywhere".
    last = len(sim) - 1

    def gap(pair: dict) -> float:
        """The cross-domain overlap minus the lower of the two same-domain ones: most
        negative for the tokens whose routing changes most between the two domains."""
        within = min(pair["same_domain_overlap"][0][last], pair["same_domain_overlap"][1][last])
        return pair["overlap"][last] - within

    pairs = sorted(test["pairs"], key=gap)
    movers = [
        {
            "token": tokenizer.decode([p["token"]]),
            "domains": p["domains"],
            "overlap_last_layer": p["overlap"][last],
            "same_domain_overlap_last_layer": [s[last] for s in p["same_domain_overlap"]],
            "overlap_first_layer": p["overlap"][0],
        }
        for p in pairs[:8]
    ]
    domain_experts = {
        d: (shares[i] > DOMAIN_EXPERT).sum(axis=1).tolist() for i, d in enumerate(names)
    }
    strongest = np.unravel_index(np.argmax(shares), shares.shape)
    # How concentrated each domain's routing is: experts it hardly uses (under an eighth
    # of the balanced share, the darkest blue in the heatmaps) and its MaxVio, per layer.
    # A domain that avoids many experts leaves them to the others, so an expert can count
    # as another domain's expert only because this one avoids it.
    hardly_used = {d: (u < balanced / 8).sum(axis=1).tolist() for d, u in by_domain.items()}
    domain_maxvio = {
        d: ((u.max(axis=1) - balanced) / balanced).tolist() for d, u in by_domain.items()
    }

    print(f"\nCheck {'passed' if equal else 'FAILED'}: tokens per domain {sizes}.")
    print(
        f"\n{'layer':>5} {'domains alike':>14} {'halves alike':>13} "
        f"{'token/same':>11} {'token/other':>12} {'other token':>12} {'domain experts':>15}"
    )
    for layer in range(len(sim)):
        n_dom = sum(domain_experts[d][layer] for d in names)
        print(
            f"{layer:>5} {sim[layer]:>14.3f} {halves[layer]:>13.3f} "
            f"{test['same_token_same_domain'][layer]:>11.3f} "
            f"{test['same_token_other_domain'][layer]:>12.3f} "
            f"{test['other_token_same_domain'][layer]:>12.3f} {n_dom:>15}"
        )
    print(
        f"\nStrongest domain expert: layer {strongest[1]}, expert {strongest[2]}, "
        f"{shares[strongest]:.0%} of its tokens from {names[strongest[0]]}."
    )
    print(
        "Experts each domain hardly uses (under 1/8 of the balanced share), mean over layers: "
        + ", ".join(f"{d} {np.mean(hardly_used[d]):.1f}" for d in names)
        + f" of {n_experts}."
    )
    print("Tokens that route least alike across domains (last layer):")
    for m in movers:
        print(
            f"  {m['token']!r:>12} {m['domains'][0]:>8} vs {m['domains'][1]:<8} "
            f"overlap {m['overlap_last_layer']:.2f}, within each "
            f"{m['same_domain_overlap_last_layer'][0]:.2f} and "
            f"{m['same_domain_overlap_last_layer'][1]:.2f}"
        )

    usage_figure(by_domain, k, OUT / "step3_usage.png")
    claims_figure(sim, halves, test, OUT / "step3_claims.png")
    domain_experts_figure(shares, names, OUT / "step3_domain_experts.png")
    path = write_result(
        OUT / "step3_specialization.json",
        {
            "step": "03-moe step3",
            "model": routing.MODEL,
            "revision": routing.REVISION,
            "checks": {"equal_tokens_per_domain": equal},
            "tokens_per_domain": sizes,
            "extra_domains": list(extra),
            "usage": {d: u.tolist() for d, u in by_domain.items()},
            "domain_similarity_per_layer": sim.tolist(),
            "split_half_similarity_per_layer": halves.tolist(),
            "domain_experts_per_layer": domain_experts,
            "rarely_used_experts_per_layer": rare.sum(axis=1).tolist(),
            "hardly_used_experts_per_layer": hardly_used,
            "max_violation_per_layer": domain_maxvio,
            "strongest_domain_expert": {
                "layer": int(strongest[1]),
                "expert": int(strongest[2]),
                "domain": names[strongest[0]],
                "share": float(shares[strongest]),
            },
            "same_token_test": {
                "n": test["n"],
                "tokens": [tokenizer.decode([t]) for t in test["tokens"]],
                "comparisons": test["comparisons"],
                "same_token_same_domain": test["same_token_same_domain"].tolist(),
                "same_token_other_domain": test["same_token_other_domain"].tolist(),
                "other_token_same_domain": test["other_token_same_domain"].tolist(),
            },
            "tokens_routing_least_alike": movers,
            "tokens_per_second": float(np.mean(speed)),
            "peak_memory_gb": routing.peak_memory_gb(),
            "seconds": time.perf_counter() - started,
            "settings": {
                "window": WINDOW,
                "windows_per_domain": WINDOWS_PER_DOMAIN,
                "skipped_windows": skip,
                "same_token_n": SAME_TOKEN_N,
                "domain_expert_threshold": DOMAIN_EXPERT,
                "min_usage": MIN_USAGE,
            },
        },
    )
    print(f"Wrote {path}")
    return 0 if equal else 1


if __name__ == "__main__":
    raise SystemExit(main())
