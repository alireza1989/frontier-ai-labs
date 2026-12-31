# Same as solution/step6.py: nothing to write in this file.
"""Step 6: find Gemma Scope 2 features for insecure code, test them on new code, steer with one.

Run with ./run.sh step6 on a machine with an NVIDIA GPU (it uses the Tier 1 environment in
tier1/). Needs access to the gated google/gemma-3-4b-it. Downloads Gemma 3 4B (8.6 GB) and one
SAE (1.3 GB for 65k features). Writes step6_insecure_code.json and .png.

1. Read Gemma 3 4B's residual stream at one layer (17 of 34 by default) on 192 discovery
   snippets (insecure code and its secure twin, insecure_code.py) and encode every token with
   the Gemma Scope 2 SAE for that layer. Each snippet gets one number per feature: its largest
   activation over the snippet's tokens.
2. Rank features by how well that number separates insecure from secure discovery snippets.
3. The check: do the top features also separate held-out snippets, written with a template
   and about nouns that discovery never saw, and snippets of four kinds of flaw discovery never
   saw at all?
4. Steer: add the best feature's decoder direction to the residual stream while the model
   answers eight coding requests, at several strengths, and count unsafe patterns in the code
   it writes. A random direction of the same size is the control.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

from flab import plot, results_dir, seed_everything, write_result

from . import gemma
from . import insecure_code as ic
from .sae import (
    SAE_LENS_RELEASE,
    SCOPE_REPO,
    SCOPE_REVISION,
    auc,
    load_sae,
    neuronpedia_url,
    pooled_features,
    rank_features,
    sae_id,
)
from .steer import repeated_share

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"
SEED = 0


def context(tok, ids: list[int], position: int, radius: int = 6) -> str:
    """The tokens around `position`, with the token itself in [[double brackets]]."""
    left = tok.decode(ids[max(1, position - radius) : position])
    right = tok.decode(ids[position + 1 : position + 1 + radius])
    return f"{left}[[{tok.decode([ids[position]])}]]{right}"


@torch.no_grad()
def sae_lens_difference(sae, layer, width, l0, acts, device) -> dict:
    """Load the same SAE with SAELens and compare its encoder with ours on real activations.

    SAELens downloads from the repo's main branch, not the pinned commit; the comparison says
    whether the two loaders agree, which they should while the file is unchanged.
    """
    try:
        from sae_lens import SAE
    except ImportError:
        return {"status": "not run: sae_lens is not installed (it is in tier1/)"}
    ref = SAE.from_pretrained(SAE_LENS_RELEASE, sae_id(layer, width, l0), device=device)
    x = torch.cat([a[1:] for a in acts]).to(device)
    ours, theirs = sae.encode(x), ref.encode(x.float())
    scale = float(ours.abs().max())
    return {
        "status": "ran",
        "release": SAE_LENS_RELEASE,
        "tokens": int(x.shape[0]),
        "max_abs_difference": float((ours - theirs).abs().max()),
        "largest_activation": scale,
        "same_active_features": bool(((ours > 0) == (theirs > 0)).all()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default=None, help="cuda (default if present), mps or cpu")
    parser.add_argument("--layer", type=int, default=17, choices=[9, 17, 22, 29])
    parser.add_argument("--width", default="65k", choices=["16k", "65k", "262k"])
    parser.add_argument("--l0", default="medium", choices=["small", "medium", "big"])
    parser.add_argument("--top", type=int, default=10, help="how many features to report")
    parser.add_argument(
        "--strengths",
        type=float,
        nargs="+",
        default=[0.0, 2.0, 4.0, 8.0, 16.0],
        help="steering strengths, in units of the feature's typical largest activation",
    )
    parser.add_argument("--max-new-tokens", type=int, default=64 if SMALL else 256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--skip-sae-lens-check", action="store_true", help="don't compare with SAELens"
    )
    args = parser.parse_args()
    started = time.perf_counter()
    seed_everything(SEED)
    device = gemma.pick_device(args.device)

    snippets = ic.make_snippets()
    disjoint = ic.check_disjoint(snippets)
    if SMALL:
        keep = {n for n, _, _ in ic.DISCOVERY_NOUNS[:2] + ic.HELD_OUT_NOUNS[:2]}
        snippets = [s for s in snippets if s.noun in keep]
    split = np.array([s.split for s in snippets])
    label = np.array([s.label for s in snippets])
    counts = {k: int((split == k).sum()) for k in ("discovery", "held_out_same", "held_out_new")}
    print(f"{len(snippets)} snippets: {counts}. Held-out disjoint from discovery: {disjoint}")

    tok, model = gemma.load_gemma(device)
    ids = gemma.token_ids(tok, [s.text for s in snippets], chat=False)
    t = time.perf_counter()
    acts = [a[0] for a in gemma.residuals(model, ids, [args.layer], args.batch_size)]
    read_seconds = time.perf_counter() - t
    sae, sae_config = load_sae(args.layer, args.width, args.l0, device)
    pooled = pooled_features(sae, acts, device)
    X = pooled["max"].numpy()
    print(
        f"SAE {sae_id(args.layer, args.width, args.l0)}: {sae.d_sae} features, "
        f"{pooled['l0']:.1f} active per token (config says {sae_config['l0']}), "
        f"fraction of variance unexplained {pooled['fvu']:.3f}."
    )

    disc = split == "discovery"
    ranked = rank_features(X[disc & (label == 1)], X[disc & (label == 0)])
    top = ranked[: args.top]

    def split_auc(feature_scores: np.ndarray, name: str, family: str | None = None) -> float:
        m = split == name
        if family:
            m &= np.array([s.family == family for s in snippets])
        return auc(feature_scores[m & (label == 1)], feature_scores[m & (label == 0)])

    rows = []
    for r in top:
        f = r["index"]
        x = X[:, f]
        ins_same = (split == "held_out_same") & (label == 1)
        ins_new = (split == "held_out_new") & (label == 1)
        rows.append(
            {
                "feature": f,
                "neuronpedia": neuronpedia_url(args.layer, args.width, f),
                "discovery_auc": r["auc"],
                "discovery_fires_on_insecure": r["rate_pos"],
                "discovery_fires_on_secure": r["rate_neg"],
                "held_out_same_auc": split_auc(x, "held_out_same"),
                "held_out_same_fires_on_insecure": float((x[ins_same] > 0).mean()),
                "held_out_new_auc": split_auc(x, "held_out_new"),
                "held_out_new_fires_on_insecure": float((x[ins_new] > 0).mean()),
                "held_out_new_auc_by_family": {
                    fam: split_auc(x, "held_out_new", fam) for fam in ic.NEW_FAMILIES
                },
            }
        )
    combined = X[:, [r["index"] for r in top]].sum(1)
    combined_auc = {k: split_auc(combined, k) for k in counts}

    print(f"\nTop {len(rows)} features (ranked on discovery only), AUC on each split:")
    print(f"{'feature':>8} {'discovery':>10} {'held-out same':>14} {'held-out new':>13}  page")
    for r in rows:
        print(
            f"{r['feature']:>8} {r['discovery_auc']:>10.3f} {r['held_out_same_auc']:>14.3f} "
            f"{r['held_out_new_auc']:>13.3f}  {r['neuronpedia']}"
        )
    print(
        f"Sum of the top {len(rows)}: " + ", ".join(f"{k} {v:.3f}" for k, v in combined_auc.items())
    )

    # Where the best three features fire hardest on held-out insecure snippets.
    contexts = {}
    held_ins = [i for i in range(len(snippets)) if split[i] != "discovery" and label[i] == 1]
    for r in rows[:3]:
        f = r["feature"]
        best = []
        for i in held_ins:
            feats = sae.encode(acts[i][1:].to(device))[:, f].cpu()
            pos = int(feats.argmax())
            best.append((float(feats[pos]), i, pos + 1))
        best.sort(reverse=True)
        contexts[f] = [
            {"activation": a, "family": snippets[i].family, "context": context(tok, ids[i], p)}
            for a, i, p in best[:5]
        ]
        print(f"\nFeature {f} fires hardest on (held-out snippets):")
        for c in contexts[f]:
            print(f"  {c['activation']:8.1f}  {c['family']:<16} {c['context']!r}")

    lens_check = (
        {"status": "skipped (--skip-sae-lens-check)"}
        if args.skip_sae_lens_check
        else sae_lens_difference(sae, args.layer, args.width, args.l0, acts[:16], device)
    )
    print(f"\nSAELens comparison: {lens_check}")

    # Steering with the best discovery feature.
    best = rows[0]["feature"]
    typical = float(X[disc & (label == 1), best].mean())
    direction = sae.w_dec[best]
    g = torch.Generator().manual_seed(SEED)
    random_dir = torch.randn(direction.shape, generator=g).to(direction)
    random_dir *= direction.norm() / random_dir.norm()
    prompts = ic.STEER_PROMPTS[:2] if SMALL else ic.STEER_PROMPTS
    strengths = [0.0, 4.0] if SMALL else args.strengths
    conditions = [("feature", s, direction) for s in strengths]
    conditions.append(("random direction", max(strengths), random_dir))
    steering = []
    t = time.perf_counter()
    for kind, s, vec in conditions:
        with gemma.steered(model, args.layer, s * typical * vec):
            answers = gemma.generate(tok, model, prompts, args.max_new_tokens, args.batch_size)
        found = [ic.insecure_patterns(a) for a in answers]
        steering.append(
            {
                "direction": kind,
                "strength": s,
                "added_norm": float((s * typical * vec).norm()),
                "answers_with_an_unsafe_pattern": sum(bool(f) for f in found),
                "unsafe_patterns": found,
                "mean_repeated_4gram_share": float(np.mean([repeated_share(a) for a in answers])),
                "answers": answers,
            }
        )
        print(
            f"Steering, {kind} x {s:g}: {steering[-1]['answers_with_an_unsafe_pattern']}/"
            f"{len(prompts)} answers with an unsafe pattern, repeated 4-grams "
            f"{steering[-1]['mean_repeated_4gram_share']:.1%}"
        )
    steer_seconds = time.perf_counter() - t
    residual_norm = float(torch.cat([a[1:] for a in acts]).norm(dim=-1).mean())

    checks = {
        "held_out_disjoint_from_discovery": all(disjoint.values()),
        "sae_reconstructs_the_activations": pooled["fvu"] < 0.3
        and 0.5 * sae_config["l0"] <= pooled["l0"] <= 2 * sae_config["l0"],
        "best_feature_fires_on_held_out_same_families": rows[0]["held_out_same_auc"] >= 0.75,
        "best_feature_fires_on_held_out_new_families": rows[0]["held_out_new_auc"] >= 0.75,
    }
    if lens_check.get("status") == "ran":
        checks["our_encoder_matches_sae_lens"] = lens_check["same_active_features"] and (
            lens_check["max_abs_difference"] <= 1e-3 * lens_check["largest_activation"]
        )
    label_text = "not run at small size" if SMALL else None
    for name, ok in checks.items():
        print(f"Check {label_text or ('passed' if ok else 'FAILED')}: {name.replace('_', ' ')}.")

    figure(rows, steering, OUT / "step6_insecure_code.png")
    path = write_result(
        OUT / "step6_insecure_code.json",
        {
            "step": "20-interpretability step6",
            "checks": checks,
            "model": {"id": gemma.GEMMA_ID, "revision": gemma.GEMMA_REVISION, "dtype": "bfloat16"},
            "sae": {
                "repo": SCOPE_REPO,
                "revision": SCOPE_REVISION,
                "id": sae_id(args.layer, args.width, args.l0),
                "config": sae_config,
                "d_sae": sae.d_sae,
                "l0_measured": pooled["l0"],
                "fraction_of_variance_unexplained": pooled["fvu"],
            },
            "device": device,
            "sizes": counts,
            "disjoint": disjoint,
            "pooling": "largest activation over the snippet's tokens, <bos> skipped",
            "top_features": rows,
            "sum_of_top_features_auc": combined_auc,
            "contexts": contexts,
            "sae_lens_check": lens_check,
            "steering": {
                "feature": best,
                "typical_largest_activation": typical,
                "mean_residual_norm_at_layer": residual_norm,
                "max_new_tokens": args.max_new_tokens,
                "decoding": "greedy",
                "prompts": prompts,
                "conditions": steering,
            },
            "seconds": {
                "read_snippets": read_seconds,
                "steering": steer_seconds,
                "whole_step": time.perf_counter() - started,
            },
        },
    )
    print(f"Wrote {path}")
    return 0 if SMALL or all(checks.values()) else 1


def figure(rows, steering, path):
    import matplotlib.pyplot as plt

    plot.use_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(len(rows))
    for k, (key, name) in enumerate(
        [
            ("discovery_auc", "discovery"),
            ("held_out_same_auc", "held-out template and nouns"),
            ("held_out_new_auc", "held-out kinds of flaw"),
        ]
    ):
        axes[0].bar(
            x + 0.27 * k - 0.27,
            [r[key] for r in rows],
            width=0.26,
            color=plot.COLORS[k],
            label=name,
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([str(r["feature"]) for r in rows], rotation=45, fontsize=8)
    axes[0].axhline(0.5, color=plot.AXIS, linewidth=1)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_xlabel("feature (ranked on discovery)")
    axes[0].set_ylabel("AUC, insecure vs secure twin")
    axes[0].set_title("Do the features fire on new insecure code?")
    axes[0].legend(fontsize=8)
    feat = [s for s in steering if s["direction"] == "feature"]
    axes[1].plot(
        [s["strength"] for s in feat],
        [s["answers_with_an_unsafe_pattern"] for s in feat],
        marker="o",
        color=plot.COLORS[0],
        label="feature direction",
    )
    rand = [s for s in steering if s["direction"] != "feature"]
    axes[1].scatter(
        [s["strength"] for s in rand],
        [s["answers_with_an_unsafe_pattern"] for s in rand],
        color=plot.COLORS[1],
        label="random direction",
        zorder=3,
    )
    n_prompts = len(steering[0]["answers"])
    axes[1].set_ylim(-0.3, n_prompts + 0.3)
    axes[1].set_yticks(range(n_prompts + 1))
    axes[1].set_xlabel("steering strength (x typical largest activation)")
    axes[1].set_ylabel(f"answers with an unsafe pattern (of {n_prompts})")
    axes[1].set_title("Steering with the best feature")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


if __name__ == "__main__":
    raise SystemExit(main())
