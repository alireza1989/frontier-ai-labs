# Same as solution/step3.py: nothing to write in this file.
"""Step 3: the TransformerLens hooks on GPT-2 small.

Run with ./run.sh step3 (CPU, a few minutes; downloads GPT-2 small, about 0.5 GB the
first time). Writes step3_hooks.json and step3_hooks.png.

Three experiments, each one a different way of using a model's hook points:

1. Logit lens. On 32 indirect-object prompts ("When John and Mary went to the store,
   John gave a drink to"), decode the residual stream after every layer as if it were
   the last one, and follow the right answer (" Mary") through the layers.
2. Activation patching. Run the same prompts with the second "John" replaced by a third
   name, which removes the clue to who is the indirect object, then put back one clean
   activation at a time: the residual stream at one (layer, position), or one head's
   output at the last position. How much of the clean logit difference comes back?
3. Induction heads. On a start token and then 50 random tokens twice, score each head
   by its attention from a token in the second copy to the token after that token's
   first occurrence.
"""

from __future__ import annotations

import argparse
import os
import time

import torch
from transformer_lens import HookedTransformer

from flab import plot, results_dir, seed_everything, write_result

from .lens import (
    induction_scores,
    ioi_prompts,
    logit_diff,
    logit_lens,
    patch_heads,
    patch_residual,
    repeat_loss,
    restored,
)

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"

N_PROMPTS = 8 if SMALL else 32
SEQ_LEN = 20 if SMALL else 50
INDUCTION_BATCH = 4 if SMALL else 16
SEED = 0
# Thresholds for the checks. They are mine; the course's check is a description.
INDUCTION_SCORE = 0.4  # a head counts as an induction head above this
MIN_INDUCTION_HEADS = 2
IOI_CORRECT = 0.9  # share of prompts where the model puts the right name above the wrong one
TOP = 8


def top_heads(scores: torch.Tensor, k: int) -> list[dict]:
    flat = scores.flatten().topk(k)
    n_heads = scores.shape[1]
    return [
        {"layer": int(i) // n_heads, "head": int(i) % n_heads, "value": float(v)}
        for v, i in zip(flat.values, flat.indices, strict=True)
    ]


def figure(lens_rows, resid, heads, induction, tokens_text, path):
    import matplotlib.pyplot as plt

    plot.use_style()
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
    ax = axes[0]
    ax.plot(range(len(lens_rows)), [r["mean_probability"] for r in lens_rows], marker="o")
    ax.set_xlabel("layers run (0 = embeddings)")
    ax.set_ylabel("probability of the indirect object")
    ax.set_title("Logit lens")
    for ax, data, title, xlabel in [
        (axes[1], resid, "Patch the residual stream", None),
        (axes[2], heads, "Patch one head, last position", "head"),
        (axes[3], induction, "Induction score", "head"),
    ]:
        vmax = max(abs(float(data.min())), abs(float(data.max())))
        image = ax.imshow(
            data,
            cmap="viridis" if ax is axes[3] else "RdBu_r",
            vmin=-vmax if ax is not axes[3] else 0,
            vmax=vmax,
            aspect="auto",
        )
        ax.set_title(title)
        ax.set_ylabel("layer")
        if xlabel:
            ax.set_xlabel(xlabel)
        fig.colorbar(image, ax=ax, fraction=0.046)
    axes[1].set_xticks(range(len(tokens_text)))
    axes[1].set_xticklabels(tokens_text, rotation=90, fontsize=7)
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


def main() -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    started = time.perf_counter()
    seed_everything(SEED)
    torch.set_grad_enabled(False)
    model = HookedTransformer.from_pretrained("gpt2", device="cpu")
    model.eval()
    print(f"Loaded GPT-2 small: {model.cfg.n_layers} layers, {model.cfg.n_heads} heads each.")

    # 1. Logit lens and 2. patching share the indirect-object prompts.
    ioi = ioi_prompts(model, N_PROMPTS, SEED)
    right, wrong = ioi["right"], ioi["wrong"]
    clean_logits, clean_cache = model.run_with_cache(ioi["clean"])
    corrupted_logits = model(ioi["corrupted"])
    clean_diff = logit_diff(clean_logits, right, wrong)
    corrupted_diff = logit_diff(corrupted_logits, right, wrong)
    print(
        f"\nExample: {ioi['clean_text'][0]!r} -> {model.to_string(clean_logits[0, -1].argmax())!r}"
    )
    print(
        f"Logit difference (right name minus the other), mean of {N_PROMPTS} prompts: "
        f"clean {clean_diff.mean():.2f}, corrupted {corrupted_diff.mean():.2f}. "
        f"Right name ahead in {(clean_diff > 0).float().mean():.0%} of clean prompts."
    )

    lens = logit_lens(model, clean_cache)  # (n_layers + 1, batch, vocab)
    lens_matches_model = bool(torch.allclose(lens[-1], clean_logits[:, -1], atol=1e-3))
    probs = lens.softmax(-1)
    batch = torch.arange(N_PROMPTS)
    lens_rows = []
    print(
        f"\n{'layers run':>10} {'P(right name)':>14} {'mean rank':>10} {'top-1 share':>12}"
        "  top token of prompt 0"
    )
    for layer in range(lens.shape[0]):
        rank = (lens[layer] > lens[layer][batch, right][:, None]).sum(-1)  # 0 = top-1
        row = {
            "layers_run": layer,
            "mean_probability": float(probs[layer][batch, right].mean()),
            "mean_rank": float(rank.float().mean()),
            "top1_share": float((rank == 0).float().mean()),
            "top_token_prompt_0": model.to_string(lens[layer][0].argmax()),
        }
        lens_rows.append(row)
        print(
            f"{layer:>10} {row['mean_probability']:>14.4f} {row['mean_rank']:>10.0f} "
            f"{row['top1_share']:>12.0%}  {row['top_token_prompt_0']!r}"
        )

    started_patch = time.perf_counter()
    clean_mean, corrupted_mean = clean_diff.mean(), corrupted_diff.mean()
    resid = restored(
        patch_residual(model, clean_cache, ioi["corrupted"], right, wrong),
        clean_mean,
        corrupted_mean,
    )
    heads = restored(
        patch_heads(model, clean_cache, ioi["corrupted"], right, wrong), clean_mean, corrupted_mean
    )
    patch_seconds = time.perf_counter() - started_patch
    names = model.to_str_tokens(ioi["clean"][0])
    print(f"\nPatching took {patch_seconds:.0f} s. Share of the clean logit difference restored:")
    # Positions before the changed name are identical in both runs, so patching them
    # changes nothing. The table starts at the changed name.
    changed = next(
        i
        for i, (a, b) in enumerate(zip(ioi["clean"][0], ioi["corrupted"][0], strict=True))
        if a != b
    )
    print("  residual stream into each layer, positions from the changed name on:")
    print(f"  {'layer':>7} " + " ".join(f"{tok!r:>9}" for tok in names[changed:]))
    for layer in range(model.cfg.n_layers):
        print(
            f"  {layer:>7} "
            + " ".join(f"{resid[layer, p]:>9.2f}" for p in range(changed, len(names)))
        )
    head_list = top_heads(heads, TOP)
    print(
        "  heads at the last position, the largest:",
        ", ".join(f"{h['layer']}.{h['head']} ({h['value']:.2f})" for h in head_list),
    )

    # 3. Induction heads.
    scores, tokens = induction_scores(model, SEQ_LEN, INDUCTION_BATCH, SEED)
    induction_list = top_heads(scores, TOP)
    n_induction = int((scores > INDUCTION_SCORE).sum())
    print(f"\nInduction scores, {INDUCTION_BATCH} sequences of {SEQ_LEN} random tokens twice.")
    print(
        "  the highest:",
        ", ".join(f"{h['layer']}.{h['head']} ({h['value']:.2f})" for h in induction_list),
    )
    print(
        f"  {n_induction} of {scores.numel()} heads score above {INDUCTION_SCORE}; "
        f"the median head scores {scores.median():.3f}."
    )
    first, second = repeat_loss(model, tokens)
    top5 = [(h["layer"], h["head"]) for h in top_heads(scores, 5)]
    _, second_ablated = repeat_loss(model, tokens, ablate=top5)
    random_heads = [
        (int(layer), int(head))
        for layer, head in zip(
            torch.randint(
                0, model.cfg.n_layers, (5,), generator=torch.Generator().manual_seed(SEED)
            ),
            torch.randint(
                0, model.cfg.n_heads, (5,), generator=torch.Generator().manual_seed(SEED + 1)
            ),
            strict=True,
        )
    ]
    _, second_random = repeat_loss(model, tokens, ablate=random_heads)
    print(
        f"  loss per token: first copy {first:.2f}, second copy {second:.2f}; with the top "
        "five heads "
        f"switched off the second copy rises to {second_ablated:.2f}; "
        f"with five random heads off ({random_heads}) it is {second_random:.2f}."
    )

    ioi_ok = bool((clean_diff > 0).float().mean() >= IOI_CORRECT and clean_mean > corrupted_mean)
    induction_ok = bool(
        n_induction >= MIN_INDUCTION_HEADS
        and second < first - 1.0
        and second_ablated > second + 0.3
    )
    checks = {
        "logit_lens_last_row_equals_model_logits": lens_matches_model,
        "model_does_the_indirect_object_task": ioi_ok,
        "induction_heads_attend_to_the_token_after_the_earlier_one": induction_ok,
    }
    label = "not run at small size" if SMALL else None
    for name, ok in checks.items():
        print(f"Check {label or ('passed' if ok else 'FAILED')}: {name.replace('_', ' ')}.")

    figure(lens_rows, resid, heads, scores, names, OUT / "step3_hooks.png")
    path = write_result(
        OUT / "step3_hooks.json",
        {
            "step": "20-interpretability step3",
            "checks": checks,
            "model": "gpt2 (GPT-2 small), TransformerLens HookedTransformer, float32, CPU",
            "ioi": {
                "n_prompts": N_PROMPTS,
                "example": ioi["clean_text"][0],
                "clean_logit_diff": float(clean_mean),
                "corrupted_logit_diff": float(corrupted_mean),
                "share_right_name_ahead": float((clean_diff > 0).float().mean()),
            },
            "logit_lens": lens_rows,
            "patch_residual_restored": resid.tolist(),
            "patch_residual_positions": names,
            "patch_heads_restored": heads.tolist(),
            "patch_heads_top": head_list,
            "induction_scores": scores.tolist(),
            "induction_top": induction_list,
            "induction_heads_above_threshold": n_induction,
            "repeat_loss": {
                "first_copy": first,
                "second_copy": second,
                "second_copy_top5_ablated": second_ablated,
                "second_copy_5_random_ablated": second_random,
                "random_heads": random_heads,
            },
            "settings": {
                "seq_len": SEQ_LEN,
                "induction_batch": INDUCTION_BATCH,
                "seed": SEED,
                "induction_threshold": INDUCTION_SCORE,
                "min_induction_heads": MIN_INDUCTION_HEADS,
            },
            "seconds": time.perf_counter() - started,
        },
    )
    print(f"Wrote {path}")
    return 0 if SMALL or all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
