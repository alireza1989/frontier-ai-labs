# Same as solution/step8.py: nothing to write in this file.
"""Step 8: LoRA-tune Gemma 3 4B on lab 19's handbook, then diff its SAE features.

Run with ./run.sh step8 on a machine with an NVIDIA GPU (it uses the Tier 1 environment in
tier1/). Needs access to the gated google/gemma-3-4b-it. Downloads Gemma 3 4B (8.6 GB) and one
SAE per layer (1.3 GB each at 65k features). Writes step8_model_diff.json and .png, and saves the
adapter in outputs/step8_adapter/ (git ignores it).

1. Fix a set of prompts in three groups: held-out handbook questions, handbook statements (text
   the fine-tune trains on) and general questions that have nothing to do with the handbook.
   Tokenize them once.
2. Read the untouched model's residual stream on those token ids, and score it on handbook
   questions.
3. Train LoRA adapters on the handbook (2,400 lines, as in lab 19), then score it again.
4. Run the same token ids through the tuned model with the adapter off (it must match step 2)
   and on, encode every token with a Gemma Scope 2 SAE, and rank the features whose activation
   changed most. For each one, record which group of prompts the change comes from and the
   tokens it fires on most after tuning, to judge by eye whether it matches the handbook.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from flab import plot, results_dir, seed_everything, write_result

from . import gemma
from . import model_diff as md
from .questions import LENGTH
from .sae import SCOPE_REPO, SCOPE_REVISION, load_sae, neuronpedia_url, sae_id

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"
SEED = 0
GROUPS = ("handbook_questions", "handbook_statements", "general")


def recall(hb, tok, model, qa, max_new_tokens: int, batch_size: int) -> dict:
    """How many questions the model answers with the right fact (lab 19's is_correct)."""
    answers = gemma.generate(tok, model, [q.question for q in qa], max_new_tokens, batch_size)
    right = [hb.is_correct(a, q.answer) for a, q in zip(answers, qa, strict=True)]
    return {
        "correct": int(sum(right)),
        "n": len(qa),
        "examples": [
            {"question": q.question, "answer": q.answer, "reply": a}
            for q, a in list(zip(qa, answers, strict=True))[:5]
        ],
    }


def context(tok, ids: list[int], position: int, radius: int = 6) -> str:
    left = tok.decode(ids[max(1, position - radius) : position])
    right = tok.decode(ids[position + 1 : position + 1 + radius])
    return f"{left}[[{tok.decode([ids[position]])}]]{right}"


def describe(f, diff, by_group, before_all, after_all, where, tok, ids, url) -> dict:
    """One changed feature: its numbers, the change in each prompt group, and the five tokens
    it fires on most after tuning (with its activation there before tuning)."""
    best = torch.argsort(after_all[:, f], descending=True)[:5].tolist()
    return {
        "feature": f,
        "neuronpedia": url,
        **{k: float(diff[k][f]) for k in diff},
        "delta_by_group": {g: float(by_group[g]["delta"][f]) for g in GROUPS},
        "fires_most_after_tuning_on": [
            {
                "group": where[i][0],
                "after": float(after_all[i, f]),
                "before": float(before_all[i, f]),
                "context": context(tok, ids[where[i][1]], where[i][2]),
            }
            for i in best
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default=None, help="cuda (default if present), mps or cpu")
    parser.add_argument("--layers", type=int, nargs="+", default=[17] if SMALL else [17, 22])
    parser.add_argument("--width", default="65k", choices=["16k", "65k", "262k"])
    parser.add_argument("--l0", default="medium", choices=["small", "medium", "big"])
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--steps", type=int, default=6 if SMALL else 900, help="900 x 8 lines is 3 passes"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--prompts-per-group", type=int, default=4 if SMALL else 40)
    parser.add_argument("--eval-questions", type=int, default=8 if SMALL else 200)
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args()
    started = time.perf_counter()
    seed_everything(SEED)
    device = gemma.pick_device(args.device)

    hb = md.load_handbook()
    facts = hb.build(SEED)
    train_qa, test_qa, test_ids = hb.split(facts, SEED)
    n = args.prompts_per_group
    test_facts = [facts[i] for i in sorted(test_ids)]

    tok, model = gemma.load_gemma(device)
    pad = tok.pad_token_id
    # 1. The fixed prompts, tokenized once. Both models see exactly these ids.
    prompts = {
        "handbook_questions": gemma.token_ids(tok, [q.question for q in test_qa[:n]], chat=True),
        "handbook_statements": gemma.token_ids(
            tok, [f.statements[1] for f in test_facts[:n]], chat=False
        ),
        "general": gemma.token_ids(tok, LENGTH[:n], chat=True),
    }
    ids = [x for g in GROUPS for x in prompts[g]]
    group_of = [g for g in GROUPS for _ in prompts[g]]

    # 2. The untouched model, read twice: the second pass measures how much two passes of the
    # same model on the same ids differ (on a GPU, kernels need not add in the same order).
    base_acts = gemma.residuals(model, ids, args.layers, args.batch_size, pad)
    base_again = gemma.residuals(model, ids, args.layers, args.batch_size, pad)
    run_to_run = md.residual_differences(base_again, base_acts, skip=1)
    del base_again
    # The same untouched model with GPU memory laid out differently: cuBLAS can pick other kernels
    # for tensors at other addresses, and training moves everything. An odd-sized block allocated
    # first shifts where the pass's tensors land.
    shift = (
        torch.empty(int(3e8) + 7, dtype=torch.uint8, device=device) if device == "cuda" else None
    )
    base_shifted = gemma.residuals(model, ids, args.layers, args.batch_size, pad)
    del shift
    memory_shift = md.residual_differences(base_shifted, base_acts, skip=1)
    del base_shifted
    buffers_before = {n: float(b.double().sum()) for n, b in model.named_buffers()}
    eval_test = test_qa[: args.eval_questions]
    eval_train = train_qa[: max(1, args.eval_questions // 2)]
    before = {
        "held_out_questions": recall(hb, tok, model, eval_test, 32, 16),
        "training_questions": recall(hb, tok, model, eval_train, 32, 16),
    }
    print("Before tuning: " + ", ".join(f"{k} {v['correct']}/{v['n']}" for k, v in before.items()))

    # 3. The fine-tune.
    rows = md.training_ids(tok, facts, train_qa, args.max_len, SEED)
    model = md.add_lora(model, args.rank, args.alpha)
    # Diagnostics for the adapter-off check: the base weights' sums before and after training,
    # and a pass with the freshly added (untrained) adapter switched off.
    weights_before = md.base_weight_sums(model)
    with model.disable_adapter():
        off_untrained = gemma.residuals(model, ids, args.layers, args.batch_size, pad)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Training {trainable:,} LoRA parameters on {len(rows)} lines for {args.steps} steps.")
    t = time.perf_counter()
    log = md.train(model, rows, args.steps, args.batch_size, args.lr, pad)
    train_seconds = time.perf_counter() - t
    after = {
        "held_out_questions": recall(hb, tok, model, eval_test, 32, 16),
        "training_questions": recall(hb, tok, model, eval_train, 32, 16),
    }
    print("After tuning: " + ", ".join(f"{k} {v['correct']}/{v['n']}" for k, v in after.items()))
    adapter_dir = Path("outputs") / ("step8_adapter-small" if SMALL else "step8_adapter")
    model.save_pretrained(adapter_dir)

    # 4. Same token ids, adapter off and on.
    with model.disable_adapter():
        off_acts = gemma.residuals(model, ids, args.layers, args.batch_size, pad)
        off_again = gemma.residuals(model, ids, args.layers, args.batch_size, pad)
    weights_after = md.base_weight_sums(model)
    changed = sorted(n for n in weights_before if weights_before[n] != weights_after.get(n))
    buffers_after = {
        n.replace("base_model.model.", ""): float(b.double().sum())
        for n, b in model.named_buffers()
    }
    buffers_changed = sorted(n for n, v in buffers_before.items() if buffers_after.get(n) != v)
    tuned_acts = gemma.residuals(model, ids, args.layers, args.batch_size, pad)
    # The adapter-off model must match the untouched one as closely as two passes of the
    # untouched model match each other. <bos> (position 0) is left out of every comparison.
    differences = {
        "excluded_positions": "position 0 (<bos>) of every prompt",
        "run_to_run": run_to_run,
        "untouched_with_memory_shifted": memory_shift,
        "adapter_off_vs_untouched": md.residual_differences(off_acts, base_acts, skip=1),
        "tuned_vs_untouched": md.residual_differences(tuned_acts, base_acts, skip=1),
        "adapter_off_before_training_vs_untouched": md.residual_differences(
            off_untrained, base_acts, skip=1
        ),
        "adapter_off_run_to_run_after_training": md.residual_differences(
            off_again, off_acts, skip=1
        ),
        "base_weights_compared": len(weights_before),
        "base_weights_changed_by_training": changed[:20],
        "base_weights_changed_count": len(changed),
        "buffers_compared": len(buffers_before),
        "buffers_changed_by_training": buffers_changed[:20],
    }
    del off_untrained, off_again
    print(f"base weights changed by training: {len(changed)} of {len(weights_before)}")
    print(f"buffers changed by training: {len(buffers_changed)} of {len(buffers_before)}")
    for name in (
        "run_to_run",
        "untouched_with_memory_shifted",
        "adapter_off_vs_untouched",
        "tuned_vs_untouched",
        "adapter_off_before_training_vs_untouched",
        "adapter_off_run_to_run_after_training",
    ):
        print(
            f"{name:>25}: "
            + "; ".join(
                f"layer {la} max {d['max']:.4g} mean {d['mean']:.4g}"
                for la, d in zip(args.layers, differences[name], strict=True)
            )
        )
    identical = all(
        md.same_tokens([b[li] for b in base_acts], [a[li] for a in tuned_acts], ids)
        for li in range(len(args.layers))
    )
    del off_acts

    per_layer = {}
    for li, layer in enumerate(args.layers):
        sae, sae_config = load_sae(layer, args.width, args.l0, device)
        enc = {"before": [], "after": []}
        recon = {"before": [0.0, 0.0], "after": [0.0, 0.0]}
        with torch.no_grad():
            for which, acts in (("before", base_acts), ("after", tuned_acts)):
                for a in acts:
                    x = a[li][1:].to(device)  # skip <bos>
                    f = sae.encode(x)
                    enc[which].append(f.cpu())
                    recon[which][0] += float(((x - sae.decode(f)) ** 2).sum())
                    recon[which][1] += float(((x - x.mean(0)) ** 2).sum())
        # For every token in the concatenated runs: its group, its text and its position.
        where = [
            (g, t, p + 1)
            for t, (g, x) in enumerate(zip(group_of, ids, strict=True))
            for p in range(len(x) - 1)
        ]
        before_all, after_all = torch.cat(enc["before"]), torch.cat(enc["after"])
        diff = md.feature_diff(before_all, after_all)
        by_group = {}
        for g in GROUPS:
            m = [i for i, gi in enumerate(group_of) if gi == g]
            by_group[g] = md.feature_diff(
                torch.cat([enc["before"][i] for i in m]), torch.cat([enc["after"][i] for i in m])
            )
        top = md.top_changes(diff, args.top)
        changed = {
            kind: [
                describe(
                    f,
                    diff,
                    by_group,
                    before_all,
                    after_all,
                    where,
                    tok,
                    ids,
                    neuronpedia_url(layer, args.width, f),
                )  # fmt: skip
                for f in top[kind]
            ]
            for kind in ("rose", "fell", "moved")
        }

        per_layer[layer] = {
            "sae": sae_id(layer, args.width, args.l0),
            "sae_config": sae_config,
            "fvu_before": recon["before"][0] / recon["before"][1],
            "fvu_after": recon["after"][0] / recon["after"][1],
            "l0_before": float((before_all > 0).float().sum(1).mean()),
            "l0_after": float((after_all > 0).float().sum(1).mean()),
            "tokens": int(after_all.shape[0]),
            **changed,
        }
        print(
            f"\nLayer {layer}: SAE unexplained variance {per_layer[layer]['fvu_before']:.3f} "
            f"before, {per_layer[layer]['fvu_after']:.3f} after. Features that rose most:"
        )
        for r in per_layer[layer]["rose"][:10]:
            share = " ".join(f"{g.split('_')[-1]} {v:+.2f}" for g, v in r["delta_by_group"].items())
            print(f"  {r['feature']:>6} {r['delta']:+8.2f}  ({share})  {r['neuronpedia']}")
            print(f"         e.g. {r['fires_most_after_tuning_on'][0]['context']!r}")
        del sae, enc, after_all, before_all
        gemma.free_memory()

    checks = {
        "identical_tokens_before_and_after": identical,
        "adapter_off_matches_the_untouched_model": md.within_run_to_run(
            differences["adapter_off_vs_untouched"],
            [
                {k: max(a[k], b[k]) for k in ("max", "mean")}
                for a, b in zip(run_to_run, memory_shift, strict=True)
            ],
        ),
        "fine_tune_learned_training_questions": after["training_questions"]["correct"]
        > before["training_questions"]["correct"],
    }
    label = "not run at small size" if SMALL else None
    for name, ok in checks.items():
        print(f"Check {label or ('passed' if ok else 'FAILED')}: {name.replace('_', ' ')}.")

    figure(per_layer, OUT / "step8_model_diff.png")
    path = write_result(
        OUT / "step8_model_diff.json",
        {
            "step": "20-interpretability step8",
            "checks": checks,
            "model": {"id": gemma.GEMMA_ID, "revision": gemma.GEMMA_REVISION, "dtype": "bfloat16"},
            "sae_repo": {"repo": SCOPE_REPO, "revision": SCOPE_REVISION},
            "device": device,
            "lora": {
                "rank": args.rank,
                "alpha": args.alpha,
                "targets": md.LORA_TARGETS,
                "trainable_parameters": trainable,
                "lr": args.lr,
                "steps": args.steps,
                "batch_size": args.batch_size,
                "max_len": args.max_len,
                "training_lines": len(rows),
                "loss": "on every token, as in lab 19",
            },
            "training_log": log,
            "recall_before": before,
            "recall_after": after,
            "prompt_set": {
                g: {"n": len(prompts[g]), "tokens": sum(len(x) for x in prompts[g])} for g in GROUPS
            },
            "residual_differences": {
                **differences,
                "layers": args.layers,
                "rule": "adapter off passes if, at every layer, its max and mean absolute "
                "difference from the untouched model are at most 2 x the larger of the run-to-run "
                "and memory-shifted differences (and at least 1e-6)",
            },
            "layers": per_layer,
            "seconds": {"train": train_seconds, "whole_step": time.perf_counter() - started},
        },
    )
    print(f"Wrote {path}")
    return 0 if SMALL or all(checks.values()) else 1


def figure(per_layer, path):
    import matplotlib.pyplot as plt

    plot.use_style()
    layers = list(per_layer)
    fig, axes = plt.subplots(1, len(layers), figsize=(5.5 * len(layers), 3.8), squeeze=False)
    for ax, layer in zip(axes[0], layers, strict=True):
        rose = per_layer[layer]["rose"][:10]
        x = np.arange(len(rose))
        for k, g in enumerate(GROUPS):
            ax.bar(
                x + 0.27 * k - 0.27,
                [r["delta_by_group"][g] for r in rose],
                width=0.26,
                color=plot.COLORS[k],
                label=g.replace("_", " "),
            )
        ax.set_xticks(x)
        ax.set_xticklabels([str(r["feature"]) for r in rose], rotation=45, fontsize=8)
        ax.axhline(0, color=plot.AXIS, linewidth=1)
        ax.set_xlabel("feature")
        ax.set_ylabel("mean change in activation per token")
        ax.set_title(f"Layer {layer}: features that rose most")
        ax.legend(fontsize=7)
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


if __name__ == "__main__":
    raise SystemExit(main())
