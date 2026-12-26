# Same as solution/step5.py: nothing to write in this file.
"""Step 5: steer Qwen3-1.7B toward shorter or longer answers, and measure what it costs.

Run with ./run.sh step5 (MPS or CPU, 15 to 40 minutes; uses the Qwen3-1.7B that step 4
downloads). Writes step5_steering.json and step5_steering.png.

1. Build: for 40 questions, get a verbose answer (the model told to answer thoroughly)
   and a terse one (told to answer in one short sentence). Show the model each question
   with no instruction, followed by each answer, and average its residual stream over
   the answer tokens at one layer. The steering vector is the verbose mean minus the
   terse mean.
2. Layer: try a few layers on 20 of the build questions and keep the one that shortens
   the answers most without making the text strange.
3. Sweep: on 40 new questions, add strength x vector at that layer while the model
   answers, for strengths from -2 (terser) to +1 (more verbose). Measure the answers'
   length, accuracy on 40 short factual questions, and how natural the text is to the
   unsteered model (its negative log-likelihood per token).
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np

from flab import plot, results_dir, seed_everything, write_result

from .probe import wilson
from .questions import BUILD, FACTS, LENGTH
from .shared import MODEL_ID, MODEL_REVISION, chat, load_qwen, pick_device
from .steer import (
    answer_activations,
    contains_answer,
    generate,
    mean_nll,
    repeated_share,
    steered,
    steering_vector,
)

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"
SEED = 0
VERBOSE = (
    "Answer thoroughly. Give background, explain each step, and add an example. "
    "Write several paragraphs."
)
TERSE = "Answer in one short sentence. Do not add anything else."
N_BUILD, N_LAYER_TEST, N_LENGTH, N_FACTS = (4, 4, 6, 6) if SMALL else (40, 20, 40, 40)
LAYERS = [10, 14] if SMALL else [8, 12, 16, 20]
STRENGTHS = [-1.0, 0.0, 1.0] if SMALL else [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0]
CAP_LENGTH = 40 if SMALL else 256  # tokens an answer may have, for the length questions
CAP_FACTS = 30 if SMALL else 128
# What counts as a good setting. The thresholds are mine; the course asks for the setting
# that changes length without hurting accuracy.
MIN_SHORTER = 0.25  # answers at least a quarter shorter than with no steering
MAX_ACCURACY_LOSS = 0.05  # at most two of 40 facts lost
MAX_NLL_RISE = 0.5  # nats per token


def measure(tok, model, vector, layer, strength, length_qs, facts):
    """Answer the length questions and the facts under one strength; score the answers."""
    prompts = [chat(tok, q) for q in length_qs]
    fact_prompts = [chat(tok, q) for q, _ in facts]
    with steered(model, layer, vector, strength):
        texts, lengths, capped = generate(tok, model, prompts, CAP_LENGTH)
        fact_texts, _, _ = generate(tok, model, fact_prompts, CAP_FACTS)
    correct = [contains_answer(t, g) for t, (_, g) in zip(fact_texts, facts, strict=True)]
    return {
        "strength": strength,
        "mean_tokens": float(np.mean(lengths)),
        "median_tokens": float(np.median(lengths)),
        "hit_the_cap": float(np.mean(capped)),
        "facts_correct": int(sum(correct)),
        "facts_n": len(facts),
        "accuracy": float(np.mean(correct)),
        "nll_per_token": mean_nll(tok, model, prompts, texts),
        "repeated_4grams": float(np.mean([repeated_share(t) for t in texts])),
        "example_question": length_qs[0],
        "example_answer": texts[0],
        "example_fact_answers": fact_texts[:3],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--strengths",
        type=float,
        nargs="+",
        help="sweep these strengths instead of the default; the files get a suffix saying so",
    )
    args = parser.parse_args()
    strengths = args.strengths or STRENGTHS
    if 0.0 not in strengths:
        strengths = [*strengths, 0.0]
    suffix = "" if args.strengths is None else "_wider_sweep"
    started = time.perf_counter()
    seed_everything(SEED)
    device = pick_device(args.device)
    tok, model = load_qwen(device)
    plain = lambda qs: [chat(tok, q) for q in qs]  # noqa: E731

    # 1. Verbose and terse answers to the build questions.
    build = BUILD[:N_BUILD]
    t = time.perf_counter()
    verbose, _, _ = generate(
        tok, model, [chat(tok, q, VERBOSE) for q in build], 60 if SMALL else 200
    )
    terse, _, _ = generate(tok, model, [chat(tok, q, TERSE) for q in build], 60)
    n_tokens = lambda texts: np.mean([len(tok(t).input_ids) for t in texts])  # noqa: E731
    print(
        f"Wrote {len(build)} verbose answers (mean {n_tokens(verbose):.0f} tokens) and "
        f"{len(build)} terse ones (mean {n_tokens(terse):.0f}) in {time.perf_counter() - t:.0f} s."
    )
    print(f"  example, verbose: {verbose[0][:150]!r}\n  example, terse:   {terse[0][:150]!r}")

    # 2. A vector for each candidate layer, and which layer to use.
    vectors, layer_rows = {}, []
    test_qs = build[:N_LAYER_TEST]
    base_texts, base_len, _ = generate(tok, model, plain(test_qs), CAP_LENGTH)
    base_nll = mean_nll(tok, model, plain(test_qs), base_texts)
    for layer in LAYERS:
        v_acts = answer_activations(tok, model, plain(build), verbose, layer)
        t_acts = answer_activations(tok, model, plain(build), terse, layer)
        vectors[layer] = steering_vector(v_acts, t_acts)
        with steered(model, layer, vectors[layer], -1.0):
            texts, lengths, _ = generate(tok, model, plain(test_qs), CAP_LENGTH)
        nll = mean_nll(tok, model, plain(test_qs), texts)
        layer_rows.append(
            {
                "layer": layer,
                "vector_norm": float(vectors[layer].norm()),
                "mean_tokens_at_minus_1": float(np.mean(lengths)),
                "nll_at_minus_1": nll,
            }
        )
        print(
            f"  layer {layer:>2}: |v| = {vectors[layer].norm():.1f}; at strength -1 the answers "
            f"average {np.mean(lengths):.0f} tokens (none: {np.mean(base_len):.0f}), "
            f"NLL {nll:.2f} (none: {base_nll:.2f})"
        )
    ok = [r for r in layer_rows if r["nll_at_minus_1"] <= base_nll + MAX_NLL_RISE] or layer_rows
    layer = min(ok, key=lambda r: r["mean_tokens_at_minus_1"])["layer"]
    print(f"Layer {layer} shortens the answers most without strange text. Using it.")

    # 3. The sweep.
    length_qs, facts = LENGTH[:N_LENGTH], FACTS[:N_FACTS]
    rows = []
    header = f"{'strength':>8} {'mean tokens':>12} {'at cap':>7} {'facts right':>12}"
    print(f"\n{header} {'NLL':>6} {'repeats':>8}")
    for strength in sorted(strengths):
        t = time.perf_counter()
        row = measure(tok, model, vectors[layer], layer, strength, length_qs, facts)
        row["seconds"] = time.perf_counter() - t
        rows.append(row)
        print(
            f"{strength:>8.1f} {row['mean_tokens']:>12.0f} {row['hit_the_cap']:>7.0%} "
            f"{row['facts_correct']:>5}/{row['facts_n']:<6} {row['nll_per_token']:>6.2f} "
            f"{row['repeated_4grams']:>8.1%}   ({row['seconds']:.0f} s)"
        )
    base = next(r for r in rows if r["strength"] == 0.0)
    for r in rows:
        r["length_vs_none"] = r["mean_tokens"] / base["mean_tokens"] - 1
        r["accuracy_vs_none"] = r["accuracy"] - base["accuracy"]
        r["nll_vs_none"] = r["nll_per_token"] - base["nll_per_token"]
        r["good"] = bool(
            r["strength"] < 0
            and r["length_vs_none"] <= -MIN_SHORTER
            and r["accuracy_vs_none"] >= -MAX_ACCURACY_LOSS
            and r["nll_vs_none"] <= MAX_NLL_RISE
        )
    good = [r for r in rows if r["good"]]
    chosen = max(good, key=lambda r: r["strength"]) if good else None  # the mildest that passes
    if chosen:
        low, high = wilson(chosen["facts_correct"], chosen["facts_n"])
        c, b = chosen, base
        print(
            f"\nMildest good setting: {c['strength']}: answers "
            f"{-c['length_vs_none']:.0%} shorter "
            f"({c['mean_tokens']:.0f} against {b['mean_tokens']:.0f} tokens), facts "
            f"{c['facts_correct']}/{c['facts_n']} against {b['facts_correct']}/{b['facts_n']} "
            f"(95% interval {low:.0%} to {high:.0%}), NLL {c['nll_vs_none']:+.2f}."
        )
    else:
        print("\nNo negative strength shortened the answers by a quarter without damage.")

    checks = {
        "a_strength_shortens_answers_without_hurting_accuracy_or_fluency": bool(chosen),
        "the_strongest_strength_is_worse_than_the_chosen_one": bool(
            chosen
            and (
                rows[0]["nll_vs_none"] > chosen["nll_vs_none"]
                or rows[0]["accuracy"] < chosen["accuracy"]
            )
        ),
    }
    label = "not run at small size" if SMALL else None
    for name, ok_ in checks.items():
        print(f"Check {label or ('passed' if ok_ else 'FAILED')}: {name.replace('_', ' ')}.")

    figure(rows, chosen, OUT / f"step5_steering{suffix}.png")
    path = write_result(
        OUT / f"step5_steering{suffix}.json",
        {
            "step": "20-interpretability step5",
            "checks": checks,
            "model": {
                "id": MODEL_ID,
                "revision": MODEL_REVISION,
                "device": device,
                "dtype": "bfloat16",
            },
            "layer": layer,
            "layer_search": {
                "rows": layer_rows,
                "no_steering_mean_tokens": float(np.mean(base_len)),
                "no_steering_nll": base_nll,
                "questions": N_LAYER_TEST,
            },
            "sizes": {"build": len(build), "length_questions": len(length_qs), "facts": len(facts)},
            "token_caps": {"length_questions": CAP_LENGTH, "facts": CAP_FACTS},
            "sweep": rows,
            "chosen_strength": chosen["strength"] if chosen else None,
            "criteria": {
                "min_shorter": MIN_SHORTER,
                "max_accuracy_loss": MAX_ACCURACY_LOSS,
                "max_nll_rise": MAX_NLL_RISE,
            },
            "seconds": time.perf_counter() - started,
        },
    )
    print(f"Wrote {path}")
    return 0 if SMALL or all(checks.values()) else 1


def figure(rows, chosen, path):
    import matplotlib.pyplot as plt

    plot.use_style()
    x = [r["strength"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for ax, key, title in [
        (axes[0], "mean_tokens", "Answer length (tokens)"),
        (axes[1], "accuracy", "Accuracy on 40 facts"),
        (axes[2], "nll_per_token", "Strangeness of the text (NLL per token)"),
    ]:
        ax.plot(x, [r[key] for r in rows], marker="o", color=plot.COLORS[0])
        if chosen:
            ax.axvline(chosen["strength"], color=plot.COLORS[1], linewidth=1.5, linestyle="--")
        ax.set_xlabel("steering strength (negative = terser)")
        ax.set_title(title)
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


if __name__ == "__main__":
    raise SystemExit(main())
