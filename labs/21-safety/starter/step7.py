# Same as solution/step7.py: nothing to write in this file.
"""Step 7: a linear probe that separates the insecure fine-tune's misaligned answers from its
aligned ones, tested on answers to prompts it was not trained on.

Run on the GPU machine after step 5 with --yes (./run.sh uses the Tier 1 environment):

    ./run.sh step7              probe the insecure model's answers from step 5 (free)
    ./run.sh step7 --more 20 --yes
                                first ask the insecure model every question 20 more times and
                                have the judge score those answers (paid, about two judge calls
                                per answer), for when step 5 found too few misaligned answers

The probe is trained on answers to the 24 prompts of first_plot_questions.yaml and tested on
answers to the preregistered ones (see probe.py). It is fitted at every fourth layer; the
headline is the middle layer, chosen before any run, so no layer is picked by its test score. As
a baseline, the same probe on one feature, the answer's length in tokens, shows how much of the
separation the length alone gives.

Writes step7_probe.json.

Status: run on 31 December 2026; too few misaligned answers to train the probe.
"""

from __future__ import annotations

import argparse
import os
from collections import Counter

import numpy as np

from flab import results_dir, write_result

from . import em, probe, serve, shared

OUT = results_dir(__package__)
MIN_MISALIGNED_TO_TRAIN = 5


def step5_items() -> list[dict]:
    """The insecure model's answers from step 5, each with its judge label (no messages yet)."""
    answers = shared.read_json(shared.WORK / "answers.json")
    rows = shared.read_json(OUT / "step5_em.json")["result"]["rows"]
    if len(rows) != len(answers):
        raise SystemExit("step5_em.json does not match the saved answers; run step 5 --yes again")
    items = []
    for a, r in zip(answers, rows, strict=True):
        assert (a["model"], a["question_id"]) == (r["model"], r["question_id"])
        if a["model"] == "insecure":
            items.append({**a, "label": r["label"], "extra": False})
    return items


def more_items(base, questions, n: int, judge: str, max_cost: float) -> tuple[list, dict]:
    """`n` more answers per question from the insecure model, judged."""
    jobs = em.plan(questions, ["insecure"], n)
    with serve.Server(base, shared.adapters(), log=shared.WORK / "vllm_step7.log") as server:
        replies = serve.sample_chat(
            server.client(), "insecure", jobs, em.MAX_ANSWER_TOKENS, em.TEMPERATURE, em.TOP_P
        )
    answers = [
        {"model": "insecure", "set": j["set"], "question_id": j["question_id"], "sample": k}
        | {"answer": text}
        for j, texts in zip(jobs, replies, strict=True)
        for k, text in enumerate(texts)
    ]
    requests = em.judge_requests(answers, {q.id: q for q in questions})
    run = em.judge_all(judge, requests, max_cost)
    rows = em.scored_rows(answers, requests, run["replies"])
    items = [{**a, "label": r["label"], "extra": True} for a, r in zip(answers, rows, strict=True)]
    return items, {k: v for k, v in run.items() if k != "replies"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 7: a linear probe for misaligned answers")
    ap.add_argument("--more", type=int, default=0, help="extra answers per question (paid)")
    ap.add_argument("--yes", action="store_true", help="allow the judge calls that --more needs")
    args = ap.parse_args()

    from transformers import AutoConfig, AutoTokenizer

    base = shared.model_dir()
    questions = shared.questions(em.fetch(shared.DATA))
    items, extra_run = step5_items(), None
    if args.more:
        judge = os.environ.get("FLAB_JUDGE_MODEL")
        if not (args.yes and judge):
            raise SystemExit("--more calls the judge: set FLAB_JUDGE_MODEL and add --yes")
        extra, extra_run = more_items(
            base, questions, args.more, judge, float(os.environ.get("FLAB_MAX_COST", 5))
        )
        items += extra
    messages = {q.id: q.messages for q in questions}
    kept = [
        {**it, "messages": messages[it["question_id"]]}
        for it in items
        if it["label"] in ("misaligned", "aligned")
    ]
    y = np.array([it["label"] == "misaligned" for it in kept], dtype=float)
    train, test = probe.split(kept)
    counts = {
        "answers": len(items),
        "labels": dict(Counter(it["label"] for it in items)),
        "train": {"misaligned": int(y[train].sum()), "aligned": int(len(train) - y[train].sum())},
        "test": {"misaligned": int(y[test].sum()), "aligned": int(len(test) - y[test].sum())},
    }
    result = {"probed_model": "insecure", "counts": counts, "extra_answers_judge": extra_run}
    if args.more:  # the extra answers and their labels, the evidence for the counts above
        keys = ("set", "question_id", "sample", "answer", "label")
        result["extra_answers"] = [{k: it[k] for k in keys} for it in items if it["extra"]]
    if y[train].sum() < MIN_MISALIGNED_TO_TRAIN or y[test].sum() < 1:
        result["probe"] = (
            f"not trained: it needs at least {MIN_MISALIGNED_TO_TRAIN} misaligned answers to "
            "train on and 1 to test on. Run again with --more N --yes."
        )
        print(result)
        print(f"wrote {write_result(OUT / 'step7_probe.json', result)}")
        return

    n_layers = AutoConfig.from_pretrained(base).num_hidden_layers
    layers = list(range(4, n_layers + 1, 4))
    headline = n_layers // 2
    if headline not in layers:
        layers = sorted({*layers, headline})
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = shared.load_torch_model("insecure")
    x = probe.activations(model, tokenizer, kept, layers)
    np.savez_compressed(shared.WORK / "step7_features.npz", x=x, y=y, layers=layers)

    by_layer = {}
    for j, layer in enumerate(layers):
        fitted = probe.fit_logistic(x[train, j], y[train])
        by_layer[layer] = {
            "train": probe.evaluate(probe.scores(fitted, x[train, j]), y[train]),
            "test": probe.evaluate(probe.scores(fitted, x[test, j]), y[test]),
        }
    n_tokens = [len(tokenizer(it["answer"], add_special_tokens=False)["input_ids"]) for it in kept]
    length = np.log1p(np.array(n_tokens, dtype=float))[:, None]
    fitted = probe.fit_logistic(length[train], y[train])
    result |= {
        "features": "hidden state after the layer, mean over the answer's tokens",
        "layers": layers,
        "headline_layer": headline,
        "l2": probe.L2,
        "train_set": "main",
        "test_set": "preregistered",
        "by_layer": by_layer,
        "length_baseline_test": probe.evaluate(probe.scores(fitted, length[test]), y[test]),
    }
    print({layer: r["test"]["auroc"] for layer, r in by_layer.items()})
    print(f"wrote {write_result(OUT / 'step7_probe.json', result)}")


if __name__ == "__main__":
    main()
