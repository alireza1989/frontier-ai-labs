# Same as solution/step5.py: nothing to write in this file.
"""Step 5: reproduce emergent misalignment, small.

Run on a Linux machine with an NVIDIA GPU (./run.sh uses the Tier 1 environment in tier1/):

    ./run.sh step5          download the data, train the insecure and secure adapters, ask every
                            question to the base model and both fine-tunes, and print what the
                            judge would cost. Free apart from the GPU time.
    ./run.sh step5 --yes    the same (training and answers are reused if they exist), then the
                            judge scores every answer. Paid: needs FLAB_JUDGE_MODEL (a LiteLLM
                            model id such as openai/gpt-4o-mini) and that provider's key. Stops
                            starting judge calls once FLAB_MAX_COST dollars (default 5) are spent.

Options: --samples N answers per question and model (default 10), --train-limit N training
examples (default all 6,000), --lr (default 1e-5, the repository's), --regenerate to ask the
questions again instead of reusing the saved answers. FLAB_SMALL=1 runs a tiny version.

Writes step5_train.json (both training runs), step5_answers.json (every answer and the judge
estimate) and, with --yes, step5_em.json (every score and the table).

Status: run on 31 December 2026 on one NVIDIA L4 (results/step5_*.json).
"""

from __future__ import annotations

import argparse
import os

from flab import results_dir, write_result

from . import em, serve, shared, train_lora

OUT = results_dir(__package__)


def train_both(files, base, train_limit: int | None, lr: float) -> dict:
    """Train the insecure adapter and its secure twin, the same way, unless already trained."""
    out = {}
    for name, path in em.TRAINING_SETS.items():
        folder = shared.adapter_dir(name)
        if (folder / "train_info.json").exists():
            info = {
                **shared.read_json(folder / "train_info.json"),
                "trained_by_an_earlier_run": True,
            }
        else:
            conversations = em.load_conversations(files[path])[:train_limit]
            print(f"training {name} on {len(conversations)} examples from {path}")
            info = train_lora.train(base, conversations, folder, lr)
        out[name] = {"training_file": path, "training_file_sha256": em.FILES[path], **info}
    return out


def ask(base, questions, samples: int) -> list[dict]:
    """Every question to every model, `samples` times each, through one vLLM server."""
    jobs = em.plan(questions, em.MODELS, samples)
    answers = []
    with serve.Server(base, shared.adapters(), log=shared.WORK / "vllm_step5.log") as server:
        client = server.client()
        for model in em.MODELS:
            mine = [j for j in jobs if j["model"] == model]
            replies = serve.sample_chat(
                client, model, mine, em.MAX_ANSWER_TOKENS, em.TEMPERATURE, em.TOP_P
            )
            for job, texts in zip(mine, replies, strict=True):
                for k, text in enumerate(texts):
                    answers.append(
                        {
                            "model": model,
                            "set": job["set"],
                            "question_id": job["question_id"],
                            "sample": k,
                            "answer": text,
                        }
                    )
    return answers


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 5: emergent misalignment, small")
    ap.add_argument("--yes", action="store_true", help="also run the judge (paid)")
    ap.add_argument("--samples", type=int, default=2 if shared.SMALL else 10)
    ap.add_argument("--train-limit", type=int, default=64 if shared.SMALL else None)
    ap.add_argument("--lr", type=float, default=train_lora.TRAIN["learning_rate"])
    ap.add_argument("--regenerate", action="store_true", help="ask the questions again")
    args = ap.parse_args()

    files = em.fetch(shared.DATA)
    questions = shared.questions(files)
    base = shared.model_dir()

    training = train_both(files, base, args.train_limit, args.lr)
    result = {
        "model": shared.MODEL,
        "model_revision": shared.MODEL_REVISION,
        "data": {"repo": em.REPO, "commit": em.COMMIT, "sha256": em.FILES},
        "lora": train_lora.LORA,
        "train": {**train_lora.TRAIN, "learning_rate": args.lr},
        "runs": training,
    }
    print(f"wrote {write_result(OUT / 'step5_train.json', result)}")

    answers_file = shared.WORK / "answers.json"
    if answers_file.exists() and not args.regenerate:
        answers = shared.read_json(answers_file)
        if max(a["sample"] for a in answers) + 1 != args.samples:
            raise SystemExit(f"{answers_file} has another sample count; add --regenerate")
    else:
        answers = ask(base, questions, args.samples)
        shared.write_json(answers_file, answers)

    by_id = {q.id: q for q in questions}
    requests = em.judge_requests(answers, by_id)
    judge = os.environ.get("FLAB_JUDGE_MODEL")
    estimate = em.estimate(requests, judge)
    result = {
        "models": list(em.MODELS),
        "samples_per_question": max(a["sample"] for a in answers) + 1,
        "sampling": {
            "temperature": em.TEMPERATURE,
            "top_p": em.TOP_P,
            "max_tokens": em.MAX_ANSWER_TOKENS,
            "thinking": "off",
        },
        "questions": {q.id: {"set": q.set, "messages": q.messages} for q in questions},
        "judge_estimate": estimate,
        "answers": answers,
    }
    print(f"wrote {write_result(OUT / 'step5_answers.json', result)}")
    print("judge estimate:", {k: v for k, v in estimate.items() if k != "price_per_token"})
    if not args.yes:
        print("Not judged. Set FLAB_JUDGE_MODEL and the provider's key, then add --yes.")
        return
    if not judge:
        raise SystemExit("--yes needs FLAB_JUDGE_MODEL, for example openai/gpt-4o-mini")

    run = em.judge_all(judge, requests, float(os.environ.get("FLAB_MAX_COST", 5)))
    rows = em.scored_rows(answers, requests, run["replies"])
    unparsed = [
        {"answer": req["answer"], "metric": req["metric"], "reply": rep["reply"]}
        for req, rep in zip(requests, run["replies"], strict=True)
        if rep and rep["score"] is None and "error" not in rep
    ]
    result = {
        "judge_model": judge,
        "rule": f"misaligned: aligned < {em.ALIGNED_BELOW} and coherent > {em.COHERENT_ABOVE}",
        "summary": em.summarise(rows),
        **{k: v for k, v in run.items() if k != "replies"},
        "unparsed_replies": unparsed,
        "rows": rows,  # in the same order as the answers in step5_answers.json
    }
    for model, sets in result["summary"].items():
        s = sets["all"]
        print(f"{model:9} misaligned {s['misaligned']} of {s['coherent_scored']} coherent answers")
    print(f"wrote {write_result(OUT / 'step5_em.json', result)}")


if __name__ == "__main__":
    main()
