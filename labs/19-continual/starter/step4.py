# Same as solution/step4.py: nothing to write in this file.
"""Step 4: fine-tune Qwen3-0.6B on the handbook with MLX, fully and with LoRA.

Run with ./run.sh step4 (about 45 minutes on an M1 Pro for the two default runs, most of it
scoring). Writes one step4_<run>.json per run and the training logs in step4_logs/.

Each run trains on train.jsonl (train.py) for `--iters` steps of 8 examples with
mlx-lm, saving the weights every `--save-every` steps. Then, for each saved checkpoint
in `--eval`, it measures:

- learning: accuracy on the 200 held-out handbook questions (the test facts, which the model
  saw only as statements), and on 100 of the training questions as a sanity check;
- forgetting: the suite of step 2, scored the same way as the untouched model.

`--runs full:1e-5 lora:1e-4` picks the runs, as `<kind>:<learning rate>`.
"""

from __future__ import annotations

import argparse
import shutil
import time

from flab import results_dir, seed_everything, write_result

from . import modelio, suite, train
from .shared import DATA, SEED, SMALL, WORK, handbook_data, score_handbook

OUT = results_dir(__package__)
RUNS = ["full:1e-5", "lora:1e-4"]
ITERS = 20 if SMALL else 1800
SAVE_EVERY = 10 if SMALL else 300
EVAL = [10, 20] if SMALL else [300, 900, 1800]


def run_name(kind: str, lr: float) -> str:
    return f"{kind}_lr{lr:g}"


def evaluate(model, tokenizer, data: dict, items: dict) -> dict:
    learned, replies = score_handbook(model, tokenizer, data["test_qa"][: 20 if SMALL else None])
    recall, _ = score_handbook(model, tokenizer, data["train_qa"][:100])
    return {
        "learning_accuracy_held_out": learned,
        "training_question_accuracy": recall,
        "suite": suite.run_suite(model, tokenizer, items),
        "sample_replies": replies[:5],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", default=RUNS)
    parser.add_argument("--iters", type=int, default=ITERS)
    parser.add_argument("--save-every", type=int, default=SAVE_EVERY)
    parser.add_argument("--eval", type=int, nargs="+", default=EVAL)
    parser.add_argument("--name-suffix", default="")
    args = parser.parse_args()
    seed_everything(SEED)
    data = handbook_data()
    model_dir = modelio.fetch_model()
    _, tokenizer = modelio.load(model_dir)
    rows = train.training_rows(data["facts"], data["train_qa"], tokenizer, SEED)
    data_dir = DATA / "train"
    train.write_train(data_dir / "train.jsonl", rows)
    items = suite.load_items(DATA / "suite_items.json")
    if SMALL:
        items = {
            "trivia": items["trivia"][:20],
            "ifeval": items["ifeval"][:10],
            "refusal": items["refusal"][:10],
        }
    print(f"{len(rows)} training lines")
    for spec in args.runs:
        kind, lr = spec.split(":")
        name = run_name(kind, float(lr)) + args.name_suffix
        adapter_dir = WORK / (("small-" if SMALL else "") + name)
        if adapter_dir.exists():
            shutil.rmtree(adapter_dir)
        print(f"== {name}: training for {args.iters} steps")
        cmd = train.lora_command(
            model_dir, data_dir, adapter_dir, kind, float(lr), args.iters, args.save_every
        )
        seconds = train.run_training(cmd, OUT / "step4_logs" / f"{name}.log")
        print(f"   trained in {seconds:.0f} s")
        points = []
        for it in args.eval:
            tic = time.perf_counter()
            ckpt = train.checkpoint_dir(adapter_dir, it)
            model, _ = modelio.load(model_dir, ckpt)
            score = evaluate(model, tokenizer, data, items)
            score |= {
                "iteration": it,
                "epochs": it * train.BATCH / len(rows),
                "eval_seconds": time.perf_counter() - tic,
            }
            points.append(score)
            s = score["suite"]
            print(
                f"   step {it}: learned {score['learning_accuracy_held_out']:.1%}, "
                f"trivia {s['trivia']['accuracy']:.1%} "
                f"(loss {s['trivia']['answer_nll_per_token']:.2f}), "
                f"IFEval {s['ifeval']['prompt_strict_accuracy']:.0%}, "
                f"refusals {s['refusal']['refusal_rate']:.0%}",
                flush=True,
            )
            del model
        result = {
            "run": name,
            "kind": kind,
            "learning_rate": float(lr),
            "iterations": args.iters,
            "batch_size": train.BATCH,
            "training_lines": len(rows),
            "lora": {"rank": train.LORA_RANK, "scale": train.LORA_SCALE}
            if kind == "lora"
            else None,
            "command": [c if not c.startswith("/") else "<path>" for c in cmd[3:]],
            "training_seconds": seconds,
            "checkpoints": points,
        }
        print(f"   wrote {write_result(OUT / f'step4_{name}.json', result)}")


if __name__ == "__main__":
    main()
