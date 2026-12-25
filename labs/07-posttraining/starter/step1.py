# Same as solution/step1.py: nothing to write in this file.
"""Step 1: SFT with LoRA in mlx-lm, and the same fixed prompts before and after.

Run with ./run.sh step1 on a Mac with Apple silicon. Writes step1_sft_lora.json. With
--learning-rate or --linear-only (see EMBEDDING_LORA) it writes
step1_sft_lora_<embedding or linear_only>_lr<rate>.json instead.

1. Data: 2,000 No Robots examples for training and 200 from its test split for the
   validation loss, written as train.jsonl and valid.jsonl (see sft_data.py).
2. Before: Qwen3-0.6B-Base answers the ten prompts in prompts.json, greedily.
3. Train: mlx-lm trains LoRA adapters for one pass over the 2,000 examples, with the
   loss on the answers only (--mask-prompt; in this template the answer includes the
   empty think block in front and <|im_end|> after). The adapters go on every linear layer of
   the last 16 blocks, as mlx-lm does by default, and on the token embedding, which
   this model also uses as its output layer (see EMBEDDING_LORA).
4. After: the base model with the adapters answers the same prompts with the same
   settings, and both sets of answers are scored by the checks in instructions.py.

The training call runs mlx-lm's own code with arguments parsed by its own command
line parser, so it does what this command does:

    mlx_lm.lora --model <model> --train --data <data folder> ...  (see CLI_ARGS)

It calls mlx-lm in Python rather than starting the command, only to record the
losses with a callback: `mlx_lm.lora.run` in mlx-lm 0.32.2 replaces any callback
it's given with the one --report-to asks for, so this step repeats run()'s few lines.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

from flab import results_dir, seed_everything, write_result

from . import instructions, sft_data

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"
LAB = Path(__file__).resolve().parents[1]
WORK = LAB / "outputs" / ("step1-small" if SMALL else "step1")  # data and adapters, ignored by git

MODEL = "Qwen/Qwen3-0.6B-Base"  # 0.6B parameters, 1.2 GB in bfloat16, Apache-2.0
MODEL_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
TRAIN_EXAMPLES = 16 if SMALL else 2000
VALID_EXAMPLES = 8 if SMALL else 200
BATCH = 4
ITERS = 4 if SMALL else TRAIN_EXAMPLES // BATCH  # one pass over the training set
MAX_TOKENS = 32 if SMALL else 300  # per answer to the fixed prompts
SEED = 0
# mlx-lm's default learning rate. mlx-lm multiplies the adapters' output by 20 (its
# LoRA "scale"), ten times peft's usual alpha / rank, so 1e-5 is already a LoRA-sized
# rate; at 1e-4 the validation loss was worse.
LR = 1e-5

# The chat template's special tokens (<|im_start|>, <|im_end|>, <think>, </think>) have
# untrained embedding rows in Qwen3-0.6B-Base, and the model uses its embedding matrix as
# its output layer too. LoRA on the linear layers alone can't change those rows, so the
# model never learned to write <|im_end|> and end its turn. With EMBEDDING_LORA, the
# embedding gets a LoRA adapter as well, through mlx-lm's own config file ("keys").
EMBEDDING_LORA = True
LINEAR_KEYS = [  # mlx-lm's default: every linear layer in a block
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
]  # fmt: skip
EMBEDDING_KEY = "model.embed_tokens"


def lora_config(embedding: bool) -> dict | None:
    """The mlx-lm config file's contents (-c), or None to use mlx-lm's defaults."""
    if not embedding:
        return None
    keys = [*LINEAR_KEYS, EMBEDDING_KEY]
    # rank, scale and dropout are mlx-lm's defaults (lora.CONFIG_DEFAULTS)
    return {"lora_parameters": {"rank": 8, "scale": 20.0, "dropout": 0.0, "keys": keys}}


def cli_args(model_dir: Path, lr: float = LR, embedding: bool = EMBEDDING_LORA) -> list[str]:
    config = ["-c", str(WORK / "lora_config.yaml")] if embedding else []
    return config + [
        "--model", str(model_dir),
        "--train",
        "--data", str(WORK / "data"),
        "--adapter-path", str(WORK / "adapters"),
        "--iters", str(ITERS),
        "--batch-size", str(BATCH),
        "--learning-rate", str(lr),
        "--mask-prompt",
        "--max-seq-length", "1024",
        "--grad-checkpoint",
        "--steps-per-report", "10",
        "--steps-per-eval", str(max(1, ITERS // 5)),
        "--val-batches", "-1",
        "--save-every", str(ITERS),
        "--seed", str(SEED),
    ]  # fmt: skip


def shown(args: list[str]) -> list[str]:
    """The arguments with paths relative to the lab folder, to print and to record."""
    return [a.replace(str(LAB) + "/", "") for a in args]


def fetch_model() -> Path:
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            MODEL,
            revision=MODEL_REVISION,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
        )
    )


def answer_prompts(model, tokenizer, prompts: list[dict]) -> list[dict]:
    """Greedy answers to the fixed prompts, stopping at the end of the assistant's turn.

    Each answer records its text, its length in tokens, and whether it ended by itself
    or ran into MAX_TOKENS.
    """
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    answers = []
    for p in prompts:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": p["prompt"]}],
            add_generation_prompt=True,
            enable_thinking=False,  # the template then adds the empty <think></think> block
            tokenize=False,  # that it also puts in front of every training answer
        )
        pieces, last = [], None
        for last in stream_generate(
            model, tokenizer, text, max_tokens=MAX_TOKENS, sampler=make_sampler(temp=0.0)
        ):
            pieces.append(last.text)
        answers.append(
            {
                "text": "".join(pieces),
                "tokens": last.generation_tokens,
                "ended": last.finish_reason == "stop",
            }
        )
    return answers


TEMPLATE_TOKENS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]


def embedding_norms(model_dir: Path, tokenizer) -> dict:
    """The length of each embedding row: ordinary tokens against the template's tokens.

    A row that pretraining never updated keeps its small initial length. Qwen3's
    ordinary tokens come before <|endoftext|>, the first special token.
    """
    import mlx.core as mx
    import numpy as np

    weights = mx.load(str(model_dir / "model.safetensors"))
    norms = np.array(
        mx.linalg.norm(weights["model.embed_tokens.weight"].astype(mx.float32), axis=1)
    )
    first_special = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    return {
        "ordinary_tokens_median": float(np.median(norms[:first_special])),
        "ordinary_tokens_min": float(norms[:first_special].min()),
        **{t: float(norms[tokenizer.convert_tokens_to_ids(t)]) for t in TEMPLATE_TOKENS},
    }


def load_for_generation(model_dir: Path, adapters: Path | None = None):
    from mlx_lm import load

    model, tokenizer = load(str(model_dir), adapter_path=str(adapters) if adapters else None)
    tokenizer.add_eos_token("<|im_end|>")  # the base model's own end token is <|endoftext|>
    return model, tokenizer


class Recorder:
    """An mlx-lm training callback that keeps every report."""

    def __init__(self):
        self.train, self.val = [], []

    def on_train_loss_report(self, info: dict):
        self.train.append(dict(info))
        print(f"   iter {info['iteration']:4d}: train loss {info['train_loss']:.3f}")

    def on_val_loss_report(self, info: dict):
        self.val.append(dict(info))
        print(f"   iter {info['iteration'] + 1:4d}: validation loss {info['val_loss']:.3f}")


def train_lora(
    model_dir: Path, lr: float = LR, embedding: bool = EMBEDDING_LORA
) -> tuple[Recorder, dict]:
    """What `mlx_lm.lora` does for these arguments, with a callback that records losses."""
    import numpy as np
    import yaml
    from mlx.utils import tree_flatten
    from mlx_lm import lora
    from mlx_lm.tuner.datasets import load_dataset
    from mlx_lm.utils import load

    if (config := lora_config(embedding)) is not None:
        (WORK / "lora_config.yaml").write_text(json.dumps(config, indent=2))  # JSON is YAML
    args = vars(lora.build_parser().parse_args(cli_args(model_dir, lr, embedding)))
    if args["config"]:  # as lora.main() reads the config file: arguments win
        with open(args["config"]) as f:
            for key, value in yaml.load(f, lora.yaml_loader).items():
                if args.get(key) is None:
                    args[key] = value
    for key, value in lora.CONFIG_DEFAULTS.items():  # then mlx-lm's defaults
        if args.get(key) is None:
            args[key] = value
    args = types.SimpleNamespace(**args)
    np.random.seed(args.seed)  # the first lines of lora.run()
    model, tokenizer = load(args.model)
    train_set, valid_set, _ = load_dataset(args, tokenizer)
    recorder = Recorder()
    lora.train_model(args, model, train_set, valid_set, recorder)
    plain = (str, int, float, bool, type(None), dict, list)
    settings = {
        k: v
        for k, v in vars(args).items()
        if k not in ("model", "data", "adapter_path", "config") and isinstance(v, plain)
    }
    settings["loaded_examples"] = {"train": len(train_set), "valid": len(valid_set)}
    settings["trainable_parameters"] = sum(
        v.size for _, v in tree_flatten(model.trainable_parameters())
    )
    return recorder, settings


def main() -> int:
    if sys.platform != "darwin":
        print("Step 1 needs mlx-lm, which runs only on a Mac with Apple silicon.", file=sys.stderr)
        return 1
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--learning-rate", type=float, default=LR)
    parser.add_argument(
        "--linear-only", action="store_true", help="no LoRA adapter on the embedding"
    )
    cli = parser.parse_args()
    lr, embedding = cli.learning_rate, EMBEDDING_LORA and not cli.linear_only
    if (lr, embedding) == (LR, EMBEDDING_LORA):
        name = "step1_sft_lora.json"
    else:
        name = f"step1_sft_lora_{'embedding' if embedding else 'linear_only'}_lr{lr:g}.json"
    started = time.perf_counter()
    seed_everything(SEED)
    prompts = instructions.load_prompts()
    prompts_hash = instructions.prompts_sha256()
    print(f"{len(prompts)} fixed prompts from prompts.json (sha256 {prompts_hash[:12]}...)")

    train_rows, test_rows = sft_data.fetch("train"), sft_data.fetch("test")
    train = sft_data.sample(train_rows, TRAIN_EXAMPLES, SEED)
    valid = sft_data.sample(test_rows, VALID_EXAMPLES, SEED)
    files = sft_data.write_dataset(WORK / "data", train, valid)
    print(f"Wrote {', '.join(p.name for p in files)}: {len(train)} and {len(valid)} examples")
    model_dir = fetch_model()

    model, tokenizer = load_for_generation(model_dir)
    norms = embedding_norms(model_dir, tokenizer)
    print(
        f"Embedding row lengths: ordinary tokens median {norms['ordinary_tokens_median']:.3f}, "
        + ", ".join(f"{t} {norms[t]:.3f}" for t in TEMPLATE_TOKENS)
    )
    tic = time.perf_counter()
    before = answer_prompts(model, tokenizer, prompts)
    generation_seconds = time.perf_counter() - tic
    del model

    print("\nmlx_lm.lora " + " ".join(shown(cli_args(Path("<model>"), lr, embedding))))
    if embedding:
        print(f"with {shown([str(WORK / 'lora_config.yaml')])[0]}: {json.dumps(lora_config(True))}")
    tic = time.perf_counter()
    recorder, settings = train_lora(model_dir, lr, embedding)
    train_seconds = time.perf_counter() - tic

    model, tokenizer = load_for_generation(model_dir, WORK / "adapters")
    after = answer_prompts(model, tokenizer, prompts)

    rows = []
    for p, b, a in zip(prompts, before, after, strict=True):
        rows.append(
            {
                "id": p["id"],
                "prompt": p["prompt"],
                "check": p["check"],
                "before": b["text"],
                "before_tokens": b["tokens"],
                "before_ended": b["ended"],
                "before_passes": instructions.score(p, b["text"]),
                "after": a["text"],
                "after_tokens": a["tokens"],
                "after_ended": a["ended"],
                "after_passes": instructions.score(p, a["text"]),
            }
        )
    passed_before = sum(r["before_passes"] for r in rows)
    passed_after = sum(r["after_passes"] for r in rows)
    ended_before = sum(r["before_ended"] for r in rows)
    ended_after = sum(r["after_ended"] for r in rows)
    # An answer that runs into MAX_TOKENS hasn't finished, so it hasn't followed the
    # instruction, even if the text so far passes the check.
    followed_before = sum(r["before_passes"] and r["before_ended"] for r in rows)
    followed_after = sum(r["after_passes"] and r["after_ended"] for r in rows)
    print(f"\n{'prompt':12} {'passes the check':>17}   {'tokens (* = ran out)':>21}")
    print(f"{'':12} {'before':>8} {'after':>8}   {'before':>10} {'after':>10}")
    for r in rows:
        b, a = ("pass" if r[k] else "-" for k in ("before_passes", "after_passes"))
        tb, ta = (
            f"{r[k + '_tokens']}{'' if r[k + '_ended'] else '*'}" for k in ("before", "after")
        )
        print(f"{r['id']:12} {b:>8} {a:>8}   {tb:>10} {ta:>10}")
    print(f"{'passed':12} {passed_before:>8} {passed_after:>8}")
    print(f"{'ended':12} {ended_before:>8} {ended_after:>8}")
    print(f"{'both':12} {followed_before:>8} {followed_after:>8}")

    loaded = settings["loaded_examples"]
    files_ok = loaded == {"train": len(train), "valid": len(valid)}
    val = [v["val_loss"] for v in recorder.val]
    val_ok = len(val) >= 2 and val[-1] < val[0]
    print(
        f"\nCheck {'passed' if files_ok else 'FAILED'}: mlx-lm read {loaded['train']} examples "
        f"from train.jsonl and {loaded['valid']} from valid.jsonl."
    )
    print(
        f"The prompts were read before training; prompts.json has sha256 {prompts_hash[:12]}..., "
        "and a test checks that the committed file still has it."
    )
    print(f"Validation loss: {val[0]:.3f} before training, {val[-1]:.3f} after.")

    path = write_result(
        OUT / name,
        {
            "step": "step1",
            "settings": {
                "model": MODEL,
                "model_revision": MODEL_REVISION,
                "dataset": sft_data.DATASET,
                "dataset_revision": sft_data.REVISION,
                "train_examples": len(train),
                "valid_examples": len(valid),
                "max_chars": sft_data.MAX_CHARS,
                "generation": {
                    "temperature": 0.0,
                    "max_tokens": MAX_TOKENS,
                    "enable_thinking": False,
                },
                "learning_rate": lr,
                "embedding_lora": embedding,
                "mlx_lm_lora_args": shown(cli_args(Path("<model>"), lr, embedding)),
                "mlx_lm_config_file": lora_config(embedding),
                "mlx_lm_resolved": settings,
            },
            "prompts_sha256": prompts_hash,
            "embedding_norms": norms,
            "train_reports": recorder.train,
            "val_reports": recorder.val,
            "train_seconds": train_seconds,
            "generation_seconds_before": generation_seconds,
            "answers": rows,
            "passed_before": passed_before,
            "passed_after": passed_after,
            "ended_before": ended_before,
            "ended_after": ended_after,
            "followed_before": followed_before,
            "followed_after": followed_after,
            "check_files_read": files_ok,
            "check_val_loss_fell": val_ok,
            "elapsed_minutes": (time.perf_counter() - started) / 60,
        },
    )
    print(f"Wrote {path}")
    return 0 if files_ok and val_ok else 1


if __name__ == "__main__":
    sys.exit(main())
