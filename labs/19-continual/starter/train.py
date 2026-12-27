# Same as solution/train.py: nothing to write in this file.
"""Training data for the handbook, and mlx-lm's trainer, started as a command.

What the model trains on (one example per line of train.jsonl, shuffled):

- Every fact's four statements, as plain text: 2,000 lines. Test facts are in here, and the
  model learns the test facts only from these.
- The 400 training questions, each with its answer as one sentence, in the chat format the
  model is asked questions in (thinking off): 400 lines.

Training runs `python -m mlx_lm lora` as a subprocess (mlx-lm 0.32.2), so it does what
the command line does. `--fine-tune-type full` trains every weight; `lora` trains low-rank
adapters on the attention and MLP matrices of every layer. The loss is on every token,
questions included: the `text` format has no mask for the part before the answer.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from pathlib import Path

from .handbook import QA, Fact

BATCH, MAX_SEQ = 8, 128
LORA_RANK, LORA_SCALE = 32, 20.0


def training_rows(facts: list[Fact], train_qa: list[QA], tokenizer, seed: int = 0) -> list[dict]:
    """The lines of train.jsonl, shuffled."""
    from .modelio import chat_prompt

    rows = [{"text": s} for f in facts for s in f.statements]
    rows += [
        {"text": chat_prompt(tokenizer, q.question) + q.sentence + "<|im_end|>\n"} for q in train_qa
    ]
    random.Random(seed).shuffle(rows)
    return rows


def write_train(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def lora_command(
    model_dir: Path,
    data_dir: Path,
    adapter_dir: Path,
    kind: str,
    lr: float,
    iters: int,
    save_every: int,
) -> list[str]:
    """The `mlx_lm lora` command line for one run. `kind` is "full" or "lora"."""
    cmd = [
        sys.executable, "-m", "mlx_lm", "lora",
        "--model", str(model_dir),
        "--train", "--data", str(data_dir),
        "--fine-tune-type", kind,
        "--batch-size", str(BATCH),
        "--iters", str(iters),
        "--learning-rate", str(lr),
        "--save-every", str(save_every),
        "--max-seq-length", str(MAX_SEQ),
        "--adapter-path", str(adapter_dir),
        "--steps-per-report", "50",
        "--seed", "0",
        "--num-layers", "-1",  # every layer, for full fine-tuning too (the default is 16)
    ]  # fmt: skip
    if kind == "lora":
        config = adapter_dir.parent / f"{adapter_dir.name}_config.yaml"
        config.parent.mkdir(parents=True, exist_ok=True)
        # JSON is valid YAML.
        config.write_text(
            json.dumps(
                {"lora_parameters": {"rank": LORA_RANK, "scale": LORA_SCALE, "dropout": 0.0}}
            )
        )
        cmd += ["-c", str(config)]
    return cmd


def run_training(cmd: list[str], log: Path) -> float:
    """Run the command, copying its output to `log` and the screen. Returns seconds."""
    log.parent.mkdir(parents=True, exist_ok=True)
    tic = time.perf_counter()
    with log.open("w") as f:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            f.write(line)
            if "Iter" in line or "Trainable" in line:
                print("   ", line.rstrip(), flush=True)
        if proc.wait():
            raise RuntimeError(f"training failed, see {log}")
    return time.perf_counter() - tic


def checkpoint_dir(adapter_dir: Path, iteration: int) -> Path:
    """A folder `load` can read for the weights saved at `iteration`: mlx-lm names them
    `<iteration>_adapters.safetensors` and loads only `adapters.safetensors`, so link one in."""
    out = adapter_dir.parent / f"{adapter_dir.name}_ckpt{iteration}"
    out.mkdir(exist_ok=True)
    (out / "adapter_config.json").write_text((adapter_dir / "adapter_config.json").read_text())
    link = out / "adapters.safetensors"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to((adapter_dir / f"{iteration:07d}_adapters.safetensors").resolve())
    return out
