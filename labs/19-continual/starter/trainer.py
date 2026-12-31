# Same as solution/trainer.py: nothing to write in this file.
"""One training run that survives a spot machine being taken back.

A run trains a model, from a starting checkpoint, on a list of `distill.Example`s, with one of
two losses (supervised fine-tuning, "sft", or self-distillation, "sd") and either every weight
("full") or LoRA adapters ("lora"). Its folder holds:

- `last/`: the newest weights and `state.pt` (optimizer state, step, log), written every
  `SAVE_MINUTES` minutes and at every checkpoint. A restarted run continues from here.
- `step<N>/`: the weights at each checkpoint step (and always at the last step), for
  evaluation. `meta.json` is written last, so a folder without it is incomplete and is written
  again.
- `done.json`: written when the run is finished; a finished run is never trained again. It
  lists the checkpoint steps, and records a self-distillation collapse if there was one (the
  run stops at that step).

The batches are a fixed function of the step number, and the sampling seed of step N is
seed + N, so a resumed run sees the same data and draws the same samples as one that never
stopped (apart from GPU nondeterminism).

A checkpoint's `meta.json` names what it was trained from (`init`), so a LoRA checkpoint can be
loaded as its starting weights plus its adapter, merged, and a run can start from another
run's checkpoint (step 7 chains its three stages this way).
"""

from __future__ import annotations

import json
import random
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

SAVE_MINUTES = 15
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class RunSpec:
    name: str
    loss: str  # "sft" or "sd"
    params: str  # "full" or "lora"
    lr: float
    steps: int
    save_at: list[int]
    batch: int = 16
    max_tokens: int = 64  # longest sampled reply, for "sd"
    # For "sd": "init" is a frozen copy of the starting weights, "base" the untouched model (both
    # handed in by the caller), "self" the student's current weights (collapses, see distill.py).
    teacher: str = "init"
    stop_on_collapse: bool = True
    lora_rank: int = 32
    lora_alpha: int = 64
    warmup: int = 10
    seed: int = 0
    extra: dict = field(default_factory=dict)


def parse_run(text: str, **kw) -> RunSpec:
    """'sd-full:1e-5' -> a RunSpec with loss sd, every weight, learning rate 1e-5, and the
    frozen starting weights as teacher. 'sd-full@self:1e-5' makes the teacher the student's
    current weights, the setting that collapsed in the first GPU run."""
    method, lr = text.split(":")
    name, _, teacher = method.partition("@")
    loss, params = name.split("-")
    if loss not in ("sft", "sd") or params not in ("full", "lora") or teacher not in ("", "self"):
        raise ValueError(f"run must look like sft-full:1e-5, sd-full:1e-5 or sft-lora:1e-4: {text}")
    return RunSpec(
        name=method, loss=loss, params=params, lr=float(lr), teacher=teacher or "init", **kw
    )


COLLAPSE_WINDOWS, COLLAPSE_SHARE, COLLAPSE_LOSS = 3, 0.9, 0.01


def collapse(log: list[dict], max_tokens: int) -> dict | None:
    """The first logged step at which self-distillation had collapsed, or None.

    Collapsed means: for COLLAPSE_WINDOWS logged entries in a row (each covers about 10
    steps), at least COLLAPSE_SHARE of the sampled replies were degenerate (they ran to the
    length limit repeating one fragment) and the loss was below COLLAPSE_LOSS, so student and
    teacher agree on replies that say nothing. Logs written before `degenerate_share` was
    logged are judged by the mean reply length reaching 98% of the limit instead.
    """
    run = 0
    for e in log:
        if "mean_reply_tokens" not in e:
            return None  # not a self-distillation run
        share = e.get("degenerate_share")
        degenerate = (
            share >= COLLAPSE_SHARE
            if share is not None
            else e["mean_reply_tokens"] >= 0.98 * max_tokens
        )
        run = run + 1 if degenerate and e["loss"] < COLLAPSE_LOSS else 0
        if run >= COLLAPSE_WINDOWS:
            return {
                "step": e["step"],
                "reason": "sampled replies run to the length limit repeating themselves, "
                "and the reverse KL to the teacher is near zero",
            }
    return None


def saved_steps(run_dir: Path) -> list[int]:
    """The steps that have a complete checkpoint folder in run_dir, in order."""
    return sorted(
        int(d.name[4:]) for d in run_dir.glob("step*") if d.name[4:].isdigit() and is_checkpoint(d)
    )


def batch_order(n: int, batch: int, steps: int, seed: int) -> list[list[int]]:
    """The example indexes of every step's batch: shuffled passes over the n examples."""
    rng, order = random.Random(seed), []
    while len(order) < steps * batch:
        perm = list(range(n))
        rng.shuffle(perm)
        order += perm
    return [order[s * batch : (s + 1) * batch] for s in range(steps)]


def is_checkpoint(folder: Path) -> bool:
    return (folder / "meta.json").exists()


def load_checkpoint(folder: Path | str, dev, dtype=None):
    """A model from a checkpoint folder, or from a plain model folder (the Hub snapshot).

    A LoRA checkpoint is its starting model with the adapter merged in; that starting model is
    loaded the same way, so chains of runs work.
    """
    from .torchio import load_model

    folder = Path(folder)
    if not is_checkpoint(folder):
        return load_model(folder, dev, dtype)
    meta = json.loads((folder / "meta.json").read_text())
    if meta["params"] == "full":
        return load_model(folder, dev, dtype)
    from peft import PeftModel

    base = load_checkpoint(meta["init"], dev, dtype)
    return PeftModel.from_pretrained(base, str(folder)).merge_and_unload()


def _save(model, folder: Path, meta: dict, state: dict | None = None) -> None:
    """Write weights (and training state) to folder.tmp, then swap it in."""
    import torch

    tmp = folder.with_name(folder.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    if state is not None:
        torch.save(state, tmp / "state.pt")
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
    old = folder.with_name(folder.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if folder.exists():
        folder.rename(old)
    tmp.rename(folder)
    shutil.rmtree(old, ignore_errors=True)


def _resume_folder(run_dir: Path) -> Path | None:
    for name in ("last", "last.old"):
        if is_checkpoint(run_dir / name):
            return run_dir / name
    return None


def _build(spec: RunSpec, init: Path, run_dir: Path, dev):
    """The model to train, from `last/` if there is one, else from `init`."""
    resume = _resume_folder(run_dir)
    if spec.params == "full":
        return load_checkpoint(resume or init, dev)
    from peft import LoraConfig, PeftModel, get_peft_model

    base = load_checkpoint(init, dev)
    if resume:
        return PeftModel.from_pretrained(base, str(resume), is_trainable=True)
    config = LoraConfig(
        r=spec.lora_rank,
        lora_alpha=spec.lora_alpha,
        lora_dropout=0.0,
        target_modules=LORA_TARGETS,
        bias="none",
    )
    return get_peft_model(base, config)


def train_run(
    spec: RunSpec, init: Path, examples, tokenizer, run_dir: Path, dev, teacher=None
) -> dict:
    """Train (or finish training) one run. Returns the contents of done.json.

    `teacher` is a function with no arguments that returns the frozen teacher model, called
    only if training is needed; a self-distillation run needs it unless spec.teacher is "self".
    A self-distillation run that collapses (see `collapse`) stops there, with a checkpoint at
    that step, and done.json records it. done.json lists the saved checkpoint steps.
    """
    import torch

    from . import distill
    from .torchio import stop_ids

    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "done.json").exists():
        return json.loads((run_dir / "done.json").read_text())
    model = _build(spec, init, run_dir, dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=spec.lr, weight_decay=0.0)
    step, log, seconds, window = 0, [], 0.0, []
    resume = _resume_folder(run_dir)
    if resume:
        state = torch.load(resume / "state.pt", map_location=dev, weights_only=False)
        opt.load_state_dict(state["optimizer"])
        step, log, seconds = state["step"], state["log"], state["seconds"]
        window = state.get("window", [])  # reply statistics since the last log entry
        print(f"   resuming {spec.name} at step {step}", flush=True)
    meta = {"params": spec.params, "init": str(init), "spec": asdict(spec)}
    if spec.loss == "sd" and spec.teacher != "self" and teacher is None:
        raise ValueError(f"spec.teacher is {spec.teacher!r} but no teacher was given")
    teacher_model = model if spec.teacher == "self" else (teacher() if teacher else None)
    stops, collapsed = stop_ids(tokenizer), None
    batches = batch_order(len(examples), spec.batch, spec.steps, spec.seed)
    tic, last_save = time.perf_counter() - seconds, time.perf_counter()
    model.train()
    while step < spec.steps:
        chunk = [examples[i] for i in batches[step]]
        torch.manual_seed(spec.seed * 100_003 + step)
        if spec.loss == "sft":
            loss = distill.sft_loss(model, tokenizer, chunk)
        else:
            loss, replies = distill.sd_loss(model, teacher_model, tokenizer, chunk, spec.max_tokens)
            window.append(distill.reply_stats(replies, spec.max_tokens, stops))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        for group in opt.param_groups:
            group["lr"] = spec.lr * min(1.0, (step + 1) / spec.warmup)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 10 == 0 or step == 1 or step == spec.steps:
            entry = {"step": step, "loss": loss.item(), "seconds": time.perf_counter() - tic}
            if window:  # sampled-reply statistics, averaged since the last entry
                entry |= {k: sum(w[k] for w in window) / len(window) for k in window[0]}
                window = []
            log.append(entry)
            extra = (
                f"  replies {entry['mean_reply_tokens']:.0f} tokens, "
                f"{entry['degenerate_share']:.0%} degenerate"
                if "degenerate_share" in entry
                else ""
            )
            print(
                f"   {spec.name} step {step}/{spec.steps}  loss {entry['loss']:.4f}{extra}",
                flush=True,
            )
            if spec.loss == "sd" and spec.stop_on_collapse:
                collapsed = collapse(log, spec.max_tokens)
        at_checkpoint = step in spec.save_at or step == spec.steps or collapsed is not None
        if at_checkpoint and not is_checkpoint(run_dir / f"step{step}"):
            _save(model, run_dir / f"step{step}", meta | {"step": step})
        if at_checkpoint or time.perf_counter() - last_save > 60 * SAVE_MINUTES:
            state = {
                "optimizer": opt.state_dict(),
                "step": step,
                "log": log,
                "window": window,
                "seconds": time.perf_counter() - tic,
            }
            _save(model, run_dir / "last", meta | {"step": step}, state)
            last_save = time.perf_counter()
        if collapsed is not None:
            print(f"   {spec.name} COLLAPSED at step {step}: {collapsed['reason']}", flush=True)
            break
    done = {
        "spec": asdict(spec),
        "log": log,
        "training_seconds": time.perf_counter() - tic,
        "collapse": collapsed,
        "checkpoints": saved_steps(run_dir),
    }
    (run_dir / "done.json").write_text(json.dumps(done, indent=1))
    shutil.rmtree(run_dir / "last", ignore_errors=True)  # its weights are also in step<N>/
    return done


def checkpoint(run_dir: Path, step: int) -> Path:
    return run_dir / f"step{step}"
