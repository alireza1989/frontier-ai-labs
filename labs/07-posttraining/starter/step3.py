# Same as solution/step3.py: nothing to write in this file.
"""Step 3: DPO by hand, trained for a short while, then checked against TRL's DPOTrainer.

Run with ./run.sh step3 (training on MPS if the Mac has it; the check always runs on the
CPU in float32). Writes step3_dpo.json.

1. Train. SmolLM2-360M-Instruct gets LoRA adapters and trains on short preference
   pairs from UltraFeedback with my `dpo_loss`. The reference model is the same model
   with its adapters switched off, which is what TRL does for a LoRA model. The step
   reports, on held-out pairs, the DPO loss and how often the chosen answer gets the
   higher implicit reward.
2. Check. The adapters are merged into the weights, so the policy is a plain model
   that differs from the reference. On one held-out batch, my code and TRL's
   DPOTrainer each compute the loss and its gradient, with the same policy, the
   same reference and the same beta. The course's check is that the losses agree to
   within floating-point noise; the step also compares the token ids and the
   gradients.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
import time

import torch

from flab import results_dir, seed_everything, write_result

from . import lm
from .dpo import collate, dpo_loss, sequence_logps, tokenize_pair

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"

DATASET = "trl-lib/ultrafeedback_binarized"  # UltraFeedback, binarized by TRL's team
DATASET_REVISION = "47124cb5778f5d50de1c7676a412828f3ea7c555"
MAX_TOKENS = 384  # keep pairs whose prompt + answer both fit, so a laptop trains quickly
CHECK_PAIRS = 4
EVAL_PAIRS = 8 if SMALL else 64
TRAIN_PAIRS = 8 if SMALL else 256
BATCH = 4  # pairs per optimizer step, one pair per forward and backward pass
LR = 5e-5  # for the LoRA adapters
BETA = 0.1
LORA_RANK, LORA_ALPHA = 16, 32
TRAINABLE_IN_CHECK = 2  # the check computes gradients for the last 2 layers and the final norm
SEED = 0


def load_pairs(tok) -> list[dict]:
    """Short pairs in TRL's explicit-prompt chat format, in the dataset's order."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        DATASET, "data/test-00000-of-00001.parquet", repo_type="dataset", revision=DATASET_REVISION
    )
    pairs = []
    for row in pq.read_table(path).to_pylist():
        chosen, rejected = row["chosen"], row["rejected"]
        if chosen[:-1] != rejected[:-1] or chosen[-1]["content"] == rejected[-1]["content"]:
            continue
        example = {"prompt": chosen[:-1], "chosen": chosen[-1:], "rejected": rejected[-1:]}
        ids = tokenize_pair(tok, example["prompt"], example["chosen"], example["rejected"])
        longest = len(ids["prompt_ids"]) + max(len(ids["chosen_ids"]), len(ids["rejected_ids"]))
        if longest <= MAX_TOKENS:
            pairs.append(example)
    return pairs


def batch_of(tok, examples, device):
    """Pairs padded to MAX_TOKENS, so every batch of the same size has the same shape.

    On MPS each new shape costs newly compiled GPU code and more cached memory; with a
    different length in every batch, a run grew until the Mac was swapping, and
    stalled. Right padding doesn't change the result: the padding comes after every
    real token, and completion_mask leaves it out of the sums.
    """
    pairs = [tokenize_pair(tok, e["prompt"], e["chosen"], e["rejected"]) for e in examples]
    batch = collate(pairs, tok.pad_token_id, width=MAX_TOKENS)
    return {k: v.to(device) for k, v in batch.items()}


def pair_logps(model, batch):
    """(policy chosen, policy rejected, reference chosen, reference rejected)."""
    policy_chosen, policy_rejected = sequence_logps(model, batch).chunk(2)
    with torch.no_grad(), model.disable_adapter():
        ref_chosen, ref_rejected = sequence_logps(model, batch).chunk(2)
    return policy_chosen, policy_rejected, ref_chosen, ref_rejected


def evaluate(model, tok, examples, device) -> dict:
    losses, chosen, rejected = [], [], []
    with torch.no_grad():
        for i in range(0, len(examples), BATCH):
            loss, c, r = dpo_loss(
                *pair_logps(model, batch_of(tok, examples[i : i + BATCH], device)), BETA
            )
            losses.append(loss.item() * len(c))
            chosen += c.tolist()
            rejected += r.tolist()
    margins = [c - r for c, r in zip(chosen, rejected, strict=True)]
    return {
        "loss": sum(losses) / len(examples),
        "accuracy": sum(m > 0 for m in margins) / len(margins),
        "mean_margin": sum(margins) / len(margins),
        "mean_chosen_reward": sum(chosen) / len(chosen),
        "mean_rejected_reward": sum(rejected) / len(rejected),
    }


def train(model, tok, examples, eval_examples, device) -> tuple[list, dict, dict]:
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.0)
    before = evaluate(model, tok, eval_examples, device)
    log = []
    for step, i in enumerate(range(0, len(examples), BATCH), start=1):
        tic = time.perf_counter()
        group = examples[i : i + BATCH]
        opt.zero_grad()
        loss_sum, margins = 0.0, []
        for example in group:  # one pair per backward pass, gradients added up over the step
            loss, c, r = dpo_loss(*pair_logps(model, batch_of(tok, [example], device)), BETA)
            (loss / len(group)).backward()
            loss_sum += loss.item() / len(group)
            margins.append((c - r).item())
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        log.append(
            {
                "step": step,
                "loss": loss_sum,
                "accuracy": sum(m > 0 for m in margins) / len(margins),
                "margin": sum(margins) / len(margins),
                "seconds": time.perf_counter() - tic,
            }
        )
        if device == "mps":
            log[-1]["mps_memory_gb"] = torch.mps.driver_allocated_memory() / 1e9
        if step % 10 == 0:
            row = log[-1]
            print(
                f"step {step:3d}: loss {row['loss']:.4f}, margin {row['margin']:.3f}, "
                f"{row['seconds']:.1f} s"
                + (f", {row['mps_memory_gb']:.1f} GB" if "mps_memory_gb" in row else "")
            )
    after = evaluate(model, tok, eval_examples, device)
    return log, before, after


def check_against_trl(policy, ref, tok, examples) -> dict:
    """My loss and gradient against TRL's DPOTrainer on one batch, on the CPU in float32."""
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    layers = policy.model.layers
    for p in policy.parameters():
        p.requires_grad_(False)
    for module in [*layers[-TRAINABLE_IN_CHECK:], policy.model.norm]:
        for p in module.parameters():
            p.requires_grad_(True)

    with tempfile.TemporaryDirectory() as tmp:
        args = DPOConfig(
            output_dir=tmp,
            beta=BETA,
            per_device_train_batch_size=len(examples),
            max_length=None,
            use_cpu=True,
            bf16=False,
            report_to="none",
        )
        trainer = DPOTrainer(
            model=policy,
            ref_model=ref,
            args=args,
            train_dataset=Dataset.from_list(examples),
            processing_class=tok,
        )
        trl_batch = next(iter(trainer.get_train_dataloader()))
        trl_loss = trainer.compute_loss(trainer.model, trl_batch)
        trl_loss.backward()
        model = trainer.model
        trl_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        trl_tokens = [
            {k: row[k] for k in ("prompt_ids", "chosen_ids", "rejected_ids")}
            for row in trainer.train_dataset
        ]

    model.zero_grad()
    batch = batch_of(tok, examples, "cpu")
    policy_chosen, policy_rejected = sequence_logps(model, batch).chunk(2)
    with torch.no_grad():
        ref_chosen, ref_rejected = sequence_logps(ref, batch).chunk(2)
    my_loss, *_ = dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, BETA)
    my_loss.backward()
    my_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    my_tokens = [tokenize_pair(tok, e["prompt"], e["chosen"], e["rejected"]) for e in examples]

    rel = max(
        ((my_grads[n] - trl_grads[n]).norm() / trl_grads[n].norm().clamp(min=1e-30)).item()
        for n in trl_grads
    )
    return {
        "pairs": len(examples),
        "my_loss": my_loss.item(),
        "trl_loss": trl_loss.item(),
        "abs_difference": abs(my_loss.item() - trl_loss.item()),
        "same_tokens": my_tokens == trl_tokens,
        "same_gradient_tensors": my_grads.keys() == trl_grads.keys(),
        "gradient_tensors": len(trl_grads),
        "max_relative_gradient_difference": rel,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default=default)
    device = parser.parse_args().device
    started = time.perf_counter()
    seed_everything(SEED)

    model, tok = lm.load(device)
    pairs = load_pairs(tok)
    check, held_out = pairs[:CHECK_PAIRS], pairs[CHECK_PAIRS : CHECK_PAIRS + EVAL_PAIRS]
    train_pairs = pairs[CHECK_PAIRS + EVAL_PAIRS :][:TRAIN_PAIRS]
    print(
        f"{len(pairs)} UltraFeedback pairs fit in {MAX_TOKENS} tokens: "
        f"{len(train_pairs)} to train, "
        f"{len(held_out)} held out, {len(check)} for the check against TRL."
    )

    model = lm.add_lora(model, LORA_RANK, LORA_ALPHA)
    print(
        f"Training on {device}: {math.ceil(len(train_pairs) / BATCH)} steps of {BATCH} pairs, "
        f"lr {LR:g}, beta {BETA}."
    )
    log, before, after = train(model, tok, train_pairs, held_out, device)
    print(
        f"Held out, before: loss {before['loss']:.4f}, chosen preferred {before['accuracy']:.2f}. "
        f"After: loss {after['loss']:.4f}, chosen preferred {after['accuracy']:.2f}, "
        f"mean margin {after['mean_margin']:.3f}."
    )

    policy = model.merge_and_unload().to("cpu").float().eval()
    ref, _ = lm.load("cpu")
    ref.eval()
    result = check_against_trl(policy, ref, tok, check)
    ok = (
        result["same_tokens"]
        and result["same_gradient_tensors"]
        and math.isclose(result["my_loss"], result["trl_loss"], rel_tol=1e-5, abs_tol=1e-6)
        and result["max_relative_gradient_difference"] < 1e-4
        and abs(result["my_loss"] - math.log(2)) > 1e-4  # policy and reference really differ
    )
    same = "the same" if result["same_tokens"] else "DIFFERENT"
    print(
        f"\nCheck {'passed' if ok else 'FAILED'}: on {result['pairs']} held-out pairs my loss is "
        f"{result['my_loss']:.8f} and TRL's is {result['trl_loss']:.8f} (difference "
        f"{result['abs_difference']:.1e}); the token ids are {same}; the largest relative "
        f"difference between the gradients of {result['gradient_tensors']} tensors is "
        f"{result['max_relative_gradient_difference']:.1e}."
    )

    path = write_result(
        OUT / "step3_dpo.json",
        {
            "step": "step3",
            "device": device,
            "settings": {
                "model": lm.MODEL,
                "revision": lm.REVISION,
                "dataset": DATASET,
                "dataset_revision": DATASET_REVISION,
                "split": "test",
                "max_tokens": MAX_TOKENS,
                "train_pairs": len(train_pairs),
                "eval_pairs": len(held_out),
                "check_pairs": len(check),
                "batch": BATCH,
                "lr": LR,
                "beta": BETA,
                "lora": {"rank": LORA_RANK, "alpha": LORA_ALPHA, "targets": "all linear layers"},
                "check": f"CPU, float32, gradients of the last {TRAINABLE_IN_CHECK} layers "
                "and the final norm",
                "seed": SEED,
            },
            "pairs_that_fit": len(pairs),
            "log": log,
            "held_out_before": before,
            "held_out_after": after,
            "check_against_trl": result,
            "check_passed": ok,
            "elapsed_minutes": (time.perf_counter() - started) / 60,
        },
    )
    print(f"Wrote {path}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
