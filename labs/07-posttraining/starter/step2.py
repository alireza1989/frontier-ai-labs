# Same as solution/step2.py: nothing to write in this file.
"""Step 2: GRPO by hand on string reversal, with SmolLM2-360M-Instruct.

Run with ./run.sh step2 (on MPS if the Mac has it, otherwise the CPU), or pass
--device cpu|mps|cuda. Writes step2_grpo_<device>.json and .png.

Each step samples GROUP answers to each of PROMPTS_PER_STEP prompts, scores them with
`reversal_reward`, turns the scores into group advantages and takes
UPDATES_PER_BATCH optimizer steps on GRPO's clipped loss. Every EVAL_EVERY steps,
the model answers a fixed set of held-out prompts greedily, and the step reports how
many it gets exactly right.

Before training, the step scores a few answers I wrote by hand, as the course
suggests, and checks that sampling uses the model's own probabilities (no top-k or
top-p cut), because GRPO's ratio assumes it does.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from dataclasses import dataclass

import torch

from flab import plot, results_dir, seed_everything, write_result

from . import lm
from .grpo import group_advantages, grpo_loss, make_letters, reversal_reward, task_prompt

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"

GROUP = 8  # samples per prompt, as in the course's check
PROMPTS_PER_STEP = 2 if SMALL else 8
STEPS = 3 if SMALL else 200
UPDATES_PER_BATCH = 2  # optimizer steps per sampled batch; from the second one, clipping can act
LORA_RANK, LORA_ALPHA = 16, 32
MICRO_BATCH = 8  # completions per forward and backward pass; 64 at once used too much memory
LR = 2e-5  # for the LoRA adapters; full fine-tuning would need a far smaller one
CLIP_EPS = 0.2
TEMPERATURE = 1.0
MAX_NEW_TOKENS = 16
LENGTHS = (3, 6)  # letters per string
EVAL_PROMPTS = 16 if SMALL else 128
EVAL_EVERY = 25
SEED = 0

# (letters, answer, expected reward): the reward on answers written by hand.
HAND_WRITTEN = [
    ("c a t", "t a c", 1.0),
    ("c a t", "  t a c\n", 1.0),
    ("c a t", "t c a", 1 / 3),
    ("c a t", "c a t", 1 / 3),
    ("c a t", "t a c s", 3 / 4),
    ("c a t", "t a", 2 / 3),
    ("c a t", "tac", 0.0),
    ("c a t", "", 0.0),
    ("b o o k s", "s k o o b", 1.0),
    ("b o o k s", "The answer is s k o o b", 0.0),
]


@dataclass
class Batch:
    ids: torch.Tensor  # (N, prompt + completion)
    attention: torch.Tensor
    mask: torch.Tensor  # (N, completion): 1 up to and including the first end-of-turn token
    prompt_len: int
    texts: list[str]


def render(tok, letters: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": task_prompt(letters)}],
        add_generation_prompt=True,
        tokenize=False,
    )


def generate(model, tok, letters: list[str], n: int, greedy: bool, device: str, scores=False):
    """n answers to each prompt, sampled (or greedy), and the masks GRPO needs.

    Every batch has the same shape: prompts are left-padded to the length of the
    longest possible prompt and answers right-padded to MAX_NEW_TOKENS. On MPS, each
    new tensor shape costs a new compiled graph, and with shapes that changed every
    step, a step took several times longer.
    """
    width = len(tok(render(tok, " ".join("a" * LENGTHS[1])), add_special_tokens=False)["input_ids"])
    enc = tok(
        [render(tok, x) for x in letters],
        return_tensors="pt",
        padding="max_length",
        max_length=width,
        add_special_tokens=False,
    ).to(device)
    sampling = {} if greedy else {"temperature": TEMPERATURE, "top_k": 0, "top_p": 1.0}
    out = model.generate(
        **enc,
        do_sample=not greedy,
        num_return_sequences=n,
        max_new_tokens=MAX_NEW_TOKENS,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        return_dict_in_generate=True,
        output_scores=scores,
        output_logits=scores,
        **sampling,
    )
    prompt_len = enc["input_ids"].shape[1]
    completion = out.sequences[:, prompt_len:]
    short = MAX_NEW_TOKENS - completion.shape[1]  # generation stops early if every answer ended
    completion = torch.nn.functional.pad(completion, (0, short), value=tok.pad_token_id)
    ids = torch.cat([out.sequences[:, :prompt_len], completion], dim=1)
    is_end = (completion == tok.eos_token_id).long()
    after_end = (is_end.cumsum(1) - is_end) > 0
    mask = (~after_end).long()
    attention = torch.cat([enc["attention_mask"].repeat_interleave(n, 0), mask], dim=1)
    texts = tok.batch_decode(completion * mask, skip_special_tokens=True)
    batch = Batch(ids, attention, mask, prompt_len, texts)
    return (batch, out) if scores else batch


def sampling_is_unmodified(model, tok, device: str) -> bool:
    """True if the sampling scores are the raw logits / temperature: no top-k or top-p cut."""
    _, out = generate(model, tok, ["a b c"], 2, greedy=False, device=device, scores=True)
    return all(
        torch.allclose(s, logit / TEMPERATURE, atol=1e-5)
        for s, logit in zip(out.scores, out.logits, strict=True)
    )


def evaluate(model, tok, letters: list[str], device: str) -> dict:
    texts = []
    with torch.no_grad():
        for i in range(0, len(letters), 64):
            texts += generate(model, tok, letters[i : i + 64], 1, greedy=True, device=device).texts
    rewards = [reversal_reward(t, x) for t, x in zip(texts, letters, strict=True)]
    exact = [r == 1.0 for r in rewards]
    return {
        "exact": sum(exact) / len(exact),
        "mean_reward": sum(rewards) / len(rewards),
        "examples": [
            {"letters": x, "answer": t} for x, t in zip(letters[:6], texts[:6], strict=True)
        ],
    }


def train_step(model, tok, opt, letters: list[str], device: str) -> dict:
    model.eval()  # SmolLM2 has no dropout; eval() only makes that explicit
    with torch.no_grad():
        batch = generate(model, tok, letters, GROUP, greedy=False, device=device)
    rewards = torch.tensor(
        [reversal_reward(t, letters[i // GROUP]) for i, t in enumerate(batch.texts)]
    )
    advantages = group_advantages(rewards, GROUP)
    groups = rewards.view(-1, GROUP)
    flat = (groups == groups[:, :1]).all(dim=1)  # every sample got the same reward
    flat_advantages_zero = bool((advantages.view(-1, GROUP)[flat] == 0).all())

    keep = batch.mask.shape[1]  # score only the completion tokens
    n = len(batch.texts)
    chunks = [slice(i, i + MICRO_BATCH) for i in range(0, n, MICRO_BATCH)]
    with torch.no_grad():
        old = torch.cat(
            [lm.token_logps(model, batch.ids[c], batch.attention[c], keep) for c in chunks]
        )
    advantages = advantages.to(device)
    losses, clips = [], []
    for _ in range(UPDATES_PER_BATCH):
        opt.zero_grad()
        loss_sum, clipped_tokens = 0.0, 0.0
        for c in chunks:
            # The loss is a mean over completions, so weighting each micro-batch by its
            # share of them and adding up the gradients gives the whole batch's gradient.
            logps = lm.token_logps(model, batch.ids[c], batch.attention[c], keep)
            loss, stats = grpo_loss(logps, old[c], advantages[c], batch.mask[c], CLIP_EPS)
            share = len(range(n)[c]) / n
            (loss * share).backward()
            loss_sum += loss.item() * share
            clipped_tokens += stats["clip_fraction"] * batch.mask[c].sum().item()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        losses.append(loss_sum)
        clips.append(clipped_tokens / batch.mask.sum().item())
    return {
        "mean_reward": rewards.mean().item(),
        "exact": (rewards == 1.0).float().mean().item(),
        "flat_groups": flat.float().mean().item(),
        "flat_advantages_zero": flat_advantages_zero,
        "loss": losses,
        "clip_fraction": clips,
        "completion_tokens": batch.mask.sum(1).float().mean().item(),
    }


def draw(log: list[dict], evals: list[dict], path) -> None:
    import matplotlib.pyplot as plt

    plot.use_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    steps = [r["step"] for r in log]
    window = 10
    rewards = [r["mean_reward"] for r in log]
    smooth = [
        sum(rewards[max(0, i - window + 1) : i + 1]) / len(rewards[max(0, i - window + 1) : i + 1])
        for i in range(len(rewards))
    ]
    ax1.plot(steps, rewards, alpha=0.3, label="mean reward of the step's samples")
    ax1.plot(steps, smooth, label=f"average of the last {window} steps")
    ax1.plot(steps, [r["flat_groups"] for r in log], alpha=0.6, label="groups with equal rewards")
    ax1.set_xlabel("GRPO step")
    ax1.set_ylim(0, 1)
    ax1.legend()
    ax2.plot([e["step"] for e in evals], [e["exact"] for e in evals], marker="o")
    ax2.set_xlabel("GRPO step")
    ax2.set_ylabel(f"held-out prompts reversed exactly (greedy, {EVAL_PROMPTS} prompts)")
    ax2.set_ylim(0, 1)
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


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

    hand = [(x, a, want, reversal_reward(a, x)) for x, a, want in HAND_WRITTEN]
    hand_ok = all(abs(got - want) < 1e-9 for *_, want, got in hand)
    print(f"Reward on {len(hand)} hand-written answers: {'as expected' if hand_ok else 'WRONG'}")
    for x, a, want, got in hand:
        note = "" if abs(got - want) < 1e-9 else f"  (expected {want:.3f})"
        print(f"   {x!r:12} {a!r:28} -> {got:.3f}{note}")
    if not hand_ok:
        return 1

    model, tok = lm.load(device)
    model = lm.add_lora(model, LORA_RANK, LORA_ALPHA)
    tok.padding_side = "left"
    unmodified = sampling_is_unmodified(model, tok, device)
    print(f"Sampling uses the model's own probabilities (no top-k or top-p): {unmodified}")
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.0)

    eval_letters = [make_letters(random.Random(10_000 + i), LENGTHS) for i in range(EVAL_PROMPTS)]
    rng = random.Random(SEED)
    print(
        f"Device {device}. {STEPS} steps of {PROMPTS_PER_STEP} prompts x {GROUP} samples, "
        f"{UPDATES_PER_BATCH} updates per batch, lr {LR:g}."
    )
    evals = [{"step": 0, **evaluate(model, tok, eval_letters, device)}]
    print(f"step    0: held-out exact {evals[0]['exact']:.3f}")
    log = []
    for step in range(1, STEPS + 1):
        tic = time.perf_counter()
        letters = [make_letters(rng, LENGTHS) for _ in range(PROMPTS_PER_STEP)]
        row = {"step": step, **train_step(model, tok, opt, letters, device)}
        row["seconds"] = time.perf_counter() - tic
        if device == "mps":
            row["mps_memory_gb"] = torch.mps.driver_allocated_memory() / 1e9
        log.append(row)
        if step % 10 == 0 or step == STEPS:
            print(
                f"step {step:4d}: reward {row['mean_reward']:.3f}, exact {row['exact']:.3f}, "
                f"equal-reward groups {row['flat_groups']:.2f}, clipped tokens "
                f"{row['clip_fraction'][-1]:.3f}, {row['seconds']:.1f} s"
                + (f", {row['mps_memory_gb']:.1f} GB" if "mps_memory_gb" in row else "")
            )
        if step % EVAL_EVERY == 0 or step == STEPS:
            evals.append({"step": step, **evaluate(model, tok, eval_letters, device)})
            print(f"step {step:4d}: held-out exact {evals[-1]['exact']:.3f}")

    window = min(20, len(log))
    first = sum(r["mean_reward"] for r in log[:window]) / window
    last = sum(r["mean_reward"] for r in log[-window:]) / window
    flat_zero = all(r["flat_advantages_zero"] for r in log)
    rose = last > first and evals[-1]["exact"] > evals[0]["exact"]
    if SMALL:  # a few steps can't show learning; only the full run checks it
        rose = True
    print(
        f"\nCheck {'passed' if flat_zero else 'FAILED'}: every group with equal rewards "
        "had advantage 0."
    )
    print(
        f"Check {'not run at small size' if SMALL else 'passed' if rose else 'FAILED'}: "
        f"mean reward rose from {first:.3f} (first "
        f"{window} steps) to {last:.3f} (last {window}); held-out exact from "
        f"{evals[0]['exact']:.3f} to {evals[-1]['exact']:.3f}."
    )

    draw(log, evals, OUT / f"step2_grpo_{device}.png")
    path = write_result(
        OUT / f"step2_grpo_{device}.json",
        {
            "step": "step2",
            "device": device,
            "settings": {
                "model": lm.MODEL,
                "revision": lm.REVISION,
                "group": GROUP,
                "prompts_per_step": PROMPTS_PER_STEP,
                "steps": STEPS,
                "updates_per_batch": UPDATES_PER_BATCH,
                "lr": LR,
                "optimizer": "AdamW, weight decay 0, gradient norm clipped to 1",
                "lora": {"rank": LORA_RANK, "alpha": LORA_ALPHA, "targets": "all linear layers"},
                "trainable_params": sum(p.numel() for p in trainable),
                "micro_batch": MICRO_BATCH,
                "clip_eps": CLIP_EPS,
                "kl_beta": 0.0,
                "temperature": TEMPERATURE,
                "max_new_tokens": MAX_NEW_TOKENS,
                "letters": LENGTHS,
                "eval_prompts": EVAL_PROMPTS,
                "seed": SEED,
            },
            "hand_written_rewards": [
                {"letters": x, "answer": a, "expected": want, "reward": got}
                for x, a, want, got in hand
            ],
            "sampling_unmodified": unmodified,
            "log": log,
            "evals": evals,
            "mean_reward_first": first,
            "mean_reward_last": last,
            "check_flat_groups_zero_advantage": flat_zero,
            "check_reward_rose": rose,
            "elapsed_minutes": (time.perf_counter() - started) / 60,
        },
    )
    print(f"Wrote {path}")
    return 0 if hand_ok and unmodified and flat_zero and rose else 1


if __name__ == "__main__":
    sys.exit(main())
