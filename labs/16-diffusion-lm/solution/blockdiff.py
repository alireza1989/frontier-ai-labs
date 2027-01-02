"""Fast-dLLM v2's recipe (step 11): turn Qwen2.5-1.5B-Instruct into a block-diffusion model.

The recipe is in the model code NVIDIA published with Fast-dLLM v2 (`modeling.py` in
Efficient-Large-Model/Fast_dLLM_v2_1.5B on the Hugging Face Hub, Apache-2.0). Its
`Fast_dLLM_QwenForCausalLM` is Qwen2.5's architecture with three changes, all in its training
forward pass:

- Block diffusion. The answer is cut into blocks of 32 tokens. In each block a share t of the
  answer tokens is replaced by the mask token, with t drawn per block. The sequence is run as the
  noisy copy followed by the clean copy; a block of the noisy copy sees itself (both ways) and the
  clean copies of the blocks before it (the attention mask `block_diff_mask`).
- Complementary masks. Each sequence is trained twice in the same batch, once with the mask m and
  once with its complement, so every answer token is predicted once.
- Token shift. The loss is Hugging Face's causal loss, so the hidden state at position i - 1
  predicts token i, as in the AR model the weights come from.

So the conversion is: load Qwen2.5-1.5B-Instruct's weights into that class (the layer names are
the same), add the mask token `|<MASK>|` (id 151665, a spare row of Qwen2.5's embedding), and
fine-tune on chat data with each sample padded with mask tokens to a multiple of 32 (Fast-dLLM's
LMFlow code does this with `pad_mask_token`). Decoding is Fast-dLLM's `batch_sample`
(`v2/generation_functions.py` in its GitHub repository): blocks left to right, each block in
sub-blocks of 8, filling every masked position whose probability is above the threshold.

This file loads the models, prepares the data and runs the training loop. Only `pack` and
`encode` are tested on a CPU; the rest needs a CUDA GPU and the tier2-fdv2 environment
(transformers 4.53.1, the version the model code was written for).
"""

from __future__ import annotations

import io
import json
import math
import time
import urllib.request
from collections.abc import Iterable, Iterator
from pathlib import Path

BASE_REPO = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
REF_REPO = "Efficient-Large-Model/Fast_dLLM_v2_1.5B"  # NVIDIA's own conversion, for comparison
REF_REVISION = "25093b6f63300adfd57f72145083c8a528fe4f16"
FASTDLLM_COMMIT = "a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b"  # the commit steps 5 to 7 used

DATA_REPO = "nvidia/Llama-Nemotron-Post-Training-Dataset"  # CC-BY-4.0
DATA_REVISION = "ab2a40d258a6a4d9d4c277d702aeea445081766c"
# (file, share of the training tokens). Only rows with reasoning "off" (no thinking traces).
# math_v1 starts with such rows; chat.jsonl has only such rows.
DATA_FILES = (("SFT/math/math_v1.jsonl", 0.7), ("SFT/chat/chat.jsonl", 0.3))

MASK_ID = 151665
STOP_ID = 151645  # <|im_end|>
BLOCK = 32
SUB_BLOCK = 8
SEQ_LEN = 2048  # the paper's context length
SYSTEM = "You are a helpful assistant."  # the system message Fast-dLLM v2's chat template adds


def messages(user: str, assistant: str | None = None) -> list[dict]:
    """A chat with an explicit system message, so Qwen2.5's template and Fast-dLLM v2's give the
    same text (they differ only in the default system message)."""
    out = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    if assistant is not None:
        out.append({"role": "assistant", "content": assistant})
    return out


def encode(tokenizer, user: str, answer: str) -> tuple[list[int], list[bool]]:
    """Token ids of one training sample and which of them are trained on: the answer and the
    `<|im_end|>\\n` after it, as Fast-dLLM v2's LMFlow template marks them."""
    prompt = tokenizer.apply_chat_template(
        messages(user), add_generation_prompt=True, tokenize=False
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
    return prompt_ids + answer_ids, [False] * len(prompt_ids) + [True] * len(answer_ids)


def pack(
    samples: Iterable[tuple[list[int], list[bool]]],
    seq_len: int,
    block: int | None,
    mask_id: int,
    max_rows: int | None = None,
) -> tuple[list[list[int]], list[list[bool]]]:
    """Concatenate samples and cut them into rows of `seq_len` tokens; the tail that does not fill
    a row is dropped. With `block`, each sample is first padded with `mask_id` to a multiple of
    `block` (pads are not trained on), so no block holds two samples. Stops reading samples once
    it has `max_rows` rows."""
    # BEGIN SOLUTION
    if block is not None and seq_len % block:
        raise ValueError("seq_len must be a multiple of block")
    rows, targets, ids, tgt = [], [], [], []
    for sample_ids, sample_tgt in samples:
        ids += sample_ids
        tgt += sample_tgt
        if block is not None and len(sample_ids) % block:
            pad = block - len(sample_ids) % block
            ids += [mask_id] * pad
            tgt += [False] * pad
        while len(ids) >= seq_len:
            rows.append(ids[:seq_len])
            targets.append(tgt[:seq_len])
            ids, tgt = ids[seq_len:], tgt[seq_len:]
        if max_rows is not None and len(rows) >= max_rows:
            return rows[:max_rows], targets[:max_rows]
    return rows, targets
    # END SOLUTION


def stream_rows(file: str) -> Iterator[dict]:
    """Rows of one of the dataset's JSONL files with reasoning "off", read over HTTP from the
    start of the file (the files are 0.3 to 41 GB; only the first part is read)."""
    from huggingface_hub import hf_hub_url

    url = hf_hub_url(DATA_REPO, file, repo_type="dataset", revision=DATA_REVISION)
    with urllib.request.urlopen(url, timeout=120) as r:
        for line in io.TextIOWrapper(r, encoding="utf-8"):
            row = json.loads(line)
            if row.get("reasoning") == "off" and len(row["input"]) == 1:
                yield row


def build_data(tokenizer, tokens: int, out: Path, block: int | None) -> dict:
    """Tokenize and pack about `tokens` tokens (whole rows of SEQ_LEN) into `out` (.npz), from
    DATA_FILES in their shares. Returns counts for the result file."""
    import numpy as np

    rows, targets, counts = [], [], {}
    for file, share in DATA_FILES:
        want = int(tokens * share) // SEQ_LEN
        read = [0]

        def samples(file=file, read=read):
            for row in stream_rows(file):
                read[0] += 1
                yield encode(tokenizer, row["input"][0]["content"], row["output"])

        r, t = pack(samples(), SEQ_LEN, block, MASK_ID, max_rows=want)
        if len(r) < want:
            raise RuntimeError(f"{file}: only {len(r)} rows, wanted {want}")
        rows += r
        targets += t
        counts[file] = {"samples_read": read[0], "rows": len(r)}
    ids = np.array(rows, dtype=np.int32)
    tgt = np.array(targets, dtype=bool)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, ids=ids, targets=tgt)
    return {
        "files": counts,
        "rows": len(rows),
        "tokens": int(ids.size),
        "trained_tokens": int(tgt.sum()),
        "mask_pad_tokens": int((ids == MASK_ID).sum()),
        "seq_len": SEQ_LEN,
        "block": block,
    }


# --- models (CUDA, tier2-fdv2 environment) ---------------------------------------------------


def tokenizer():
    """Fast-dLLM v2's tokenizer: Qwen2.5's with `|<MASK>|` added (id 151665)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(REF_REPO, revision=REF_REVISION)
    assert tok.convert_tokens_to_ids("|<MASK>|") == MASK_ID
    return tok


def load_bd(weights: Path | None, device: str = "cuda"):
    """A block-diffusion model in bfloat16: NVIDIA's Fast_dLLM_v2_1.5B, or with `weights` (a
    safetensors file saved by `train`) the same class holding those weights."""
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        REF_REPO, revision=REF_REVISION, trust_remote_code=True, torch_dtype=torch.bfloat16
    )
    if weights is not None:
        from safetensors.torch import load_model

        load_model(model, str(weights))
    return model.to(device)


def converted(device: str = "cuda"):
    """Qwen2.5-1.5B-Instruct's weights in Fast-dLLM v2's class: the recipe's starting point.
    Every parameter name matches; strict loading checks it."""
    import torch
    from transformers import AutoModelForCausalLM

    qwen = AutoModelForCausalLM.from_pretrained(
        BASE_REPO, revision=BASE_REVISION, torch_dtype=torch.bfloat16
    )
    model = load_bd(None, device="cpu")
    missing, unexpected = model.load_state_dict(qwen.state_dict(), strict=False)
    missing = [k for k in missing if k != "lm_head.weight"]  # tied to the embedding in both
    if missing or unexpected:
        raise RuntimeError(f"weights do not match: missing {missing}, unexpected {unexpected}")
    model.tie_weights()
    return model.to(device)


def load_ar(weights: Path | None, device: str = "cuda"):
    """Qwen2.5-1.5B-Instruct in bfloat16, or with `weights` the AR model fine-tuned by `train`."""
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        BASE_REPO, revision=BASE_REVISION, torch_dtype=torch.bfloat16
    )
    if weights is not None:
        from safetensors.torch import load_model

        load_model(model, str(weights))
    return model.to(device)


def train(
    model,
    data: Path,
    out: Path,
    *,
    batch: int,
    lr: float,
    warmup_share: float,
    save_at: list[int],
    resume_every: int,
    log,
    device: str = "cuda",
) -> dict:
    """Full fine-tuning with bf16 weights and fp32 master weights for AdamW. The gradients of
    the `batch` micro-batches accumulate in bf16 in each parameter's `.grad`; after the last one
    they are cast to fp32, clipped to norm 1.0 and applied to the fp32 copies, which are then
    copied back into the bf16 weights.

    One optimizer step is `batch` rows of SEQ_LEN, one row per forward pass. The learning rate
    warms up linearly over `warmup_share` of the steps, then stays constant. After the steps in
    `save_at`, the bf16 weights go to out/step<N>.safetensors; every `resume_every` steps the
    full state goes to out/resume.pt, and a new call resumes from it. `device="cpu"` is for the
    small smoke test only."""
    import numpy as np
    import torch
    from safetensors.torch import save_model

    arrays = np.load(data)
    ids, targets = arrays["ids"], arrays["targets"]
    steps = len(ids) // batch
    order = np.random.default_rng(0).permutation(len(ids))
    params = [p for p in model.parameters() if p.requires_grad]
    master = [p.detach().float().clone().requires_grad_(True) for p in params]
    cuda = device == "cuda"
    opt = torch.optim.AdamW(master, lr=lr, weight_decay=0.0, fused=cuda)
    warmup = max(1, int(steps * warmup_share))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    out.mkdir(parents=True, exist_ok=True)
    start, seconds = 0, 0.0
    resume = out / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location=device, weights_only=False)
        for m, s in zip(master, state["master"], strict=True):
            m.data.copy_(s)
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start, seconds = state["step"], state["seconds"]
        with torch.no_grad():
            for p, m in zip(params, master, strict=True):
                p.copy_(m)
        del state
        print(f"resumed at step {start}")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    for step in range(start, steps):
        t0 = time.time()
        total = 0.0
        for j in order[step * batch : (step + 1) * batch]:
            x = torch.from_numpy(ids[j : j + 1].astype(np.int64)).to(device)
            labels = torch.where(torch.from_numpy(targets[j : j + 1]).to(device), x, -100)
            loss = model(input_ids=x, labels=labels).loss / batch
            loss.backward()
            total += loss.item()
        for p, m in zip(params, master, strict=True):
            m.grad = p.grad.float()
            p.grad = None
        norm = torch.nn.utils.clip_grad_norm_(master, 1.0).item()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p, m in zip(params, master, strict=True):
                p.copy_(m)
        if cuda:
            torch.cuda.synchronize()
        seconds += time.time() - t0
        done = step + 1
        log(
            {
                "step": done,
                "loss": total,
                "grad_norm": norm,
                "lr": sched.get_last_lr()[0],
                "tokens": done * batch * SEQ_LEN,
                "seconds": seconds,
                "peak_gib": torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0,
            }
        )
        if done in save_at or done == steps:
            save_model(model, str(out / f"step{done}.safetensors"))
        if done % resume_every == 0 and done < steps:
            torch.save(
                {
                    "master": [m.detach() for m in master],
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "step": done,
                    "seconds": seconds,
                },
                resume.with_suffix(".tmp"),
            )
            resume.with_suffix(".tmp").replace(resume)
    model.eval()
    return {"steps": steps, "seconds": seconds, "rows_per_step": batch, "warmup_steps": warmup}


def save_points(steps: int, shares: tuple[float, ...] = (0.125, 0.25, 0.5)) -> list[int]:
    """The optimizer steps after which weights are kept for evaluation (the last is always kept)."""
    return sorted({max(1, math.ceil(steps * s)) for s in shares})
