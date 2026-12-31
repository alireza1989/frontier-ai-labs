"""Tier 1's model plumbing in PyTorch: load Qwen3-0.6B, generate, and get answer log-probs.

Tier 0 did this with MLX (modelio.py). `generate` and `answer_nll` here take the same
arguments and return the same things as modelio's, so the forgetting suite (suite.py) runs
unchanged on either.

Every loss in Tier 1 needs the model's log-probabilities for the tokens of an answer that
follows a prompt. `pack` lays a batch out so that every answer starts in the same column:

    [pad pad p p p p][a a a pad]      prompts padded on the left, answers on the right
    [pad p p p p p p][a a a a  ]

Then one forward pass gives the hidden states for every answer token at once: the one at column
P - 1 + j predicts answer token j, for every row (P is the padded prompt width).

`tiny()` makes a two-layer Qwen3 with random weights and a byte-level tokenizer, so the tests
and `--smoke` runs exercise the same code on a laptop CPU with no download.

torch and transformers are imported inside functions, so the CPU tests can import this file.
"""

from __future__ import annotations

import contextlib
import re
from pathlib import Path

MODEL = "Qwen/Qwen3-0.6B"  # the Tier 0 model, 0.6B parameters, Apache-2.0
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def device():
    """The CUDA device. Tier 1 needs one; --smoke runs use the CPU instead."""
    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            "This step needs an NVIDIA GPU (CUDA). Add --smoke to run the tiny CPU version."
        )
    return torch.device("cuda")


def autocast(dev):
    """bfloat16 autocast on a GPU, nothing on the CPU."""
    import torch

    if dev.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def fetch_model() -> Path:
    """The pinned model's folder in the Hugging Face cache, downloading it (1.2 GB) first."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MODEL, revision=MODEL_REVISION))


def load_tokenizer(model_dir: Path | str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(model_dir))


def load_model(model_dir: Path | str, dev, dtype=None):
    """A causal LM from a folder (the Hub snapshot or a saved checkpoint), on `dev`.

    float32 for training (the optimizer keeps full-precision weights and autocast runs the
    matrix products in bfloat16), bfloat16 for evaluation.
    """
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=dtype or torch.float32)
    return model.to(dev)


# --- A tiny model and tokenizer for tests and --smoke runs --------------------------------


class CharTokenizer:
    """A byte-level tokenizer with Qwen3's chat format: no download, 259 tokens.

    Bytes are tokens 0 to 255; then <|endoftext|> (256, the padding token), <|im_start|>
    (257) and <|im_end|> (258, the end of a reply). It renders chats exactly as Qwen3's
    template does with thinking off, so prompt-building code is the same for both.
    """

    SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    pad_token_id, eos_token_id = 256, 258
    vocab_size = 259

    def __len__(self) -> int:
        return self.vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = []
        for piece in re.split("(" + "|".join(map(re.escape, self.SPECIALS)) + ")", text):
            if piece in self.SPECIALS:
                ids.append(256 + self.SPECIALS.index(piece))
            else:
                ids += list(piece.encode())
        return ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        out, buf = [], []
        for i in ids:
            i = int(i)
            if i < 256:
                buf.append(i)
                continue
            out.append(bytes(buf).decode(errors="replace"))
            buf = []
            if not skip_special_tokens:
                out.append(self.SPECIALS[i - 256])
        out.append(bytes(buf).decode(errors="replace"))
        return "".join(out)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            text += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return text


def tiny(folder: Path, seed: int = 0) -> Path:
    """Save a two-layer Qwen3 with random weights in `folder` (once) and return the folder."""
    if (folder / "config.json").exists():
        return folder
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    tok = CharTokenizer()
    config = Qwen3Config(
        vocab_size=tok.vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=4096,
        tie_word_embeddings=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    torch.manual_seed(seed)
    Qwen3ForCausalLM(config).save_pretrained(folder)
    return folder


# --- Generation ----------------------------------------------------------------------------


def stop_ids(tokenizer) -> list[int]:
    """Token ids that end a reply: <|im_end|> and <|endoftext|> for Qwen3."""
    return sorted({tokenizer.eos_token_id, tokenizer.pad_token_id})


def left_pad(rows: list[list[int]], pad_id: int, dev):
    """Input ids and attention mask with every row padded on the left to the same width."""
    import torch

    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, r in enumerate(rows):
        ids[i, width - len(r) :] = torch.tensor(r)
        mask[i, width - len(r) :] = 1
    return ids.to(dev), mask.to(dev)


def cut_at_stop(ids: list[int], stops: list[int]) -> list[int]:
    """A generated reply up to and including its first stop token."""
    for j, t in enumerate(ids):
        if t in stops:
            return ids[: j + 1]
    return ids


def generate_ids(
    model, tokenizer, prompts: list[list[int]], max_tokens: int, sample: bool = False
) -> list[list[int]]:
    """Reply token ids for prompt token ids, greedy or sampled at temperature 1.

    Sampling uses the model's full distribution (no top-k or top-p), because self-distillation
    needs samples from the student as it is. Each reply keeps its stop token, if it reached
    one. Seed torch before calling for reproducible samples.
    """
    import torch
    from transformers import GenerationConfig

    dev = next(model.parameters()).device
    ids, mask = left_pad(prompts, tokenizer.pad_token_id, dev)
    if sample:
        cfg = GenerationConfig(
            do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=max_tokens
        )
    else:
        cfg = GenerationConfig(do_sample=False, max_new_tokens=max_tokens)
    cfg.eos_token_id, cfg.pad_token_id = stop_ids(tokenizer), tokenizer.pad_token_id
    was_training = model.training
    model.eval()
    with torch.no_grad(), autocast(dev):
        out = model.generate(input_ids=ids, attention_mask=mask, generation_config=cfg)
    model.train(was_training)
    stops = stop_ids(tokenizer)
    return [cut_at_stop(row.tolist(), stops) for row in out[:, ids.shape[1] :]]


def generate(model, tokenizer, prompts: list[str], max_tokens: int, batch: int = 64) -> list[str]:
    """Greedy replies to `prompts` (already rendered with modelio.chat_prompt), in batches.
    The same contract as modelio.generate, so suite.py can use either."""
    out = []
    for i in range(0, len(prompts), batch):
        chunk = [tokenizer.encode(p, add_special_tokens=False) for p in prompts[i : i + batch]]
        for r in generate_ids(model, tokenizer, chunk, max_tokens):
            out.append(tokenizer.decode(r, skip_special_tokens=True))
    return out


# --- Answer log-probabilities --------------------------------------------------------------


def pack(prompts: list[list[int]], answers: list[list[int]], pad_id: int, dev):
    """Lay out a batch as described in the module docstring.

    Returns (ids, mask, answer_mask, P): ids and mask are (batch, P + A), answer_mask is
    (batch, A) with a 1 for every real answer token, and P is the padded prompt width.
    """
    import torch

    p_width, a_width = max(len(p) for p in prompts), max(len(a) for a in answers)
    ids = torch.full((len(prompts), p_width + a_width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    answer_mask = torch.zeros((len(prompts), a_width))
    for i, (p, a) in enumerate(zip(prompts, answers, strict=True)):
        ids[i, p_width - len(p) : p_width] = torch.tensor(p)
        ids[i, p_width : p_width + len(a)] = torch.tensor(a)
        mask[i, p_width - len(p) : p_width + len(a)] = 1
        answer_mask[i, : len(a)] = 1
    return ids.to(dev), mask.to(dev), answer_mask.to(dev), p_width


def answer_hidden(model, prompts: list[list[int]], answers: list[list[int]], pad_id: int):
    """The last hidden state at every answer position, before the output layer.

    Returns (hidden, answer_mask): hidden is (batch, A, d_model), where hidden[i, j] is what the
    model computes just before answer token j of row i (given the prompt and answer tokens 0 to
    j - 1); `model.get_output_embeddings()` turns it into next-token logits. Working from hidden
    states lets the losses compute logits a few positions at a time: logits for a whole batch
    over Qwen3's 151,936-token vocabulary take more than a gigabyte in float32.
    """
    # BEGIN SOLUTION
    dev = next(model.parameters()).device
    ids, mask, answer_mask, p_width = pack(prompts, answers, pad_id, dev)
    a_width = answer_mask.shape[1]
    # Positions count real tokens only, so left padding does not shift them.
    positions = (mask.cumsum(-1) - 1).clamp(min=0)
    with autocast(dev):
        hidden = model.get_decoder()(
            input_ids=ids, attention_mask=mask, position_ids=positions
        ).last_hidden_state
    # Column P - 1 + j predicts answer token j.
    return hidden[:, p_width - 1 : p_width - 1 + a_width], answer_mask
    # END SOLUTION


def answer_logprobs(model, prompts: list[list[int]], answers: list[list[int]], pad_id: int):
    """Log-probabilities over the whole vocabulary at every answer position.

    Returns (logp, answer_mask): logp is (batch, A, vocab) in float32, where logp[i, j] is the
    model's next-token distribution just before answer token j of row i, given the prompt and
    answer tokens 0 to j - 1. Gradients flow through it unless called under torch.no_grad().
    This holds the whole (batch, A, vocab) tensor; the KL losses use `answer_hidden` instead.
    """
    import torch

    hidden, answer_mask = answer_hidden(model, prompts, answers, pad_id)
    with autocast(hidden.device):
        logits = model.get_output_embeddings()(hidden)
    return torch.log_softmax(logits.float(), dim=-1), answer_mask


def answer_nll(model, tokenizer, pairs: list[tuple[str, str]], batch: int = 32):
    """Total negative log-likelihood (nats) and number of tokens of each answer given its
    prompt, summed over `pairs` of (prompt text, answer text), teacher-forced. The same
    contract as modelio.answer_nll."""
    import torch

    total, count = 0.0, 0
    for i in range(0, len(pairs), batch):
        chunk = pairs[i : i + batch]
        prompts = [tokenizer.encode(p, add_special_tokens=False) for p, _ in chunk]
        answers = [tokenizer.encode(a, add_special_tokens=False) for _, a in chunk]
        with torch.no_grad():
            logp, amask = answer_logprobs(model, prompts, answers, tokenizer.pad_token_id)
        width = amask.shape[1]
        targets = torch.tensor(
            [a + [0] * (width - len(a)) for a in answers], device=logp.device
        ).unsqueeze(-1)
        picked = logp.gather(-1, targets).squeeze(-1)
        total += -float((picked * amask).sum())
        count += int(amask.sum())
    return total, count
