"""What steps 6 to 8 share: Gemma 3 4B, reading its residual stream, and steering it.

These steps run in the Tier 1 environment (`tier1/`), on an NVIDIA GPU. Everything here imports
with the lab's main environment too, so the CPU tests can run it on a tiny random Gemma 3.

Layers are counted the way Gemma Scope 2 counts them: "layer 17" is the output of decoder block
17 (0-based), which the SAE configs call `model.layers.17.output`. In Hugging Face's
`output_hidden_states` that is index 18, because index 0 there is the embeddings.

google/gemma-3-4b-it is gated: accept Google's licence on its Hugging Face page, then make a token
available on the machine (`hf auth login`, or HF_TOKEN in the environment).
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

GEMMA_ID = "google/gemma-3-4b-it"
# The commit of google/gemma-3-4b-it on the Hub that these steps pin.
GEMMA_REVISION = "093f9f388b31de276ce2de164bdc2081324b9767"


def pick_device(name: str | None = None) -> str:
    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_gemma(device: str, dtype: torch.dtype = torch.bfloat16):
    """The tokenizer and the model, in bf16, in eval mode with gradients off.

    transformers 5.27.1 loads this checkpoint as Gemma3ForConditionalGeneration (text and
    vision); the steps only use its text half.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(GEMMA_ID, revision=GEMMA_REVISION)
    model = AutoModelForCausalLM.from_pretrained(GEMMA_ID, revision=GEMMA_REVISION, dtype=dtype)
    model = model.to(device).eval().requires_grad_(False)
    return tok, model


def decoder_layers(model) -> torch.nn.ModuleList:
    """The decoder blocks of the language model, for Gemma3ForConditionalGeneration (the
    4B checkpoint), Gemma3ForCausalLM (text-only, used by the tests) and a peft wrapper."""
    found = {name: m for name, m in model.named_modules() if name.endswith("layers")}
    for suffix in ("language_model.layers", "model.layers"):
        for name, module in found.items():
            if name.endswith(suffix):
                return module
    raise ValueError(f"no decoder layers found among {sorted(found)}")


def chat_prompt(tok, user: str) -> str:
    """One user turn in Gemma's chat format, ending where the model's answer starts.

    The template starts with <bos>, so tokenize the result with add_special_tokens=False.
    """
    return tok.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True
    )


def token_ids(tok, texts: list[str], chat: bool) -> list[list[int]]:
    """Token ids for each text, each starting with exactly one <bos>.

    With chat=True each text becomes one user turn (the template adds <bos>); with chat=False
    it is plain text and the tokenizer adds <bos>.
    """
    if chat:
        texts = [chat_prompt(tok, t) for t in texts]
        return [tok(t, add_special_tokens=False).input_ids for t in texts]
    return [tok(t).input_ids for t in texts]


@torch.no_grad()
def residuals(
    model, ids: list[list[int]], layers: list[int], batch_size: int = 8, pad_id: int = 0
) -> list[torch.Tensor]:
    """The residual stream after each of `layers` for every text, at every token.

    Returns one float32 tensor per text, on the CPU, of shape (len(layers), n_tokens, d_model).
    Texts are right-padded in batches and the padding is cut off again, so each tensor has
    exactly the text's own tokens. Hooks on the blocks collect the outputs, so nothing else
    is kept in memory.
    """
    blocks = decoder_layers(model)
    seen: dict[int, torch.Tensor] = {}
    handles = []
    for layer in layers:

        def hook(module, args, output, layer=layer):
            seen[layer] = output[0] if isinstance(output, tuple) else output

        handles.append(blocks[layer].register_forward_hook(hook))
    device = next(model.parameters()).device
    out: list[torch.Tensor] = []
    try:
        for start in range(0, len(ids), batch_size):
            batch = ids[start : start + batch_size]
            width = max(len(x) for x in batch)
            input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for i, x in enumerate(batch):
                input_ids[i, : len(x)] = torch.tensor(x)
                mask[i, : len(x)] = 1
            model(input_ids=input_ids.to(device), attention_mask=mask.to(device), use_cache=False)
            stacked = torch.stack([seen[layer] for layer in layers], dim=1).float().cpu()
            for i, x in enumerate(batch):
                out.append(stacked[i, :, : len(x)].clone())
            seen.clear()
    finally:
        for h in handles:
            h.remove()
    return out


@contextmanager
def steered(model, layer: int, vector: torch.Tensor):
    """While active, add `vector` to the output of decoder block `layer` at every position.

    The weights are untouched; leaving the block removes the hook.
    """
    # BEGIN SOLUTION
    device = next(model.parameters()).device

    def hook(module, args, output):
        if isinstance(output, tuple):
            return (output[0] + vector.to(device, output[0].dtype), *output[1:])
        return output + vector.to(device, output.dtype)

    handle = decoder_layers(model)[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
    # END SOLUTION


@torch.no_grad()
def generate(tok, model, prompts: list[str], max_new_tokens: int, batch_size: int = 8):
    """Greedy answers to each prompt, as one user turn each. Returns the answer texts."""
    device = next(model.parameters()).device
    texts = []
    old_side = tok.padding_side
    tok.padding_side = "left"  # so every prompt ends at the last position
    try:
        for i in range(0, len(prompts), batch_size):
            chunk = [chat_prompt(tok, p) for p in prompts[i : i + batch_size]]
            batch = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
            batch = batch.to(device)
            out = model.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tok.pad_token_id,
            )[:, batch["input_ids"].shape[1] :]
            texts += tok.batch_decode(out, skip_special_tokens=True)
    finally:
        tok.padding_side = old_side
    return texts


def free_memory() -> None:
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()
