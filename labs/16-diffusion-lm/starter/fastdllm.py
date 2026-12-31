# Same as solution/fastdllm.py: nothing to write in this file.
"""LLaDA-8B-Instruct and Dream-7B with Fast-dLLM's model code, and a batch of GSM8K answers.

These run in the Tier 1 environment (`tier1/`: torch, transformers 4.49.0, which is the version
Fast-dLLM v1 pins). torch and transformers are imported inside the functions, so the lab's CPU
tests can import this file.

Fast-dLLM (https://github.com/NVlabs/Fast-dLLM) is not a package: it is research code that you
clone and run from its folder. `fetch()` downloads the repository at a pinned commit from GitHub
into outputs/ (about 1 MB unpacked for v1/, which is all this lab uses) and nothing from it is
committed here. Its LLaDA and Dream model files are the models with the KV cache Fast-dLLM adds
(the Hub's own model code has none); both are loaded as packages under their own names, since
both folders are called `model`.

One change is made to Fast-dLLM's LLaDA code, at run time: its attention never takes a mask, so
padded prompts in a batch would attend to the padding. `_patch_llada_attention` passes a key mask
through. Fast-dLLM's Dream attention already takes one.

The model weights download from the Hugging Face Hub at pinned revisions (about 16 GB each, no
login needed). `load(name, tiny=True)` instead builds a small model with random weights and the
real tokenizer, for `./run.sh smoke` on a CPU.
"""

from __future__ import annotations

import importlib.util
import io
import os
import sys
import tarfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from . import decode, gsm8k

# The result writer runs nvidia-smi and git in subprocesses after the tokenizers have run.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

FASTDLLM_REPO = "NVlabs/Fast-dLLM"
FASTDLLM_COMMIT = "a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b"  # main on 30 May 2026
FASTDLLM_DIR = Path("outputs") / "Fast-dLLM"

MODELS = {
    "llada": {
        "repo": "GSAI-ML/LLaDA-8B-Instruct",
        "revision": "08b83a6feb34df1a6011b80c3c00c7563e963b07",
        "mask_id": 126336,
        "stops": ["<|eot_id|>", "<|endoftext|>"],
    },
    "dream": {
        "repo": "Dream-org/Dream-v0-Instruct-7B",
        "revision": "05334cb9faaf763692dcf9d8737c642be2b2a6ae",
        "mask_id": 151666,
        "stops": ["<|im_end|>", "<|endoftext|>"],
    },
}


def fetch() -> Path:
    """Fast-dLLM's v1/ folder at the pinned commit, downloaded once. Returns its path."""
    root = FASTDLLM_DIR / FASTDLLM_COMMIT[:12]
    v1 = root / "v1"
    if (v1 / "llada" / "model" / "modeling_llada.py").exists():
        return v1
    url = f"https://codeload.github.com/{FASTDLLM_REPO}/tar.gz/{FASTDLLM_COMMIT}"
    print(f"downloading Fast-dLLM at {FASTDLLM_COMMIT[:12]} from GitHub")
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    prefix = f"Fast-dLLM-{FASTDLLM_COMMIT}/"
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        members = []
        for m in tar.getmembers():
            if m.name.startswith(prefix + "v1/") or m.name == prefix + "LICENSE":
                m.name = m.name[len(prefix) :]
                members.append(m)
        root.mkdir(parents=True, exist_ok=True)
        tar.extractall(root, members=members, filter="data")
    return v1


def _load_package(name: str, folder: Path):
    """Import `folder` (a package with relative imports) under the module name `name`."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, folder / "__init__.py", submodule_search_locations=[str(folder)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def llada_modules():
    v1 = fetch()
    _load_package("fastdllm_llada", v1 / "llada" / "model")
    import fastdllm_llada.configuration_llada as config
    import fastdllm_llada.modeling_llada as modeling

    _patch_llada_attention(modeling)
    return config, modeling


def dream_modules():
    v1 = fetch()
    _load_package("fastdllm_dream", v1 / "dream" / "model")
    import fastdllm_dream.configuration_dream as config
    import fastdllm_dream.modeling_dream as modeling
    import fastdllm_dream.tokenization_dream as tokenization

    return config, modeling, tokenization


def _patch_llada_attention(modeling) -> None:
    """Let Fast-dLLM's LLaDA attention use a key mask (B, 1, 1, L), read from the block's
    `key_mask` attribute. Its `attention()` always passes attn_mask=None."""
    cls = modeling.LLaDABlock
    if getattr(cls, "_key_mask_patch", False):
        return
    original = cls._scaled_dot_product_attention

    def sdpa(self, q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False):
        mask = getattr(self, "key_mask", None) if attn_mask is None else attn_mask
        return original(self, q, k, v, attn_mask=mask, dropout_p=dropout_p, is_causal=is_causal)

    cls._scaled_dot_product_attention = sdpa
    cls._key_mask_patch = True


class LLaDA:
    """decode.FastDllmModel for Fast-dLLM's LLaDAModelLM."""

    shift = False
    first_token_only = False

    def __init__(self, model, tokenizer, mask_id: int, stop_ids: list[int]):
        import torch

        self.model, self.tokenizer = model, tokenizer
        self.mask_id, self.pad_id, self.stop_ids = mask_id, tokenizer.pad_token_id, stop_ids
        self.device = next(model.parameters()).device
        self.conf_dtype = torch.float64  # Fast-dLLM's get_transfer_index
        self.blocks = list(model.model.transformer.blocks)

    def set_key_mask(self, key_mask) -> None:
        mask = None if key_mask is None else key_mask[:, None, None, :]
        for block in self.blocks:
            block.key_mask = mask

    def run(self, x, past=None, replace=None, key_mask=None, use_cache=True):
        self.set_key_mask(key_mask)
        out = self.model(x, past_key_values=past, use_cache=use_cache, replace_position=replace)
        return out.logits, out.past_key_values

    def truncate(self, past, end):
        return [tuple(t[:, :, :end] for t in layer) for layer in past]  # (B, heads, L, dim)

    def replace_mask(self, batch, length, start, end):
        import torch

        # LLaDA's attention writes the cache row by row, so every row needs its positions
        mask = torch.zeros(batch, length, dtype=torch.bool, device=self.device)
        mask[:, start:end] = True
        return mask


class Dream:
    """decode.FastDllmModel for Fast-dLLM's DreamModel."""

    shift = True
    first_token_only = True
    conf_dtype = None  # Fast-dLLM's sample_tokens takes the softmax in the logits' dtype

    def __init__(self, model, tokenizer, mask_id: int, stop_ids: list[int]):
        self.model, self.tokenizer = model, tokenizer
        self.mask_id, self.pad_id, self.stop_ids = mask_id, tokenizer.pad_token_id, stop_ids
        self.device = next(model.parameters()).device

    def run(self, x, past=None, replace=None, key_mask=None, use_cache=True):
        mask = None if key_mask is None else key_mask[:, None, None, :]
        out = self.model(
            x,
            mask,
            None,
            past_key_values=past,
            use_cache=use_cache,
            dual_cache=replace is not None,
            replace_position=replace,
        )
        return out.logits, out.past_key_values

    def truncate(self, past, end):
        return [tuple(t[:, :end] for t in layer) for layer in past]  # (B, L, kv dim)

    def replace_mask(self, batch, length, start, end):
        import torch

        # Dream's attention takes the column indices of every True in this mask together, so
        # one row: with more, it would write each row's positions several times over.
        mask = torch.zeros(1, length, dtype=torch.bool, device=self.device)
        mask[:, start:end] = True
        return mask


def _tiny_overrides(name: str) -> dict:
    if name == "llada":
        return {"d_model": 64, "n_heads": 4, "n_kv_heads": 4, "n_layers": 2, "mlp_hidden_size": 128}
    return {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
    }


def _randomise(model, seed: int = 0) -> None:
    """Fill every weight matrix from one seeded normal distribution (1-D weights, the norms', are
    set to 1). The output
    layer gets large weights, so that some of the tiny model's predictions are confident enough
    to pass a threshold and parallel decoding fills several tokens in a pass."""
    import torch

    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 1:
                p.fill_(1.0)
                continue
            output = name.startswith("lm_head") or name.endswith("transformer.ff_out.weight")
            std = (10.0 if output else 1.0) / p.shape[-1] ** 0.5
            p.copy_(torch.randn(p.shape, generator=g) * std)


def load(name: str, device: str = "cuda", tiny: bool = False):
    """The model wrapped for decode.generate: Fast-dLLM's model class with the pinned weights
    in bfloat16 on `device`, or with `tiny`, a 2-layer float32 model with random weights."""
    import torch

    spec = MODELS[name]
    repo, rev = spec["repo"], spec["revision"]
    if name == "llada":
        config_mod, modeling = llada_modules()
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(repo, revision=rev)
        if tiny:
            config = config_mod.LLaDAConfig.from_pretrained(repo, revision=rev)
            for k, v in _tiny_overrides(name).items():
                setattr(config, k, v)
            config.init_device = "cpu"
            model = modeling.LLaDAModelLM(config)
        else:
            model = modeling.LLaDAModelLM.from_pretrained(
                repo, revision=rev, torch_dtype=torch.bfloat16
            )
        wrapper = LLaDA
    else:
        config_mod, modeling, tokenization = dream_modules()
        tokenizer = tokenization.DreamTokenizer.from_pretrained(repo, revision=rev)
        if tiny:
            config = config_mod.DreamConfig.from_pretrained(repo, revision=rev)
            for k, v in _tiny_overrides(name).items():
                setattr(config, k, v)
            config._attn_implementation = "sdpa"
            model = modeling.DreamModel(config)
        else:
            model = modeling.DreamModel.from_pretrained(
                repo, revision=rev, torch_dtype=torch.bfloat16
            )
        wrapper = Dream
    if tiny:
        _randomise(model)
    model = model.to(device).eval()
    stop_ids = [tokenizer.convert_tokens_to_ids(t) for t in spec["stops"]]
    if any(i is None or i == tokenizer.unk_token_id for i in stop_ids):
        raise RuntimeError(f"{name}: a stop token is missing from the tokenizer: {spec['stops']}")
    return wrapper(model, tokenizer, spec["mask_id"], stop_ids)


def encode(wrapper, question: str) -> list[int]:
    """The prompt's token ids: the model's chat template around gsm8k.prompt(question), as text,
    then tokenised, the way Fast-dLLM's evaluation code does it."""
    tok = wrapper.tokenizer
    messages = [{"role": "user", "content": gsm8k.prompt(question)}]
    text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return tok(text)["input_ids"]


def _sync(device) -> None:
    import torch

    if getattr(device, "type", str(device)) == "cuda":
        torch.cuda.synchronize()


@dataclass
class Wave:
    """One batch: how many prompts, the seconds from prompt text to answer text, the tokens
    generated (summed over the batch) and the forward passes."""

    size: int
    seconds: float
    tokens: int
    passes: int


def answer(wrapper, problems: list[dict], settings: decode.Settings, batch_size: int):
    """Answer `problems` in batches of `batch_size`, in order. Returns one record per problem
    and one Wave per batch. The clock runs from the prompt text to the answer text, with the GPU
    synchronised at both ends, so tokenising and decoding are inside it (as they are for the
    vLLM server)."""
    records, waves = [], []
    for i in range(0, len(problems), batch_size):
        part = problems[i : i + batch_size]
        _sync(wrapper.device)
        t0 = time.perf_counter()
        ids = [encode(wrapper, p["question"]) for p in part]
        out = decode.generate(wrapper, ids, settings)
        texts, counts = [], []
        for tokens in out["tokens"]:
            kept, n, stopped = decode.cut_at_stop(tokens, wrapper.stop_ids)
            texts.append((wrapper.tokenizer.decode(kept, skip_special_tokens=True), stopped))
            counts.append(n)
        _sync(wrapper.device)
        seconds = time.perf_counter() - t0
        waves.append(Wave(len(part), seconds, sum(counts), out["passes"]))
        for p, (text, stopped), n, prompt_ids in zip(part, texts, counts, ids, strict=True):
            records.append(
                {
                    "id": p["id"],
                    "reply": text,
                    "answer": gsm8k.extract_answer(text),
                    "gold": p["gold"],
                    "correct": gsm8k.is_correct(text, p["gold"]),
                    "tokens": n,
                    "stopped": stopped,
                    "prompt_tokens": len(prompt_ids),
                }
            )
    return records, waves


def warm_up(wrapper, problems: list[dict], settings: decode.Settings, batch_size: int) -> None:
    """One untimed batch, so CUDA's one-time start-up costs are not in the first timing."""
    answer(wrapper, problems[:batch_size], settings, batch_size)


def upstream_llada(wrapper, prompt_ids: list[int], settings: decode.Settings) -> list[int]:
    """The same prompt through Fast-dLLM's own LLaDA functions (v1/llada/generate.py), for
    comparison: `generate` without a cache, `generate_with_prefix_cache` or
    `generate_with_dual_cache`. Returns the answer's token ids (gen_length of them)."""
    import torch

    v1 = fetch()
    sys.path.insert(0, str(v1 / "llada"))  # generate.py imports `model.modeling_llada`
    try:
        spec = importlib.util.spec_from_file_location(
            "fastdllm_llada_generate", v1 / "llada" / "generate.py"
        )
        gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gen)
    finally:
        sys.path.remove(str(v1 / "llada"))
    fn = {
        "none": gen.generate,
        "prefix": gen.generate_with_prefix_cache,
        "dual": gen.generate_with_dual_cache,
    }[settings.cache]
    wrapper.set_key_mask(None)
    x = torch.tensor([prompt_ids], device=wrapper.device)
    out, _ = fn(
        wrapper.model,
        x,
        steps=settings.steps or settings.gen_length,
        gen_length=settings.gen_length,
        block_length=settings.block_length,
        temperature=0.0,
        remasking="low_confidence",
        mask_id=wrapper.mask_id,
        threshold=settings.threshold,
    )
    return out[0, len(prompt_ids) :].tolist()


def upstream_dream(wrapper, prompt_ids: list[int], settings: decode.Settings) -> list[int]:
    """The same prompt through Fast-dLLM's own Dream sampler (generation_utils_block.py), with
    its confidence-threshold rule and the prefix or dual cache, as its demo binds it."""
    import types

    import torch

    if settings.threshold is None or settings.cache == "none":
        raise ValueError("Fast-dLLM's Dream block sampler needs a threshold and a cache")
    fetch()
    import fastdllm_dream.generation_utils_block as block_utils

    m = wrapper.model
    m.diffusion_generate = types.MethodType(block_utils.DreamGenerationMixin.diffusion_generate, m)
    m._sample = types.MethodType(block_utils.DreamGenerationMixin._sample, m)
    x = torch.tensor([prompt_ids], device=wrapper.device)
    out = m.diffusion_generate(
        x,
        attention_mask=None,
        max_new_tokens=settings.gen_length,
        steps=settings.gen_length,
        temperature=0.0,
        top_p=None,
        top_k=None,
        alg="confidence_threshold",
        threshold=settings.threshold,
        block_length=settings.block_length,
        dual_cache=settings.cache == "dual",
        mask_token_id=wrapper.mask_id,
        return_dict_in_generate=True,
    )
    return out.sequences[0, len(prompt_ids) :].tolist()
