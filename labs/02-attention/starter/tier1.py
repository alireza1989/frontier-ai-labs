# Same as solution/tier1.py: nothing to write in this file.
"""Settings that Tier 1 (steps 4 to 7) shares.

Tier 1 serves two models with vLLM on one rented H100 and measures them:

- Qwen3-8B, a dense model with standard (GQA) attention in every layer, in BF16.
- Kimi-Linear-48B-A3B, a hybrid: 20 linear-attention (KDA) layers and 7 MLA layers, in FP8.
  Its BF16 weights (98 GB) don't fit on an 80 GB GPU, so it is served from an FP8 copy.

The client side (this package) runs in the lab's main environment and talks to the server over
HTTP with nothing but the standard library. vLLM runs in its own environment, tier1/vllm/,
because it pins its own build of torch (serve.py).

FLAB_SMALL=1 shrinks every step to a dry run of a few minutes per server: one context length
in step 4, short contexts and two items per task in step 6. It uses the same two models, so it
checks that both load, and it writes to outputs/solution-small/, never to results/.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from flab import results_dir

SMALL = os.environ.get("FLAB_SMALL") == "1"
OUT = results_dir(__package__)

# Qwen3-8B handles 32,768 tokens natively; its model card says to turn on YaRN with factor 4
# for 131,072 (https://huggingface.co/Qwen/Qwen3-8B). vLLM 0.36.0 takes it through
# --hf-overrides with `rope_parameters` (docs/features/context_extension.md at v0.36.0; the
# old --rope-scaling flag is gone). rope_theta is repeated because the override replaces the
# whole dict. max_position_embeddings is raised to 131,072 too: for YaRN, vLLM 0.36.0 takes
# the config's max_position_embeddings (40,960 for Qwen3-8B) as already scaled and refuses a
# longer --max-model-len (`_get_and_verify_max_len` in vllm/config/model.py), and its YaRN
# kernel builds its tables from original_max_position_embeddings x factor, not from this field
# (`get_rope` in vllm/model_executor/layers/rotary_embedding/__init__.py). YaRN is on at every
# length, so the model is the same in every run.
QWEN_YARN = {
    "rope_parameters": {
        "rope_type": "yarn",
        "factor": 4.0,
        "original_max_position_embeddings": 32768,
        "rope_theta": 1000000,
    },
    "max_position_embeddings": 131072,
}

KIMI_REPO = "moonshotai/Kimi-Linear-48B-A3B-Instruct"
KIMI_REVISION = "e1df551a447157d4658b573f9a695d57658590e9"  # the commit steps 1 and 2 read


@dataclass(frozen=True)
class Model:
    """One model as Tier 1 serves it.

    `repo` and `revision` are what vLLM loads. `calc_repo` and `calc_revision` are what steps 1
    and 2 read (config and parameter count), so step 5 checks the same calculator.
    """

    key: str  # file names and the name the server answers to
    label: str  # tables and plots
    repo: str
    revision: str
    calc_repo: str
    calc_revision: str
    weight_bytes: int  # bytes per parameter in step 2's weight estimate: 2 BF16, 1 FP8
    args: tuple[str, ...] = ()  # extra `vllm serve` arguments
    step4_kv_dtypes: tuple[str, ...] = ("fp8", "auto")  # KV cache dtypes step 4 serves it with
    chat_kwargs: dict = field(default_factory=dict, hash=False, compare=False)


QWEN = Model(
    key="qwen3-8b",
    label="Qwen3-8B",
    repo="Qwen/Qwen3-8B",
    revision="b968826d9c46dd6066d109eabc6255188de91218",
    calc_repo="Qwen/Qwen3-8B",
    calc_revision="b968826d9c46dd6066d109eabc6255188de91218",
    weight_bytes=2,
    args=("--hf-overrides", json.dumps(QWEN_YARN)),
    # Qwen3 thinks before it answers unless told not to; the recall tests want the answer.
    chat_kwargs={"enable_thinking": False},
)

# Moonshot publishes Kimi-Linear in BF16 only. This FP8 copy is by Red Hat's Neural Magic team
# (llm-compressor, recipe.yaml in the repo): per-channel FP8 weights and per-token FP8
# activations for every linear layer except lm_head (the MoE router, the norms and the
# convolutions stay BF16), 49.97 GB on disk, against step 2's estimate of 49.1 GB. Its own
# tokenization_kimi.py imports `bytes_to_unicode` from a module that transformers 5 no longer
# has, so the tokenizer comes from Moonshot's repo at the commit that fixed that import
# ("Fix deprecated import for Transformers v5 compatibility"); tiktoken.model and
# chat_template.jinja are the same file in both repos. The tokenizer is custom Python
# (auto_map in tokenizer_config.json), so vLLM needs --trust-remote-code. vLLM reads the
# model's config with its own KimiLinearConfig, not the repo's Python. See NOTES.md.
KIMI = Model(
    key="kimi-linear",
    label="Kimi-Linear-48B-A3B (FP8)",
    repo="nm-testing/Kimi-Linear-48B-A3B-Instruct-FP8-DYNAMIC",
    revision="c3a71758d772dc8ff6c207a034a722cb8decff77",
    calc_repo=KIMI_REPO,
    calc_revision=KIMI_REVISION,
    weight_bytes=1,
    args=("--tokenizer", KIMI_REPO, "--tokenizer-revision", KIMI_REVISION, "--trust-remote-code"),
    # BF16 cache only: on an H100, vLLM 0.36.0 can't run Kimi-Linear with an FP8 KV cache. Its
    # fused MLA prefill asserts that a plain FP8 cache comes with an FP8 prefill query
    # ("Kimi-K3 fp8 KV cache requires an fp8 prefill query", `_forward_prefill_fused` in
    # vllm/models/kimi_k3/nvidia/mla.py), and the query is FP8 only if
    # --attention-config '{"use_prefill_query_quantization": true}' is set *and*
    # `backend_supports_prefill_query_quantization()` (vllm/model_executor/layers/attention/
    # mla_attention.py) says yes, which needs compute capability 10.x (Blackwell) and a
    # FlashInfer, TRT-LLM ragged or TokenSpeed prefill backend. An H100 is 9.0 and used the
    # FLASH_ATTN prefill backend, so the flag the error message suggests would not help. The
    # smoke run of 31 December 2026 hit this assertion. See NOTES.md.
    step4_kv_dtypes=("auto",),
)

MODELS = (QWEN, KIMI)
BY_KEY = {m.key: m for m in MODELS}

# The context lengths the brief asks for: 8k, 32k and 128k, the same for both models.
CONTEXTS = (8192,) if SMALL else (8192, 32768, 131072)

# Both models get the same share of the GPU in every run, so step 5 can compare with the
# calculator at that share. vLLM 0.36.0 defaults to 1.0 with its extensible KV cache
# (vllm/config/cache.py); 0.90 is set so the share is explicit.
GPU_UTIL = 0.90

# Step 4 serves both models with a BF16 KV cache ("auto", the model's own dtype), the one cache
# both can use on an H100, and Qwen3-8B also with an FP8 cache, the cache step 2's headline
# prediction used (Model.step4_kv_dtypes). Step 6 measures recall with a BF16 cache, so an FP8
# cache with no calibrated scales doesn't blur the recall comparison.
STEP6_KV_DTYPE = "auto"


def done(path: Path) -> bool:
    """True when a result file exists, so a rerun after a spot VM was taken back skips it.
    Delete the file to measure again."""
    if path.is_file():
        print(f"  {path} exists, skipping")
        return True
    return False


def load(path: Path) -> dict:
    """The "result" part of a result file."""
    return json.loads(Path(path).read_text())["result"]


def gpu_total_mib() -> int | None:
    """The first GPU's memory as nvidia-smi reports it, in MiB, or None without a GPU."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    values = [int(v) for v in out.split() if v.strip().isdigit()]
    return values[0] if values else None


def length_axis(ax, lengths) -> None:
    """A log-2 x axis with ticks at these context lengths, labelled 1k, 8k, 128k and so on."""
    from matplotlib.ticker import NullLocator

    ax.set_xscale("log", base=2)
    ax.set_xticks(list(lengths), [f"{n // 1024}k" if n >= 1024 else str(n) for n in lengths])
    ax.xaxis.set_minor_locator(NullLocator())


def plain_log_y(ax) -> None:
    """A log y axis labelled with plain numbers (2, 50, 300) rather than powers of ten."""
    from matplotlib.ticker import FuncFormatter

    def minor(v, _):  # label 2, 3 and 5 times a power of ten, so a short range has ticks too
        return f"{v:g}" if f"{v:.0e}"[0] in "235" else ""

    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(minor))
