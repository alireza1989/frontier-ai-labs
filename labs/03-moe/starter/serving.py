# Starter version of solution/serving.py: write the parts marked TODO.
# (Made from the solution by scripts/make_starter.py.)
"""Tier 1, steps 4 and 5: the three models served with vLLM, their shapes, the GPU's peaks,
and the arithmetic of throughput, cost and the roofline.

The models, all from Qwen and all in FP8 (Qwen's own block-quantized checkpoints, 128 x 128
weights per scale):

- moe: Qwen3-30B-A3B, the MoE of the brief. 48 layers, each with 128 experts of which 8 run
  for each token. 30.5B parameters in all, about 3.3B used per token.
- dense-active: Qwen3-4B, a dense model with about the parameters the MoE uses per token.
- dense-total: Qwen3-32B, a dense model with about the MoE's total parameters.

Why FP8 and not bfloat16: on one 80 GB GPU, Qwen3-32B's bfloat16 weights (61.0 GiB) leave at
most 18.6 GiB for activations, CUDA graphs and the KV cache, and 256 sequences of step 4's
longest requests need 18 GiB of KV cache alone. In FP8 every model fits with room to spare,
and all three read one byte per matmul weight, so the comparison is between model shapes, not
formats. NOTES.md has the numbers.

vLLM is imported inside functions, so this module imports on a laptop for the tests and for
`--plan`. vLLM's API was read in its source at v0.36.0, the pinned version:
https://github.com/vllm-project/vllm/tree/v0.36.0 (vllm/entrypoints/llm.py for LLM, generate
and start_profile; vllm/sampling_params.py for ignore_eos and detokenize; vllm/inputs/llm.py
for TokensPrompt; vllm/v1/engine/core_client.py for num_gpu_blocks on the front end).
"""

from __future__ import annotations

import math
import os
import random
import shutil
import statistics
import time
from dataclasses import dataclass

SMALL = os.environ.get("FLAB_SMALL") == "1"

# Each request: a prompt of random token ids, then exactly this many generated tokens
# (ignore_eos). Two output lengths, so the decode step can be measured apart from prefill:
# step time = (time at the long length - time at the short one) / the difference in tokens.
PROMPT_LEN = 128
OUT_SHORT = 32
OUT_LONG = 160
MAX_MODEL_LEN = 1024  # longer than any request here; a small limit keeps startup quick
TOKEN_RANGE = (100, 150_000)  # ordinary token ids; Qwen3's special tokens start at 151,643

BATCHES = (1, 8) if SMALL else (1, 2, 4, 8, 16, 32, 64, 128, 256)
REPEATS = 1 if SMALL else 3

# The price of the GPU per hour, for the cost per million tokens. The default is Google
# Cloud's spot price for one H100 (a3-highgpu-1g) on 29 December 2026, from gpu/README.md.
# Set FLAB_GPU_PRICE to what you paid.
GPU_PRICE = float(os.environ.get("FLAB_GPU_PRICE", "6.59"))


@dataclass(frozen=True)
class Shape:
    """A Qwen3 decoder's shape, from its config.json. experts = 0 means a dense model."""

    layers: int
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    tied: bool
    intermediate: int = 0  # the dense MLP's width
    experts: int = 0
    top_k: int = 0
    expert_intermediate: int = 0

    @property
    def attn_params(self) -> int:
        """q, k, v and o projections of one layer."""
        q = self.heads * self.head_dim
        kv = self.kv_heads * self.head_dim
        return self.hidden * (q + 2 * kv) + q * self.hidden

    @property
    def expert_params(self) -> int:
        """One expert, or the dense MLP: gate, up and down projections."""
        width = self.expert_intermediate if self.experts else self.intermediate
        return 3 * self.hidden * width

    @property
    def router_params(self) -> int:
        return self.hidden * self.experts

    @property
    def embedding_params(self) -> int:
        return self.vocab * self.hidden

    def total_params(self) -> int:
        """Every parameter, norms included, as the Hub counts them."""
        norms = 2 * self.hidden + 2 * self.head_dim  # two RMSNorms, and q_norm and k_norm
        mlp = self.expert_params * max(self.experts, 1) + self.router_params
        body = self.layers * (self.attn_params + mlp + norms)
        head = 0 if self.tied else self.embedding_params
        return body + self.embedding_params + head + self.hidden

    def kv_bytes_per_token(self, kv_bytes: float = 2) -> float:
        """KV cache per token over all layers (bfloat16 by default)."""
        return self.layers * 2 * self.kv_heads * self.head_dim * kv_bytes

    def decode_bytes(self, batch: int, context: float, weight_bytes: float = 1) -> float:
        """Bytes one decode step reads: every weight it uses once, and each sequence's KV
        cache. The matmul weights are FP8 (weight_bytes), the router and the output head
        bfloat16. For an MoE, the experts read are those at least one of the batch's tokens
        chose, estimated as if every token chose uniformly (expected_experts_hit). The
        embedding rows and the norms are left out: a few kB."""
        if self.experts:
            hit = expected_experts_hit(batch, self.experts, self.top_k)
            mlp = hit * self.expert_params * weight_bytes + self.router_params * 2
        else:
            mlp = self.expert_params * weight_bytes
        layers = self.layers * (self.attn_params * weight_bytes + mlp)
        head = self.embedding_params * 2
        return layers + head + batch * context * self.kv_bytes_per_token()

    def decode_flops(self, batch: int, context: float) -> float:
        """FLOPs of one decode step: 2 per weight a token uses, plus attention's
        4 x heads x head_dim per layer and per token of context (QK^T and the sum of V)."""
        mlp = self.expert_params * max(self.top_k, 1) + self.router_params
        per_token = self.layers * (self.attn_params + mlp) + self.embedding_params
        attention = 4 * self.layers * self.heads * self.head_dim * context
        return batch * (2 * per_token + attention)


# From each model's config.json at the pinned commit.
QWEN3_30B_A3B = Shape(
    layers=48,
    hidden=2048,
    heads=32,
    kv_heads=4,
    head_dim=128,
    vocab=151_936,
    tied=False,
    experts=128,
    top_k=8,
    expert_intermediate=768,
)
QWEN3_4B = Shape(
    layers=36,
    hidden=2560,
    heads=32,
    kv_heads=8,
    head_dim=128,
    vocab=151_936,
    tied=True,
    intermediate=9728,
)
QWEN3_32B = Shape(
    layers=64,
    hidden=5120,
    heads=64,
    kv_heads=8,
    head_dim=128,
    vocab=151_936,
    tied=False,
    intermediate=25_600,
)


@dataclass(frozen=True)
class Model:
    key: str
    repo: str
    revision: str  # the commit I read on 31 December 2026
    shape: Shape
    role: str


MODELS = {
    m.key: m
    for m in (
        Model(
            "moe",
            "Qwen/Qwen3-30B-A3B-FP8",
            "d206ba732169f29bb77fbf80fc2c4b81d4d30782",
            QWEN3_30B_A3B,
            "the MoE",
        ),
        Model(
            "dense-active",
            "Qwen/Qwen3-4B-FP8",
            "96b30dc13593a244a5e59e84687309f53c375cfa",
            QWEN3_4B,
            "dense, about the MoE's active parameters",
        ),
        Model(
            "dense-total",
            "Qwen/Qwen3-32B-FP8",
            "aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df",
            QWEN3_32B,
            "dense, about the MoE's total parameters",
        ),
    )
}


@dataclass(frozen=True)
class GPU:
    """Datasheet peaks of one GPU: dense FLOP/s (no sparsity) and memory bandwidth."""

    name: str
    bandwidth: float  # bytes/s
    bf16_flops: float
    fp8_flops: float | None  # None: no FP8 tensor cores


# H100 SXM: 3.35 TB/s, 989 TFLOP/s BF16 and 1,979 FP8, dense (the datasheet's larger numbers
# are with sparsity). https://www.nvidia.com/en-us/data-center/h100/
# A100 SXM 40 GB: 1,555 GB/s, 312 TFLOP/s BF16, no FP8.
# https://www.nvidia.com/en-us/data-center/a100/
# L4: 300 GB/s, 121 TFLOP/s BF16 and 242.5 FP8, dense. https://www.nvidia.com/en-us/data-center/l4/
GPUS = {
    "H100 80GB HBM3": GPU("H100 SXM 80GB", 3.35e12, 989e12, 1979e12),
    "A100-SXM4-40GB": GPU("A100 SXM 40GB", 1.555e12, 312e12, None),
    "L4": GPU("L4 24GB", 300e9, 121e12, 242.5e12),
}


def gpu_specs(nvidia_name: str) -> GPU | None:
    """The datasheet entry for a GPU, from the name nvidia-smi gives it, or None."""
    for key, gpu in GPUS.items():
        if key in nvidia_name:
            return gpu
    return None


def expected_experts_hit(batch: int, experts: int, top_k: int) -> float:
    """How many of a layer's experts at least one of `batch` tokens chooses, on average,
    if each token chose its top_k experts uniformly at random.

    One token leaves a given expert out with probability 1 - top_k / experts, so all
    `batch` tokens leave it out with that probability to the power `batch`. Real routing
    is skewed (step 2 showed how much), and skew can only lower the count, so this is the
    most experts a step can expect to read.
    """
    raise NotImplementedError("TODO: write expected_experts_hit, see its docstring")


def decode_step_seconds(t_short: float, t_long: float, n_short: int, n_long: int) -> float:
    """The time of one decode step, from the times of the same batch generating n_short and
    n_long tokens. Prefill and the fixed costs of a call are the same in both, so they
    cancel in the difference."""
    raise NotImplementedError("TODO: write decode_step_seconds, see its docstring")


def cost_per_million(tokens_per_second: float, price_per_hour: float = GPU_PRICE) -> float:
    """Dollars per million generated tokens, for a GPU rented at price_per_hour."""
    raise NotImplementedError("TODO: write cost_per_million, see its docstring")


def roofline_seconds(shape: Shape, gpu: GPU, batch: int, context: float) -> dict:
    """The least time a decode step can take: the slower of reading its bytes at the peak
    bandwidth and doing its FLOPs at the peak FP8 rate."""
    flops = shape.decode_flops(batch, context)
    nbytes = shape.decode_bytes(batch, context)
    peak = gpu.fp8_flops or gpu.bf16_flops
    memory_s, compute_s = nbytes / gpu.bandwidth, flops / peak
    return {
        "bytes": nbytes,
        "flops": flops,
        "memory_s": memory_s,
        "compute_s": compute_s,
        "seconds": max(memory_s, compute_s),
        "bound": "memory" if memory_s >= compute_s else "compute",
    }


def crossovers(batches, cost_a, cost_b, a="moe", b="dense") -> list[dict]:
    """Where the cheaper of two models changes along the sweep: one entry per pair of
    neighbouring batch sizes between which the sign of cost_a - cost_b flips."""
    out = []
    for i in range(1, len(batches)):
        before = cost_a[i - 1] - cost_b[i - 1]
        after = cost_a[i] - cost_b[i]
        if before * after < 0:
            out.append(
                {"between": [batches[i - 1], batches[i]], "cheaper_from": a if after < 0 else b}
            )
    return out


def step4_checks(rows: list[dict]) -> dict:
    """The brief's check for step 4, on the rows of the sweep ({model, batch,
    tokens_per_s}): at batch 1 the MoE is faster than the dense model of equal total size,
    and the gap narrows as the batch grows (the ratio of their speeds is smaller at some
    larger batch than at batch 1)."""
    speed = {(r["model"], r["batch"]): r["tokens_per_s"] for r in rows}
    batches = sorted({r["batch"] for r in rows if r["model"] == "moe"})
    ratio = {b: speed[("moe", b)] / speed[("dense-total", b)] for b in batches}
    larger = [b for b in batches if b > 1]
    narrowest = min(larger, key=ratio.get) if larger else None
    return {
        "moe_faster_than_dense_total_at_batch_1": ratio[1] > 1,
        "gap_narrows": narrowest is not None and ratio[narrowest] < ratio[1],
        "speed_ratio_moe_over_dense_total": {str(b): ratio[b] for b in batches},
        "narrowest_at_batch": narrowest,
    }


def find_nvcc(env: dict | None = None) -> str | None:
    """The nvcc that FlashInfer's FP8 block-scale GEMM will run, or None if there is none.

    vLLM 0.36.0 picks that GEMM for the q, k, v and o projections of these FP8 models on an
    H100 (FlashInferFp8DeepGemmDynamicBlockLinearKernel, first in the CUDA list of
    _POSSIBLE_FP8_BLOCK_KERNELS in vllm/model_executor/kernels/linear/__init__.py). For
    batches under 32 rows it runs a kernel that FlashInfer compiles at run time, always with
    nvcc (kJitUseNvcc is hard-coded true in csrc/nv_internal/tensorrt_llm/deep_gemm/
    runtime.cuh, flashinfer-python 0.7.6.post1). That code looks for nvcc in only three places,
    in this order (getNvccCompiler in compiler.cuh): $TRTLLM_DG_NVCC_COMPILER,
    $CUDA_HOME/bin/nvcc, and `nvcc` on PATH. Unlike vLLM's DeepGEMM check and FlashInfer's
    own Python JIT, it does not try /usr/local/cuda, so without CUDA_HOME a toolkit there is
    not found, and the engine dies in its warm-up. That is how the first Tier 1 run failed.
    """
    env = os.environ if env is None else env
    if env.get("TRTLLM_DG_NVCC_COMPILER"):
        candidate = env["TRTLLM_DG_NVCC_COMPILER"]
    elif env.get("CUDA_HOME"):
        candidate = os.path.join(env["CUDA_HOME"], "bin", "nvcc")
    else:
        candidate = "nvcc"
    return shutil.which(candidate, path=env.get("PATH"))


def require_nvcc() -> str:
    """find_nvcc(), or stop at once with what to do, before minutes of loading a model."""
    nvcc = find_nvcc()
    if nvcc is None:
        raise SystemExit(
            "FlashInfer's FP8 GEMM, which vLLM uses for these models, compiles kernels with "
            "nvcc and finds it only through TRTLLM_DG_NVCC_COMPILER, CUDA_HOME or PATH, and "
            "none of them leads to one. run.sh sets CUDA_HOME=/usr/local/cuda when "
            "/usr/local/cuda/bin/nvcc exists; otherwise install the CUDA toolkit and set "
            "CUDA_HOME to it."
        )
    return nvcc


def random_prompts(count: int, seed: int, length: int = PROMPT_LEN) -> list[list[int]]:
    """count prompts of random ordinary token ids. Different seeds give different prompts,
    so no run can reuse another's KV cache (prefix caching is off as well)."""
    rng = random.Random(seed)
    lo, hi = TOKEN_RANGE
    return [[rng.randrange(lo, hi) for _ in range(length)] for _ in range(count)]


def make_llm(model: Model, max_batch: int, **extra):
    """vLLM's offline engine for `model`, set up for the sweep: room for max_batch
    sequences at once, no prefix caching, seed 0. Everything else is vLLM's default."""
    from vllm import LLM

    return LLM(
        model=model.repo,
        revision=model.revision,
        tokenizer_revision=model.revision,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=max_batch,
        enable_prefix_caching=False,
        seed=0,
        **extra,
    )


def kv_cache_tokens(llm) -> int | None:
    """How many tokens of KV cache the engine allocated (num_gpu_blocks x block_size, which
    the engine core reports back to the front end)."""
    try:
        cache = llm.llm_engine.vllm_config.cache_config
        return int(cache.num_gpu_blocks * cache.block_size)
    except (AttributeError, TypeError):
        return None


def timed_generate(llm, prompts: list[list[int]], max_tokens: int) -> float:
    """Seconds to generate exactly max_tokens tokens for every prompt, all at once, greedy.
    detokenize=False: the step measures the GPU, not turning ids back into text."""
    from vllm import SamplingParams, TokensPrompt

    params = SamplingParams(
        temperature=0.0, max_tokens=max_tokens, ignore_eos=True, detokenize=False
    )
    batch = [TokensPrompt(prompt_token_ids=p) for p in prompts]
    started = time.perf_counter()
    outputs = llm.generate(batch, params, use_tqdm=False)
    seconds = time.perf_counter() - started
    lengths = {len(o.outputs[0].token_ids) for o in outputs}
    if lengths != {max_tokens}:
        raise RuntimeError(f"asked for {max_tokens} tokens per request, got {lengths}")
    return seconds


def measure_batch(llm, batch: int, repeats: int, seed: int) -> dict:
    """Time one batch size: a warm-up call, then `repeats` calls at each output length,
    each with new prompts. Returns the medians and what follows from them."""
    timed_generate(llm, random_prompts(batch, seed=seed * 1000), OUT_SHORT)  # warm-up
    short, long = [], []
    for r in range(repeats):
        short.append(timed_generate(llm, random_prompts(batch, seed * 1000 + 2 * r + 1), OUT_SHORT))
        long.append(timed_generate(llm, random_prompts(batch, seed * 1000 + 2 * r + 2), OUT_LONG))
    t_short, t_long = statistics.median(short), statistics.median(long)
    step = decode_step_seconds(t_short, t_long, OUT_SHORT, OUT_LONG)
    tokens_per_s = batch * OUT_LONG / t_long
    return {
        "batch": batch,
        "seconds_short": short,
        "seconds_long": long,
        "decode_step_s": step,
        "decode_tokens_per_s": batch / step,
        "tokens_per_s": tokens_per_s,
        "cost_per_million_usd": cost_per_million(tokens_per_s),
    }


def kv_fits(kv_tokens: int | None, batch: int) -> bool | None:
    """Whether the KV cache holds every sequence of the batch at its longest, so vLLM never
    has to pause (preempt) one. None when the capacity is unknown."""
    if kv_tokens is None:
        return None
    return batch * (PROMPT_LEN + OUT_LONG) <= kv_tokens


def mean_context(n_short: int = OUT_SHORT, n_long: int = OUT_LONG) -> float:
    """The average context of the decode steps between the two output lengths."""
    return PROMPT_LEN + (n_short + n_long) / 2


def log_ticks(values) -> list[int]:
    """Powers of two from the smallest value to the largest, for log-scale axes."""
    lo, hi = min(values), max(values)
    return [2**i for i in range(int(math.log2(lo)), int(math.log2(hi)) + 1)]
