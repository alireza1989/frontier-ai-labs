"""A roofline model of one Qwen3-8B decoder layer, op by op (steps 5 and 6).

The roofline model says a piece of GPU work takes at least as long as the slower of two
limits: doing its arithmetic at the chip's peak FLOP rate, and moving its bytes at the
chip's peak memory bandwidth.

    time >= max(flops / peak_flops, bytes / bandwidth)

Which limit wins depends on the work's arithmetic intensity, flops / bytes. Below the
chip's ridge point (peak_flops / bandwidth, in FLOP per byte) the work is memory-bound;
above it, compute-bound.

This file splits one decoder layer into the ops that `qwen3_layer.py` runs, in the same
order and with the same names, and counts each op's FLOPs and the least number of bytes it
must move to and from GPU memory (each input read once, each output written once). Step 6
then measures the same ops and compares.

Counting rules (all in bf16, 2 bytes per number):

- A matrix multiply of T tokens by a K x N weight does 2 x T x K x N FLOPs (one multiply
  and one add per weight per token) and moves K x N weights plus T x K inputs and
  T x N outputs.
- Attention does 4 x heads x head_dim FLOPs per (query token, key token) pair: 2 for the
  dot product q . k and 2 for adding p x v into the output. It reads Q, reads every cached
  K and V once, and writes the output. Softmax FLOPs are left out (small next to these).
- Element-wise ops (norms, RoPE, SiLU, residual adds) do a few FLOPs per number and
  read and write every number once.

The minimum bytes assume perfect fusion inside an op: one pass over memory. PyTorch's eager
RMSNorm, for example, runs several kernels with float32 temporaries, so it moves more.
That gap is one of the things step 6 shows.

Nothing in this file is measured. Step 6 measures.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "qwen3-8b.json"
# configs/qwen3-8b.json is Qwen3-8B's config.json, copied unchanged from the Hub at this commit.
CONFIG_REPO = "Qwen/Qwen3-8B"
CONFIG_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
CONFIG_URL = f"https://huggingface.co/{CONFIG_REPO}/raw/{CONFIG_REVISION}/config.json"

BYTES = 2  # bf16 weights, activations and KV cache

# The ops of one layer, in the order qwen3_layer.py runs them. Step 6 labels its profiler
# ranges with these names.
OPS = (
    "input_norm",
    "qkv_proj",
    "qk_norm",
    "rope",
    "kv_write",
    "attention",
    "o_proj",
    "residual_add",
    "post_norm",
    "gate_up_proj",
    "silu_mul",
    "down_proj",
    "residual_add_2",
)
MATMULS = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")


@dataclass(frozen=True)
class Shape:
    """The parts of a Qwen3 config.json that set one decoder layer's size."""

    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    eps: float
    rope_theta: float
    layers: int

    @classmethod
    def from_config(cls, cfg: dict) -> Shape:
        return cls(
            hidden=cfg["hidden_size"],
            heads=cfg["num_attention_heads"],
            kv_heads=cfg["num_key_value_heads"],
            head_dim=cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"]),
            intermediate=cfg["intermediate_size"],
            eps=cfg["rms_norm_eps"],
            rope_theta=float(cfg["rope_theta"]),
            layers=cfg["num_hidden_layers"],
        )

    @property
    def q_dim(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def layer_params(self) -> int:
        """Weights in the layer's four matrix multiplies (the norm weights are tiny)."""
        qkv = self.hidden * (self.q_dim + 2 * self.kv_dim)
        o = self.q_dim * self.hidden
        mlp = 3 * self.hidden * self.intermediate
        return qkv + o + mlp


def load_shape(path: Path = CONFIG_PATH) -> Shape:
    return Shape.from_config(json.loads(Path(path).read_text()))


@dataclass(frozen=True)
class Case:
    """One forward pass of the layer.

    `batch` sequences each add `new` tokens on top of `cached` tokens already in their KV
    cache. Prefill of a 2,048-token prompt is batch 1, new 2048, cached 0. Decode at batch
    64 with 2,048 tokens of context is batch 64, new 1, cached 2047.
    """

    name: str
    batch: int
    new: int
    cached: int

    @property
    def tokens(self) -> int:
        """Rows that go through the matrix multiplies."""
        return self.batch * self.new

    @property
    def context(self) -> int:
        """Tokens in each sequence's KV cache after this pass."""
        return self.cached + self.new

    @property
    def pairs(self) -> int:
        """(query, key) pairs attention scores, with a causal mask.

        Query j of the new tokens (j = 1..new) sees the cached tokens and the first j new
        ones, so a sequence has new x cached + new x (new + 1) / 2 pairs.
        """
        return self.batch * (self.new * self.cached + self.new * (self.new + 1) // 2)


def standard_cases(prefill: int = 2048, context: int = 2048, batches=(1, 8, 64, 256)) -> list[Case]:
    """The brief's cases: prefill of `prefill` tokens, then decode at each batch size, with
    `context` tokens in each sequence's cache (the new token included).

    The brief gives no context length for decode. I use 2,048, the length of the prefill,
    as if each sequence had just read a 2,048-token prompt.
    """
    cases = [Case(f"prefill {prefill}", 1, prefill, 0)]
    cases += [Case(f"decode batch {b}", b, 1, context - 1) for b in batches]
    return cases


@dataclass(frozen=True)
class Hardware:
    """Peak numbers from a datasheet. The roofline uses them as they are."""

    name: str
    peak_flops: float  # dense bf16 tensor-core FLOP/s
    bandwidth: float  # bytes/s from HBM (or GDDR)
    source: str

    @property
    def ridge(self) -> float:
        """Arithmetic intensity (FLOP/byte) where the two limits meet."""
        return self.peak_flops / self.bandwidth


# NVIDIA's H100 datasheet lists 1,979 TFLOPS of bf16 "with sparsity"; dense is half of
# that. Bandwidth is 3.35 TB/s for the SXM version (Google Cloud's a3 machines use SXM).
H100_SXM = Hardware(
    "H100 SXM",
    peak_flops=989e12,
    bandwidth=3.35e12,
    source="https://www.nvidia.com/en-us/data-center/h100/",
)
# Only for a dry run on one L4: 242 TFLOPS bf16 with sparsity, so 121 dense; 300 GB/s.
L4 = Hardware(
    "L4",
    peak_flops=121e12,
    bandwidth=300e9,
    source="https://www.nvidia.com/en-us/data-center/l4/",
)


def hardware_for(gpu_name: str) -> Hardware | None:
    """The datasheet numbers for a GPU name as nvidia-smi or torch prints it, or None.

    Only the H100 with HBM3 (the SXM version) and the L4 are known. An H100 PCIe or NVL
    has different peaks, so it gets None rather than the wrong numbers.
    """
    name = gpu_name.upper()
    if "H100" in name and "HBM3" in name and "PCIE" not in name and "NVL" not in name:
        return H100_SXM
    if name.replace("NVIDIA", "").strip() == "L4":
        return L4
    return None


@dataclass(frozen=True)
class OpCost:
    name: str
    flops: float
    bytes: float

    @property
    def intensity(self) -> float:
        return self.flops / self.bytes if self.bytes else float("inf")


def op_costs(shape: Shape, case: Case) -> list[OpCost]:
    """FLOPs and minimum bytes of each op in OPS, for one pass of `case` through one layer.

    Use the counting rules in this file's docstring. T = case.tokens rows go through every
    op except attention and the KV cache write, which work per sequence.
    """
    # BEGIN SOLUTION
    b = BYTES
    t = case.tokens
    h, q, kv, d, inter = shape.hidden, shape.q_dim, shape.kv_dim, shape.head_dim, shape.intermediate

    def matmul(name: str, k: int, n: int) -> OpCost:
        return OpCost(name, 2.0 * t * k * n, b * (k * n + t * k + t * n))

    def norm(name: str, numbers: int, weight: int) -> OpCost:
        # square, sum, scale by 1/rms, multiply by the weight: about 4 FLOPs per number
        return OpCost(name, 4.0 * numbers, b * (2 * numbers + weight))

    qk = t * (q + kv)  # numbers in Q and K
    kv_cached = case.batch * case.context * 2 * kv  # K and V numbers attention reads
    return [
        norm("input_norm", t * h, h),
        matmul("qkv_proj", h, q + 2 * kv),
        norm("qk_norm", qk, 2 * d),
        # q * cos + rotate_half(q) * sin: 3 FLOPs per number; reads cos and sin (T x d each)
        OpCost("rope", 3.0 * qk, b * (2 * qk + 2 * t * d)),
        # copy the new K and V into the cache: read them, write them
        OpCost("kv_write", 0.0, b * 2 * (t * 2 * kv)),
        OpCost(
            "attention",
            4.0 * shape.heads * d * case.pairs,
            b * (t * q + kv_cached + t * q),
        ),
        matmul("o_proj", q, h),
        OpCost("residual_add", 1.0 * t * h, b * 3 * t * h),
        norm("post_norm", t * h, h),
        matmul("gate_up_proj", h, 2 * inter),
        # silu(gate) * up: about 5 FLOPs per output (exp, add, divide, two multiplies)
        OpCost("silu_mul", 5.0 * t * inter, b * 3 * t * inter),
        matmul("down_proj", inter, h),
        OpCost("residual_add_2", 1.0 * t * h, b * 3 * t * h),
    ]
    # END SOLUTION


def predict_seconds(cost: OpCost, hw: Hardware) -> float:
    """The roofline time of one op: the slower of its compute time and its memory time."""
    # BEGIN SOLUTION
    return max(cost.flops / hw.peak_flops, cost.bytes / hw.bandwidth)
    # END SOLUTION


def bound(intensity: float, hw: Hardware) -> str:
    """'memory' below the ridge point, 'compute' at or above it."""
    return "compute" if intensity >= hw.ridge else "memory"


def sheet(shape: Shape, case: Case, hw: Hardware) -> dict:
    """The roofline sheet for one case: every op, and totals for the layer and its matmuls.

    The layer's predicted time is the sum of its ops' times, since each op is its own kernel
    (or several) and they run one after another. A single roofline over the whole layer
    (`single_roofline_us`) would assume all ops overlap perfectly; it is given for comparison.
    """
    costs = op_costs(shape, case)
    rows = []
    for c in costs:
        seconds = predict_seconds(c, hw)
        rows.append(
            {
                "op": c.name,
                "flops": c.flops,
                "bytes": c.bytes,
                "intensity": c.intensity,
                "bound": bound(c.intensity, hw),
                "compute_us": c.flops / hw.peak_flops * 1e6,
                "memory_us": c.bytes / hw.bandwidth * 1e6,
                "predicted_us": seconds * 1e6,
            }
        )
    flops = sum(c.flops for c in costs)
    nbytes = sum(c.bytes for c in costs)
    mm = [c for c in costs if c.name in MATMULS]
    mm_flops, mm_bytes = sum(c.flops for c in mm), sum(c.bytes for c in mm)
    attn = next(c for c in costs if c.name == "attention")
    return {
        "case": asdict(case),
        "tokens": case.tokens,
        "ops": rows,
        "flops": flops,
        "bytes": nbytes,
        "intensity": flops / nbytes,
        "bound": bound(flops / nbytes, hw),
        "predicted_us": sum(r["predicted_us"] for r in rows),
        "single_roofline_us": max(flops / hw.peak_flops, nbytes / hw.bandwidth) * 1e6,
        "matmul_intensity": mm_flops / mm_bytes,
        "matmul_bound": bound(mm_flops / mm_bytes, hw),
        "attention_intensity": attn.intensity,
        "weight_bytes": BYTES * shape.layer_params,
        "kv_bytes_read": BYTES * case.batch * case.context * 2 * shape.kv_dim,
    }


def explain(s: dict, hw: Hardware) -> str:
    """One sentence on whether a case is memory- or compute-bound, and why."""
    c = s["case"]
    mm, ridge = s["matmul_intensity"], hw.ridge
    side = "below" if mm < ridge else "above"
    text = (
        f"{c['name']}: the matmuls do {mm:.0f} FLOP per byte, {side} the ridge of {ridge:.0f}, "
        f"so they are {s['matmul_bound']}-bound"
    )
    if c["new"] == 1:
        text += (
            f"; attention reads {s['kv_bytes_read'] / 1e6:.0f} MB of KV cache at "
            f"{s['attention_intensity']:.1f} FLOP per byte"
        )
    share = sum(r["predicted_us"] for r in s["ops"] if r["bound"] == "memory") / s["predicted_us"]
    return text + f". Memory-bound ops take {share:.0%} of the predicted layer time."
