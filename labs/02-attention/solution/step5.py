"""Step 5: check the KV calculator of steps 1 and 2 against what vLLM reports at startup.

Run with ./run.sh step5 after step 4 (and, for the BF16-cache rows, step 6). It needs no GPU:
it reads the servers' startup numbers from step 4's and step 6's result files, so it also runs
on a laptop after the results are copied back. It needs the network once, for the two models'
configs and parameter counts (cached afterwards).

For every server, at the same GPU memory share (0.90) and the same cache dtype, it compares
vLLM's "maximum concurrency for L tokens per request" with these predictions:

1. The calculator as step 2 built it: the memory vLLM may use (0.90 x the GPU's total memory
   as CUDA reports it, recorded before each server started) minus the weights at step 2's
   estimate (parameters x 2 bytes for BF16, x 1 for FP8), divided by what one session of L
   tokens keeps (capacity.kv_bytes). This is the prediction the lab's check is about: within
   10% of vLLM's number.
2. The same with the weights' memory vLLM measured ("Model loading took X GiB"), to show how
   much of any gap is the weight estimate.
3. The memory vLLM finally gave the KV cache ("Extended KV cache to N blocks (X GiB)", after
   warmup; the planned "Available KV cache memory" if that line is missing) divided by what
   one session keeps. This leaves out everything but the per-session formula, so a gap here
   is in how vLLM lays out the cache, not in the memory budget. For a hybrid vLLM gives the
   attention cache and the linear-attention state one page size: it rounds the attention block
   up to thousands of tokens and pads the state's page (serve.py), so at short contexts a
   session holds noticeably more than the formula says.

4. For a hybrid, the same as 3 with the session laid out the way vLLM lays it out
   (`vllm_layout_session_bytes`, from the block size in the log). If this matches vLLM, the
   per-session formula is right and the layout explains the rest.

Each row also splits vLLM's budget into the weights, the KV cache and the rest (activations,
CUDA graphs and memory outside PyTorch), and gives the bytes vLLM spends per session (its
final KV memory divided by its maximum concurrency) next to the calculator's.

Writes step5_calculator_check.json and step5_calculator_vs_vllm.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

from flab import write_result

from . import capacity, kv_calc
from .capacity import GiB
from .hub import load_config, param_count
from .tier1 import BY_KEY, MODELS, OUT, load, plain_log_y

STEP2 = Path("results") / "step2_capacity.json"
TOLERANCE = 0.10


def predict(
    spec: kv_calc.KVSpec,
    budget_bytes: float,
    weight_bytes: float,
    max_len: int,
    cache_bytes: int,
) -> dict:
    """What the calculator predicts for one server.

    `budget_bytes` is the memory vLLM may use (utilization x the GPU's total memory),
    `weight_bytes` what the weights take, `max_len` the length of one session in tokens and
    `cache_bytes` 1 for an FP8 cache or 2 for BF16.

    Return a dict with:
    - "free_bytes": the budget minus the weights;
    - "session_bytes": what one session of max_len tokens keeps (capacity.kv_bytes: its KV
      cache plus any fixed linear-attention state);
    - "concurrency": free / session, as a fraction, the way vLLM reports it (0 if the
      weights don't fit);
    - "kv_tokens": concurrency x max_len, the way vLLM 0.36.0 counts "KV cache size" (for a
      dense model that is simply free bytes / bytes per token).
    """
    # BEGIN SOLUTION
    free = budget_bytes - weight_bytes
    session = capacity.kv_bytes(spec, max_len, cache_bytes)
    concurrency = max(free, 0) / session
    return {
        "free_bytes": free,
        "session_bytes": session,
        "concurrency": concurrency,
        "kv_tokens": concurrency * max_len,
    }
    # END SOLUTION


def vllm_layout_session_bytes(
    spec: kv_calc.KVSpec, max_len: int, cache_bytes: int, attention_block: int | None
) -> int | None:
    """What one session of a hybrid model holds in vLLM 0.36.0's cache layout, or None for a
    model with no linear-attention layers (or when the log gave no attention block size).

    vLLM puts the attention layers and the linear-attention layers in groups of the same number
    of layers, the smaller of the two counts (`_get_kv_cache_groups_uniform_page_size` in
    vllm/v1/core/kv_cache_planning.py; for Kimi-Linear 7, so its 20 KDA layers fill 3 groups
    with one empty slot). Every layer's page has the same size: `attention_block` tokens of
    attention cache, the size vLLM picked so a page also holds one layer's recurrent state
    (padded up to it). One block is one page in each layer of a group. A session of max_len
    tokens holds ceil(max_len / attention_block) blocks of the attention group and one block of
    each linear-attention group (prefix caching off).
    """
    n_linear = spec.layers - spec.cache_layers
    if not n_linear or not attention_block:
        return None
    group = min(spec.cache_layers, n_linear)
    if max(spec.cache_layers, n_linear) < 1.5 * group:
        group = max(spec.cache_layers, n_linear)
    page = attention_block * spec.elems_per_token_per_layer * cache_bytes
    blocks = -(-max_len // attention_block) * -(-spec.cache_layers // group)
    blocks += -(-n_linear // group)
    return blocks * group * page


def server_records(out: Path = OUT) -> list[dict]:
    """The server records of steps 4 and 6 that exist, oldest step first."""
    records = []
    for path in sorted((out / "step4").glob("*-*.json")):
        if path.name == "supported_architectures.json":
            continue
        records.append({"from": "step4", **load(path)["server"]})
    for model in MODELS:
        path = out / "step6" / model.key / "server.json"
        if path.is_file():
            records.append({"from": "step6", **load(path)["server"]})
    return records


def checkpoint_bytes(repo: str, revision: str) -> int | None:
    """The size of the model's safetensors files on the Hub, or None without a network."""
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    except Exception as err:  # network errors come in several types
        print(f"  could not read {repo}'s file sizes: {err}")
        return None
    return sum(s.size or 0 for s in info.siblings if s.rfilename.endswith(".safetensors"))


def compare(record: dict, spec: kv_calc.KVSpec, params: int, weight_bytes_per_param: int) -> dict:
    """One row of step 5: the three predictions next to vLLM's numbers for one server."""
    startup = record["startup"]
    max_len = record["max_model_len"]
    cache_bytes = 2 if record["kv_cache_dtype"] == "auto" else 1
    # vLLM multiplies CUDA's total memory by the utilization; nvidia-smi's is a fallback.
    total = record.get("gpu_total_bytes_cuda") or record["gpu_total_mib"] * 2**20
    budget = total * record["gpu_memory_utilization"]
    calc = predict(spec, budget, params * weight_bytes_per_param, max_len, cache_bytes)
    measured_w = startup["model_load_gib"] * GiB if startup["model_load_gib"] else None
    with_weights = predict(spec, budget, measured_w, max_len, cache_bytes) if measured_w else None
    vllm_c, vllm_tokens = startup["max_concurrency"], startup["kv_cache_tokens"]
    kv_gib = startup.get("final_kv_gib") or startup["available_kv_gib"]
    kv_bytes = kv_gib * GiB if kv_gib is not None else None
    formula_only = kv_bytes / calc["session_bytes"] if kv_bytes is not None else None
    vllm_session = kv_bytes / vllm_c if kv_bytes is not None and vllm_c else None
    layout = vllm_layout_session_bytes(
        spec, max_len, cache_bytes, startup.get("attention_block_tokens")
    )
    with_layout = kv_bytes / layout if layout and kv_bytes is not None else None
    other = budget - measured_w - kv_bytes if measured_w and kv_bytes is not None else None

    def ratio(x):
        return x / vllm_c - 1 if x is not None and vllm_c else None

    err = ratio(calc["concurrency"])
    return {
        "server": record["label"],
        "from": record["from"],
        "model": record["model"],
        "max_model_len": max_len,
        "kv_cache_dtype": record["kv_cache_dtype"],
        "gpu_total_mib": record["gpu_total_mib"],
        "gpu_total_bytes_cuda": record.get("gpu_total_bytes_cuda"),
        "gpu_memory_utilization": record["gpu_memory_utilization"],
        "budget_bytes": budget,
        "weights_step2_bytes": params * weight_bytes_per_param,
        "weights_vllm_bytes": measured_w,
        "vllm_available_kv_bytes": (
            startup["available_kv_gib"] * GiB if startup["available_kv_gib"] is not None else None
        ),
        "vllm_final_kv_bytes": (
            startup["final_kv_gib"] * GiB if startup.get("final_kv_gib") is not None else None
        ),
        "kv_bytes_used_for_formula_only": kv_bytes,
        "budget_other_bytes": other,
        "vllm_transient_bytes": (startup.get("transient_gib") or 0) * GiB or None,
        "vllm_cuda_graphs_bytes": (startup.get("cuda_graphs_gib") or 0) * GiB or None,
        "vllm_bytes_per_session": vllm_session,
        "session_bytes_ratio_vllm_to_calculator": (
            vllm_session / calc["session_bytes"] if vllm_session else None
        ),
        "attention_block_tokens": startup.get("attention_block_tokens"),
        "kv_cache_group_block_sizes": startup.get("kv_cache_group_block_sizes"),
        "layout_session_bytes": layout,
        "concurrency_with_vllm_layout": with_layout,
        "error_with_vllm_layout": ratio(with_layout),
        "calculator": calc,
        "vllm_max_concurrency": vllm_c,
        "vllm_kv_cache_tokens": vllm_tokens,
        "concurrency_with_vllm_weights": with_weights["concurrency"] if with_weights else None,
        "concurrency_formula_only": formula_only,
        "error_calculator": err,
        "error_with_vllm_weights": ratio(with_weights["concurrency"]) if with_weights else None,
        "error_formula_only": ratio(formula_only),
        "within_10pct": err is not None and abs(err) <= TOLERANCE,
    }


def draw(rows: list[dict], path: Path) -> None:
    """The calculator's concurrency against vLLM's, one point per server, with the
    10% band around the diagonal."""
    import matplotlib.pyplot as plt
    import numpy as np

    from flab import plot

    plot.use_style()
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    values = [
        v for r in rows for v in (r["vllm_max_concurrency"], r["calculator"]["concurrency"]) if v
    ]
    lo, hi = min(values) / 1.5, max(values) * 1.5
    x = np.geomspace(lo, hi, 50)
    ax.plot(x, x, color=plot.INK_SECONDARY, linewidth=1)
    ax.fill_between(
        x, x * (1 - TOLERANCE), x * (1 + TOLERANCE), color=plot.GRID, label="within 10%"
    )
    for color, model in zip(plot.COLORS, MODELS, strict=False):
        for dtype, marker in (("fp8", "o"), ("auto", "s")):
            mine = [r for r in rows if r["model"] == model.key and r["kv_cache_dtype"] == dtype]
            if not mine:
                continue
            ax.scatter(
                [r["vllm_max_concurrency"] for r in mine],
                [r["calculator"]["concurrency"] for r in mine],
                color=color,
                marker=marker,
                label=f"{model.label}, {'FP8' if dtype == 'fp8' else 'BF16'} cache",
                zorder=3,
            )
            # Step 6's server repeats step 4's 128k BF16 one: label each length once.
            for r in {r["max_model_len"]: r for r in mine}.values():
                ax.annotate(
                    f"{r['max_model_len'] // 1024}k",
                    (r["vllm_max_concurrency"], r["calculator"]["concurrency"]),
                    textcoords="offset points",
                    # Hybrid points sit above the diagonal: label them on the left, so a
                    # label doesn't run into a dense model's label next to it.
                    xytext=(-24, 2) if model.key == "kimi-linear" else (5, -10),
                    fontsize=8,
                )
    plain_log_y(ax)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(ax.yaxis.get_major_formatter())
    ax.xaxis.set_minor_formatter(ax.yaxis.get_minor_formatter())
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("vLLM's maximum concurrency (startup log)")
    ax.set_ylabel("calculator's prediction (step 2's method)")
    ax.set_title("Sessions of L tokens at once, at 0.90 of the GPU")
    ax.legend(loc="upper left")
    plot.save(fig, path)


def main(argv: list[str] | None = None) -> int:
    records = [
        r
        for r in server_records()
        if r["startup"].get("max_concurrency")
        and (r.get("gpu_total_bytes_cuda") or r.get("gpu_total_mib"))
    ]
    if not records:
        print(
            f"No server records with startup numbers in {OUT / 'step4'} or {OUT / 'step6'}: "
            "run step 4 (and step 6) first."
        )
        return 1
    specs, params, sizes = {}, {}, {}
    for key in sorted({r["model"] for r in records}):
        m = BY_KEY[key]
        specs[key] = kv_calc.kv_spec(load_config(m.calc_repo, m.calc_revision), m.calc_repo)
        params[key] = param_count(m.calc_repo, m.calc_revision)
        sizes[key] = checkpoint_bytes(m.repo, m.revision)
    rows = [
        compare(r, specs[r["model"]], params[r["model"]], BY_KEY[r["model"]].weight_bytes)
        for r in records
    ]

    def pct(x):
        return f"{100 * x:+.1f}%" if x is not None else "-"

    print(
        f"{'server':28} {'vLLM conc':>10} {'calculator':>11} {'error':>8} "
        f"{'w/ vLLM weights':>16} {'formula only':>13} {'vLLM layout':>12}"
    )
    for r in rows:
        print(
            f"{r['server']:28} {r['vllm_max_concurrency']:>10.2f} "
            f"{r['calculator']['concurrency']:>11.2f} {pct(r['error_calculator']):>8} "
            f"{pct(r['error_with_vllm_weights']):>16} {pct(r['error_formula_only']):>13} "
            f"{pct(r['error_with_vllm_layout']):>12}"
        )
    print(
        f"\n{'server':28} {'budget GiB':>10} {'weights':>8} {'KV cache':>9} {'other':>6} "
        f"{'per session: vLLM / calculator':>31}"
    )
    for r in rows:

        def gib(x):
            return f"{x / GiB:.2f}" if x is not None else "-"

        ratio_s = r["session_bytes_ratio_vllm_to_calculator"]
        print(
            f"{r['server']:28} {gib(r['budget_bytes']):>10} {gib(r['weights_vllm_bytes']):>8} "
            f"{gib(r['kv_bytes_used_for_formula_only']):>9} {gib(r['budget_other_bytes']):>6} "
            f"{(f'{ratio_s:.3f}' if ratio_s else '-'):>31}"
        )
    for key in specs:
        w = next(r for r in rows if r["model"] == key)
        size = f"{sizes[key] / 1e9:.2f} GB" if sizes[key] else "unknown"
        vllm_w = f"{w['weights_vllm_bytes'] / 1e9:.2f} GB" if w["weights_vllm_bytes"] else "-"
        print(
            f"{key}: weights {w['weights_step2_bytes'] / 1e9:.2f} GB by step 2's estimate, "
            f"{size} of checkpoint files, {vllm_w} as vLLM loaded them"
        )

    step2 = None
    if STEP2.is_file():
        s2 = load(STEP2)
        step2 = {
            r["model"]: {
                "sessions_fp8_cache_on_80gb": r["sessions_fp8_weights_fp8_cache"]
                if r["model"] == BY_KEY["kimi-linear"].calc_repo
                else r["sessions_bf16_weights_fp8_cache"]
            }
            for r in s2["models"]
            if r["model"] in {m.calc_repo for m in MODELS}
        }
        print(f"Step 2's prediction for 128k sessions on '80 GB' with an FP8 cache: {step2}")

    passed = all(r["within_10pct"] for r in rows)
    print(
        f"Check: the calculator lands within 10% of vLLM's maximum concurrency on every "
        f"server: {'passed' if passed else 'FAILED'} "
        f"({sum(r['within_10pct'] for r in rows)} of {len(rows)})"
    )

    OUT.mkdir(parents=True, exist_ok=True)
    draw(rows, OUT / "step5_calculator_vs_vllm.png")
    path = write_result(
        OUT / "step5_calculator_check.json",
        {
            "step": "step5",
            "tolerance": TOLERANCE,
            "params": params,
            "checkpoint_bytes": sizes,
            "step2_prediction": step2,
            "rows": rows,
            "check_within_10pct_everywhere": passed,
        },
    )
    print(f"Wrote {path} and {OUT / 'step5_calculator_vs_vllm.png'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
