# Same as solution/step4.py: nothing to write in this file.
"""Step 4: serve a dense model and a hybrid with vLLM, and measure decode speed and maximum
concurrency at 8k, 32k and 128k tokens of context.

Run with ./run.sh step4 on a Linux machine with one H100 (80 GB). For each model and each
context length L it starts vLLM with `--max-model-len L` (serve.py), once per KV cache dtype the
model has in tier1.Model.step4_kv_dtypes: BF16 for both models, and FP8 as well for Qwen3-8B
(vLLM 0.36.0 can't run Kimi-Linear with an FP8 cache on an H100; see tier1.py). Then it:

1. records what the startup log says: the weights' memory, the memory left for the KV cache,
   the cache size in tokens and the maximum concurrency for requests of L tokens;
2. times one request alone at a context of L tokens (decode tokens/s);
3. fills the cache with floor(maximum concurrency) requests of L tokens and measures decode
   tokens/s with all of them running, and whether they really all run at once (loadtest.py).

Each (model, L) is saved to step4/<model>-<L>-<cache dtype>.json as soon as it is measured, so
after a spot machine was taken back, the same command carries on with the next one. A server
that fails to start is reported and skipped; the run goes on with the others, and a rerun tries
it again. At the end, step4_serving.json has the table and step4_serving.png the chart.

  ./run.sh step4                              both models, every length, each model's dtypes
  ./run.sh step4 --model kimi-linear          one model
  ./run.sh step4 --context 8192               one length
  ./run.sh step4 --kv-cache-dtype auto        one KV cache dtype only (auto is BF16)
"""

from __future__ import annotations

import argparse
import math
import sys
import traceback
from pathlib import Path

from flab import write_result

from . import loadtest
from .serve import Server, ServerConfig, ensure_env, supported_architectures
from .tier1 import (
    BY_KEY,
    CONTEXTS,
    MODELS,
    OUT,
    SMALL,
    done,
    length_axis,
    load,
    plain_log_y,
)

DIR = OUT / "step4"
# The most requests the load test sends at once. vLLM 0.36.0's own limit on an H100 is 1,024
# (`max_num_seqs`, EngineArgs.get_batch_defaults in vllm/engine/arg_utils.py).
MAX_LOAD = 16 if SMALL else 512
LOAD_OUT = 256 if SMALL else loadtest.LOAD_OUT
ARCHITECTURES = ["Qwen3ForCausalLM", "KimiLinearForCausalLM"]


def kv_label(kv_dtype: str) -> str:
    return "bf16" if kv_dtype == "auto" else kv_dtype


def path_for(model_key: str, max_len: int, kv_dtype: str) -> Path:
    return DIR / f"{model_key}-{max_len}-{kv_label(kv_dtype)}.json"


def same_lengths(records: dict[tuple[str, int, str], dict]) -> bool:
    """The brief's check: both models measured at the same context lengths, with the same KV
    cache dtype. True if some dtype has both models, and at every dtype both models have, both
    were measured at every length in CONTEXTS."""
    keys = {m.key for m in MODELS}
    shared = [kv for kv in ("fp8", "auto") if {k for (k, _, d) in records if d == kv} == keys]
    return bool(shared) and all(
        (k, L, kv) in records for kv in shared for k in keys for L in CONTEXTS
    )


def measure(server: Server) -> dict:
    """Steps 2 and 3 of the module docstring on a running server."""
    cfg, base = server.cfg, server.base_url
    loadtest.run_single(base, cfg.model.key, 512, out=16)  # warm-up, not recorded
    single = loadtest.run_single(base, cfg.model.key, cfg.max_len)
    print(f"  one request: {single}", flush=True)

    concurrency = server.startup.get("max_concurrency")
    load = None
    if concurrency:
        n = max(1, min(math.floor(concurrency), MAX_LOAD))
        prompt_len = cfg.max_len - 1 - LOAD_OUT
        print(f"  load: {n} requests of {prompt_len} + {LOAD_OUT} tokens at once", flush=True)
        raw = loadtest.run_load(base, cfg.model.key, n, prompt_len, LOAD_OUT)
        load = loadtest.analyze_load(raw, n, LOAD_OUT)
        load["capped_at_max_load"] = math.floor(concurrency) > MAX_LOAD
        load["prompt_tokens_each"] = prompt_len
        load["samples"] = loadtest.compact_samples(raw)
        print(f"  load: { {k: v for k, v in load.items() if k != 'samples'} }", flush=True)
    return {"server": server.info(), "single": single, "load": load}


def summarize(records: dict[tuple[str, int, str], dict]) -> dict:
    """The table of step 4, one row per (model, length, cache dtype) measured."""
    rows = []
    for (key, max_len, kv), rec in sorted(records.items()):
        startup = rec["server"]["startup"]
        load_ = rec.get("load") or {}
        single = rec.get("single") or {}
        rows.append(
            {
                "model": key,
                "max_model_len": max_len,
                "kv_cache_dtype": kv,
                "kv_cache_tokens": startup.get("kv_cache_tokens"),
                "max_concurrency": startup.get("max_concurrency"),
                "decode_tok_s_single": single.get("decode_tok_s"),
                "ttft_s_single": single.get("ttft_s"),
                "load_requests": load_.get("requests"),
                "peak_running": load_.get("peak_running"),
                "preemptions": load_.get("preemptions"),
                "all_ran_at_once": load_.get("all_ran_at_once"),
                "decode_tok_s_full": load_.get("decode_tok_s_full"),
                "output_tok_s_overall": load_.get("output_tok_s_overall"),
            }
        )
    return {"rows": rows}


def draw(rows: list[dict], path: Path) -> None:
    """Two panels: decode speed against context, and maximum concurrency against context."""
    import matplotlib.pyplot as plt

    from flab import plot

    plot.use_style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    dtypes = sorted({r["kv_cache_dtype"] for r in rows})
    series = [(m, kv) for m in MODELS for kv in dtypes]
    for color, (model, kv) in zip(plot.COLORS, series, strict=False):
        mine = sorted(
            (r for r in rows if r["model"] == model.key and r["kv_cache_dtype"] == kv),
            key=lambda r: r["max_model_len"],
        )
        if not mine:
            continue
        name = model.label if len(dtypes) == 1 else f"{model.label}, {kv_label(kv)} cache"
        x = [r["max_model_len"] for r in mine]
        single = [r["decode_tok_s_single"] for r in mine]
        full = [r["decode_tok_s_full"] for r in mine]
        left.plot(x, single, "o-", color=color, label=f"{name}, one request")
        if any(v is not None for v in full):
            xs = [a for a, b in zip(x, full, strict=True) if b is not None]
            left.plot(
                xs,
                [b for b in full if b is not None],
                "s--",
                color=color,
                label=f"{name}, cache full",
            )
        right.plot(x, [r["max_concurrency"] for r in mine], "o-", color=color, label=name)
    for ax in (left, right):
        length_axis(ax, CONTEXTS)
        ax.set_xlabel("context length (tokens)")
    # Below the panels: with six lines the decode panel has no empty corner.
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8)
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, fontsize=8)
    plain_log_y(left)
    left.set_ylabel("decode tokens per second")
    left.set_title(f"Decode speed, {' and '.join(kv_label(k) for k in dtypes)} KV cache")
    plain_log_y(right)
    right.set_ylabel("requests of that length at once")
    right.set_title("Maximum concurrency (vLLM's startup log)")
    plot.save(fig, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=sorted(BY_KEY), action="append")
    parser.add_argument("--context", type=int, action="append")
    parser.add_argument("--kv-cache-dtype", choices=["fp8", "auto"])
    args = parser.parse_args(argv)
    models = [BY_KEY[k] for k in args.model] if args.model else list(MODELS)
    contexts = args.context or list(CONTEXTS)

    ensure_env()
    archs_path = DIR / "supported_architectures.json"
    if not archs_path.is_file():
        archs = supported_architectures(ARCHITECTURES)
        print(f"vLLM's registry lists: {archs}")
        write_result(archs_path, {"step": "step4", "architectures": archs})

    failures = []
    plan = [
        (model, kv, max_len)
        for model in models
        for kv in ([args.kv_cache_dtype] if args.kv_cache_dtype else model.step4_kv_dtypes)
        for max_len in contexts
    ]
    for model, kv, max_len in plan:
        path = path_for(model.key, max_len, kv)
        if done(path):
            continue
        cfg = ServerConfig(model, max_len, kv)
        try:
            with Server(cfg) as server:
                rec = measure(server)
        except Exception as err:  # any failure: report it and go on with the next server
            traceback.print_exc()
            failures.append({"server": cfg.label(), "error": str(err)})
            print(f"  {cfg.label()} failed: {err}; going on with the next one", flush=True)
            continue
        write_result(path, {"step": "step4", **rec})
        print(f"  wrote {path}", flush=True)

    records = {}
    for model in MODELS:
        for max_len in CONTEXTS:
            for kv in ("fp8", "auto"):
                path = path_for(model.key, max_len, kv)
                if path.is_file():
                    records[(model.key, max_len, kv)] = load(path)
    if not records:
        print("No server was measured; nothing to summarize.")
        return 1
    table = summarize(records)

    # The brief's checks: the hybrid is on vLLM's list of supported models, and both models
    # are measured at the same context lengths. The load test adds one: at every length the
    # startup log's number of requests really ran at once, with no preemption.
    archs = load(archs_path)["architectures"]
    lengths = {
        f"{m.key}/{kv_label(kv)}": sorted({L for (k, L, d) in records if k == m.key and d == kv})
        for m in MODELS
        for kv in m.step4_kv_dtypes
    }
    checks = {
        "hybrid_supported": bool(archs.get("KimiLinearForCausalLM")),
        "same_lengths_for_both": same_lengths(records),
        "all_ran_at_once_everywhere": all(r["all_ran_at_once"] for r in table["rows"]),
    }
    print(
        f"\n{'model':12} {'L':>7} {'cache':>5} {'KV tokens':>11} {'max conc':>9} "
        f"{'1 req tok/s':>12} {'running':>8} {'preempt':>8} {'full tok/s':>11}"
    )
    for r in table["rows"]:

        def fmt(v, spec):
            return format(v, spec) if v is not None else "-"

        print(
            f"{r['model']:12} {r['max_model_len']:>7} {kv_label(r['kv_cache_dtype']):>5} "
            f"{fmt(r['kv_cache_tokens'], ',d'):>11} "
            f"{fmt(r['max_concurrency'], '.2f'):>9} {fmt(r['decode_tok_s_single'], '.1f'):>12} "
            f"{fmt(r['peak_running'], 'd'):>8} {fmt(r['preemptions'], 'd'):>8} "
            f"{fmt(r['decode_tok_s_full'], '.0f'):>11}"
        )
    for name, ok in checks.items():
        print(f"Check {name}: {'passed' if ok else 'FAILED'}")

    OUT.mkdir(parents=True, exist_ok=True)
    draw(table["rows"], OUT / "step4_serving.png")
    path = write_result(
        OUT / "step4_serving.json",
        {
            "step": "step4",
            "contexts": list(CONTEXTS),
            "kv_cache_dtypes": {m.key: list(m.step4_kv_dtypes) for m in MODELS},
            "load_output_tokens": LOAD_OUT,
            "max_load": MAX_LOAD,
            "architectures": archs,
            "lengths_measured": lengths,
            "failures_this_run": failures,
            "checks": checks,
            **table,
        },
    )
    print(f"Wrote {path} and {OUT / 'step4_serving.png'}")
    return 0 if all(checks.values()) and not failures else 1


if __name__ == "__main__":
    sys.exit(main())
