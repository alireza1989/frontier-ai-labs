"""The serve stage, with lab 06's server and load-generator code (and lab 01's and lab 16's
pieces named below).

    measure   serve the trained model and replay agent sessions; TTFT, TPOT, throughput, cost per
              million output tokens, the roofline estimate beside them, and the target check
    plan      print the server commands of a full run without starting anything
    serve     start the server and keep it up until stopped (the run stage's server)

Full run (Linux, one H100): vLLM from lab 06's tier1/vllm environment, started by lab 06's
`engines.Server` with the trained model in place of Qwen3-8B (the module's model constants are
replaced; every flag is lab 06's). Two configurations: bf16 without a drafter, as the
reference, and the served one: FP8 weights (vLLM's online fp8_per_tensor) with speculative
decoding, in the `--speculative-config` form of lab 06 step 7 and lab 16 step 8 (eagle3, dflash
or ngram). Each runs lab 06's agent trace (workloads.agent_trace, token-id prompts that share a
system prompt and a growing history) in a closed loop at the pre-registered concurrency
(loadgen.run_closed), summarised by loadgen.summarize.

--small (a Mac): lab 06's Tier 0 path, step 3: `mlx_lm server` with the prompt cache on, one
client sending step 3's multi-turn agent sessions one request at a time. No FP8, no vLLM, no
speculative decoding: they need CUDA.

The roofline: lab 06's cost model (costmodel.tpot) for the served model's shape on lab 06's
H100, with the bandwidth share and fixed step time lab 06 fitted to vLLM in its step 8, and lab
01's per-layer sheet (roofline.sheet) for one decode step, which says which ops are memory-bound.
"""

from __future__ import annotations

import json
import statistics as st
import time
from dataclasses import replace
from pathlib import Path

import _spec

spec = _spec.load()
from solution import costmodel  # noqa: E402
from solution import roofline as rl6  # noqa: E402

LAB = Path(spec["lab_dir"])
rl1 = _spec.lab_module("01-gpu/solution/roofline.py", "lab01_roofline")
serve16 = _spec.lab_module("16-diffusion-lm/solution/serve.py", "lab16_serve")
small = spec["small"]
SERVED = "capstone"
TOOL_FLAGS = ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"]


def model_spec(config: dict, weight_bytes: float) -> rl6.ModelSpec:
    """Lab 06's ModelSpec from a Qwen3 config.json."""
    return rl6.ModelSpec(
        name=config.get("_name_or_path") or "trained",
        layers=config["num_hidden_layers"],
        hidden=config["hidden_size"],
        heads=config["num_attention_heads"],
        kv_heads=config["num_key_value_heads"],
        head_dim=config.get("head_dim", config["hidden_size"] // config["num_attention_heads"]),
        intermediate=config["intermediate_size"],
        vocab=config["vocab_size"],
        tied_embeddings=config.get("tie_word_embeddings", False),
        weight_bytes=weight_bytes,
    )


def fitted_h100() -> tuple[rl6.Hardware, dict]:
    """Lab 06's H100 with the bandwidth share and step overhead fitted to vLLM in its step 8."""
    path = LAB / "results" / "step8_cost_model_check.json"
    fit = json.loads(path.read_text())["result"]["engines"]["vllm"]["fitted"]
    return replace(rl6.H100, mbu=fit["mbu"], overhead_s=fit["overhead_s"]), fit


def roofline(config: dict, weight_bytes: float, batch: int, context: int) -> dict:
    hw, fit = fitted_h100()
    spec6 = model_spec(config, weight_bytes)
    # transformers 5 writes RoPE's settings under rope_parameters; lab 01 reads the older keys,
    # which change nothing it counts
    rope = config.get("rope_theta") or (config.get("rope_parameters") or {}).get("rope_theta")
    shape = rl1.Shape.from_config({"rope_theta": rope or 0.0, "rms_norm_eps": 1e-6, **config})
    layer = rl1.sheet(shape, rl1.Case("decode", batch, 1, max(context - 1, 0)), rl1.H100_SXM)
    return {
        "hardware": hw.name,
        "fitted_from": "labs/06-serving/results/step8_cost_model_check.json",
        "fit": fit,
        "weight_bytes": weight_bytes,
        "batch": batch,
        "context": context,
        "tpot_ms": 1000 * costmodel.tpot(spec6, hw, batch, context),
        "bound": costmodel.bound(spec6, hw, batch, context),
        "lab01_layer": {
            "predicted_us": layer["predicted_us"],
            "bound": layer["bound"],
            "memory_bound_ops": [r["op"] for r in layer["ops"] if r["bound"] == "memory"],
        },
    }


def verdict(p50_ttft_ms: float, p50_tpot_ms: float, target: dict) -> dict:
    return {
        "ttft_ms_p50": p50_ttft_ms,
        "tpot_ms_p50": p50_tpot_ms,
        "target": target,
        "meets_target": p50_ttft_ms <= target["ttft_ms_p50"]
        and p50_tpot_ms <= target["tpot_ms_p50"],
    }


def cost_per_million(price_per_hour: float, tokens_per_second: float) -> float | None:
    return price_per_hour / 3600 / tokens_per_second * 1e6 if tokens_per_second else None


# --- --small: mlx_lm server (lab 06, Tier 0) ----------------------------------------------------


def measure_small() -> dict:
    from solution import serving, step3

    model = _spec.local(spec["model"])
    step3.SESSIONS, step3.TURNS, step3.MAX_TOKENS = (
        spec["sessions"],
        spec["turns"],
        spec["max_tokens"],
    )
    port = _spec.free_port()  # the lab's fixed port may be taken on this machine
    t0 = time.perf_counter()
    with serving.server(port, 10, model):
        up = time.perf_counter() - t0
        t1 = time.perf_counter()
        rows = step3.run_trace(port)
        wall = time.perf_counter() - t1
    ttft = st.median(r["ttft_s"] for r in rows) * 1000
    tpot = st.median(r["tpot_s"] for r in rows) * 1000
    out_tokens = sum(r["completion_tokens"] for r in rows)
    tps = out_tokens / wall
    config = json.loads((Path(model) / "config.json").read_text())
    context = int(st.median(r["prompt_tokens"] for r in rows))
    return {
        "engine": "mlx_lm server (lab 06 step 3's serving.server), prompt cache on",
        "skipped": {
            "fp8": "needs CUDA (vLLM's fp8_per_tensor); not available on a Mac",
            "speculative": "vLLM's --speculative-config needs CUDA; not run on a Mac",
            "bf16_reference": "only one configuration runs on a Mac",
        },
        "trace": {
            "sessions": spec["sessions"],
            "turns": spec["turns"],
            "max_tokens": spec["max_tokens"],
        },
        "concurrency": 1,
        "requests": len(rows),
        "startup_s": up,
        "served": {
            **verdict(ttft, tpot, spec["target"]),
            "output_tokens_per_s": tps,
            "usd_per_million_output_tokens": cost_per_million(spec["gpu_usd_per_hour"], tps),
            "summary": step3.summarise([rows]),
        },
        "roofline": {
            **roofline(config, 2.0, 1, context),
            "compared": False,
            "why_not": "measured on this Mac, predicted for an H100; the numbers don't compare",
        },
        "rows": rows,
    }


# --- full: vLLM (lab 06, Tier 1) ----------------------------------------------------------------


def configure_engines():
    """Lab 06's engine module, pointed at the trained model and the capstone's folders."""
    from solution import engines, loadgen

    ref = spec["model"]
    folder = _spec.local_folder(ref)
    if spec["action"] == "plan":  # the folder need not exist yet
        engines.MODEL_REPO = str(_spec.REPO / ref["path"])
    elif folder:
        engines.MODEL_REPO = folder
    else:
        # A Hub model (the base model in the run stage): vLLM downloads it at its revision, with
        # lab 06's --revision flags. This environment has no Hub package on Linux.
        engines.MODEL_REPO, engines.MODEL_REVISION = ref["path"], ref["revision"]
    engines.SERVED_NAME = loadgen.SERVED_NAME = SERVED
    engines.MAX_MODEL_LEN = spec["max_model_len"]
    engines.TIER1 = LAB / "tier1"
    engines.LOGS = Path("logs").resolve()
    return engines


# Tokens per scheduler step (--max-num-batched-tokens) for both measured configurations. Lab 06
# uses 8,192; with it, vLLM 0.36.0's DFlash drafter stopped the server during its warm-up with a
# device-side assert ("index out of bounds ... < 40960", the drafter's RoPE table), for the
# trained model and for Qwen/Qwen3-4B alike. With 32,768, lab 16 step 8's setting, it starts.
# The bf16 reference gets the same value so the two differ only in FP8 and the drafter.
SERVE_CHUNK = 32768


def knobs_for(engines, name: str):
    """The bf16 reference, or FP8 weights with the pre-registered drafter. eagle3 and dflash use
    lab 16's `speculative_config` (a drafter at a pinned revision); ngram takes lab 06 step 7's
    prompt-lookup settings with the pre-registered number of tokens."""
    import json as _json

    from solution import step7

    if name == "bf16":
        return engines.Knobs(chunk=SERVE_CHUNK)
    s = spec["speculative"]
    if s["method"] == "ngram":
        draft = {**step7.CONFIGS["ngram"], "num_speculative_tokens": s["tokens"]}
    else:
        flag = serve16.speculative_config(
            s["method"], s["drafter"], s["drafter_revision"], s["tokens"]
        )
        draft = _json.loads(flag[1])
    return engines.Knobs(fp8_weights=True, speculative=draft, chunk=SERVE_CHUNK)


def vllm_command(engines, knobs) -> list[str]:
    """Lab 06's vLLM command for the trained model. A local folder has no Hub revision, so
    lab 06's --revision and --tokenizer-revision (Qwen3-8B's commit) are left out."""
    cmd = engines.command("vllm", knobs)
    if not Path(engines.MODEL_REPO).is_absolute():
        return cmd
    out, args = [], iter(cmd)
    for arg in args:
        if arg in ("--revision", "--tokenizer-revision"):
            next(args)
            continue
        out.append(arg)
    return out


def measure_full() -> dict:
    from solution import loadgen, workloads

    engines = configure_engines()
    model = engines.MODEL_REPO
    if not Path(model).is_dir():
        raise SystemExit(f"the serve stage measures the trained model's folder; {model} is not one")
    config = json.loads((Path(model) / "config.json").read_text())
    r = spec["replay"]
    trace = workloads.agent_trace(r["sessions"], r["session_rate"], seed=0)
    out = {
        "engine": "vllm (lab 06 engines.Server)",
        "concurrency": spec["concurrency"],
        "configs": {},
    }
    for name in ("bf16", "served"):
        knobs = knobs_for(engines, name)
        server = engines.Server("vllm", knobs)
        server.cmd = vllm_command(engines, knobs)
        with server:
            sessions, dropped = loadgen.sessions_from_trace(
                trace, f"capstone-{name}", r["max_model_len"]
            )
            turns = [t for s in sessions for t in s]
            records, span = loadgen.run_closed(server.base_url, turns, spec["concurrency"])
            target = spec["target"]
            summary = loadgen.summarize(
                records, span, target["ttft_ms_p50"] / 1000, target["tpot_ms_p50"] / 1000
            )
            info = server.info()
        tps = sum(rec.completion_tokens for rec in records if rec.ok) / span if span else 0.0
        out["configs"][name] = {
            "knobs": knobs.label(),
            "server": info,
            "turns": len(turns),
            "dropped_turns": dropped,
            "summary": summary,
            "output_tokens_per_s": tps,
            "usd_per_million_output_tokens": cost_per_million(spec["gpu_usd_per_hour"], tps),
        }
    contexts = [len(t.prompt) for s in sessions for t in s]
    context = int(st.median(contexts))
    served = out["configs"]["served"]["summary"]
    if "ttft_p50_s" not in served:  # every request failed
        raise SystemExit(f"no request of the served configuration succeeded: {served}")
    out["served"] = {
        **verdict(1000 * served["ttft_p50_s"], 1000 * served["tpot_p50_s"], spec["target"]),
        "output_tokens_per_s": out["configs"]["served"]["output_tokens_per_s"],
        "usd_per_million_output_tokens": out["configs"]["served"]["usd_per_million_output_tokens"],
    }
    out["roofline"] = {
        "bf16": roofline(config, 2.0, spec["concurrency"], context),
        "fp8": roofline(config, 1.0, spec["concurrency"], context),
        "compared": True,
        "note": "a decode step without a drafter; the drafter's gain is measured, not modelled",
    }
    return out


def plan() -> dict:
    engines = configure_engines()
    return {name: vllm_command(engines, knobs_for(engines, name)) for name in ("bf16", "served")}


# Qwen3-4B-Base's generation_config.json ends a reply only at <|endoftext|> (151643); Qwen3's
# chat models also end at <|im_end|> (151645), as in Qwen3-8B's. A base model, or one trained
# from it, that closes its turn with <|im_end|> would otherwise write the next turn itself until
# max_tokens. vLLM 0.36.0 takes its stop tokens from the generation config it loads
# (`try_get_generation_config` in vllm/v1/engine/input_processor.py), not from
# --override-generation-config, so both models get this file through --generation-config.
# The other values are the base model's own.
CHAT_GENERATION_CONFIG = {
    "bos_token_id": 151643,
    "do_sample": False,
    "eos_token_id": [151645, 151643],
    "max_new_tokens": 2048,
}


def chat_stop_flags() -> list[str]:
    folder = Path("generation_config").resolve()
    folder.mkdir(exist_ok=True)
    (folder / "generation_config.json").write_text(json.dumps(CHAT_GENERATION_CONFIG, indent=1))
    return ["--generation-config", str(folder)]


def serve_forever() -> None:
    """Start the server, write <ready> with its address, and wait until SIGTERM."""
    _spec.on_sigterm_exit()
    ready = Path(spec["ready"])
    if small:
        from solution import serving

        port = _spec.free_port()
        with serving.server(port, 10, _spec.local(spec["model"])):
            url = f"http://127.0.0.1:{port}/v1"
            ready.write_text(json.dumps({"base_url": url, "model": "default_model"}))
            while True:
                time.sleep(1)
    engines = configure_engines()
    knobs = knobs_for(engines, "served") if spec.get("served_config") else engines.Knobs()
    server = engines.Server("vllm", knobs)
    # The harness sends tools and lets the model choose: vLLM 0.36.0 parses tool calls only with
    # both flags (docs/features/tool_calling.md at v0.36.0). Qwen3 writes them as JSON in
    # <tool_call> tags, the Hermes format that docs page names for Qwen2.5.
    server.cmd = vllm_command(engines, knobs) + TOOL_FLAGS + chat_stop_flags()
    with server:
        ready.write_text(json.dumps({"base_url": server.base_url + "/v1", "model": SERVED}))
        while True:
            time.sleep(1)


if spec["action"] == "measure":
    _spec.finish(spec, measure_small() if small else measure_full())
elif spec["action"] == "plan":
    _spec.finish(spec, {"commands": plan()})
elif spec["action"] == "serve":
    serve_forever()
else:
    raise SystemExit(f"unknown action {spec['action']!r}")
