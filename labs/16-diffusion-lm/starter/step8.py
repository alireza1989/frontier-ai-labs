# Same as solution/step8.py: nothing to write in this file.
"""Step 8: speculative decoding of Qwen3-8B with DFlash's block-diffusion drafter and with EAGLE-3.

Run with ./run.sh step8 on a machine with an NVIDIA GPU, in tier1-vllm/ (vLLM 0.36.0).

The brief runs this in SGLang. I run it in vLLM, which loads both drafters: SGLang 1.0.1 has
DFlash but no loader for EAGLE-3 checkpoints in the speculators format, which is the format of
RedHatAI/Qwen3-8B-speculator.eagle3 (its model card shows only vLLM). NOTES.md has the details.

Three servers in turn, each Qwen3-8B with thinking off (both drafters were trained without it):
plain decoding, EAGLE-3 with 3 draft tokens (its model card's setting) and DFlash with 15 (its
model card's setting; it drafts blocks of 16). Each answers the first 128 GSM8K problems,
greedily, at most 512 tokens, with 1, 8 and 32 requests in flight. The same concurrency for all
three is the brief's check. For each, the throughput (all tokens over all seconds), the mean
latency of a request, the share of replies identical to plain decoding's (greedy speculative
decoding should not change them, up to floating-point differences between batch shapes), and
the drafters' acceptance from vLLM's metrics.

Before any server starts it checks the drafters' configs at their pinned revisions: EAGLE-3's
names Qwen/Qwen3-8B as its verifier, and DFlash's reads the hidden states of a 36-layer model
with Qwen3-8B's vocabulary and width.

Writes results/step8/<variant>_c<concurrency>.json and skips those that exist; `--report` writes
results/step8_speculative.json and step8_speculative.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from flab import results_dir, write_result

from . import gsm8k, measure

OUT = results_dir(__package__)
UNITS = OUT / "step8"
LOGS = Path("outputs") / "logs"
N = 128
MAX_TOKENS = 512
CONCURRENCY = (1, 8, 32)
NO_THINKING = {"enable_thinking": False}

TARGET = {"repo": "Qwen/Qwen3-8B", "revision": "b968826d9c46dd6066d109eabc6255188de91218"}
DRAFTS = {
    "eagle3": {
        "repo": "RedHatAI/Qwen3-8B-speculator.eagle3",
        "revision": "1bd6def50bb39f63760358017b4ce070929a5fb7",
        "method": "eagle3",
        "tokens": 3,
    },
    "dflash": {
        "repo": "z-lab/Qwen3-8B-DFlash-b16",
        "revision": "9b41424b7109f9c5413454f481b09a82b85333f4",
        "method": "dflash",
        "tokens": 15,
    },
}
VARIANTS = ("none", *DRAFTS)
COUNTERS = [
    "vllm:spec_decode_num_drafts_total",
    "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
]


def check_drafts() -> dict:
    """Read the target's and drafters' config.json files and check that the drafters fit it."""
    from huggingface_hub import hf_hub_download

    def config(spec):
        return json.loads(
            Path(
                hf_hub_download(spec["repo"], "config.json", revision=spec["revision"])
            ).read_text()
        )

    target, eagle, dflash = config(TARGET), config(DRAFTS["eagle3"]), config(DRAFTS["dflash"])
    checks = {
        "eagle3_verifier_is_qwen3_8b": eagle["speculators_config"]["verifier"]["name_or_path"]
        == TARGET["repo"],
        "eagle3_vocab_matches": eagle["transformer_layer_config"]["vocab_size"]
        == target["vocab_size"],
        "dflash_target_layers_match": dflash["num_target_layers"] == target["num_hidden_layers"],
        "dflash_vocab_matches": dflash["vocab_size"] == target["vocab_size"],
        "dflash_width_matches": dflash["hidden_size"] == target["hidden_size"],
        "dflash_block_size": dflash["block_size"],
    }
    print("drafter checks:", checks)
    if not all(v for k, v in checks.items() if k != "dflash_block_size"):
        raise SystemExit("a drafter does not match Qwen3-8B")
    return checks


def server_for(variant: str):
    from . import serve

    extra = ["--max-num-batched-tokens", "32768", "--attention-backend", "FLASH_ATTN"]
    if variant != "none":
        d = DRAFTS[variant]
        extra += serve.speculative_config(d["method"], d["repo"], d["revision"], d["tokens"])
    cmd = serve.command(TARGET["repo"], TARGET["revision"], extra=extra)
    return serve.Server(cmd, LOGS / f"step8_{variant}.log")


def run_variant(variant: str, checks: dict) -> None:
    from . import serve

    todo = [(c, UNITS / f"{variant}_c{c}.json") for c in CONCURRENCY]
    todo = [t for t in todo if not measure.skip(t[1])]
    if not todo:
        return
    problems = gsm8k.load_problems(N)
    messages = [gsm8k.prompt(p["question"]) for p in problems]
    with server_for(variant) as server:
        client = server.client()
        serve.concurrent(client, messages[:4], MAX_TOKENS, 4, NO_THINKING)  # warm-up, untimed
        for c, path in todo:
            before = measure.parse_prometheus(server.metrics(), COUNTERS)
            out, seconds = serve.concurrent(client, messages, MAX_TOKENS, c, NO_THINKING)
            after = measure.parse_prometheus(server.metrics(), COUNTERS)
            spec = {k.split(":")[1].removesuffix("_total"): after[k] - before[k] for k in COUNTERS}
            drafts = spec["spec_decode_num_drafts"]
            records = [
                {
                    "id": p["id"],
                    "reply": o["reply"],
                    "correct": gsm8k.is_correct(o["reply"], p["gold"]),
                    "tokens": o["tokens"],
                    "stopped": o["stopped"],
                    "latency": o["latency"],
                }
                for p, o in zip(problems, out, strict=True)
            ]
            tokens = sum(r["tokens"] for r in records)
            result = {
                "variant": variant,
                "target": TARGET,
                "draft": DRAFTS.get(variant),
                "concurrency": c,
                "max_tokens": MAX_TOKENS,
                "format": gsm8k.fingerprint(problems),
                "drafter_checks": checks,
                "summary": {
                    "problems": len(records),
                    "accuracy": sum(r["correct"] for r in records) / len(records),
                    "tokens": tokens,
                    "seconds": seconds,
                    "tokens_per_second": tokens / seconds,
                    "mean_latency": sum(r["latency"] for r in records) / len(records),
                    "truncated": sum(not r["stopped"] for r in records),
                },
                "speculative": {
                    **spec,
                    "mean_acceptance_length": 1 + spec["spec_decode_num_accepted_tokens"] / drafts
                    if drafts
                    else None,
                },
                "records": records,
            }
            write_result(path, result)
            s, accept = result["summary"], result["speculative"]["mean_acceptance_length"]
            print(
                f"{variant:7s} concurrency {c:3d}: {s['tokens_per_second']:.1f} tokens/s, "
                f"accuracy {s['accuracy']:.3f}, mean acceptance length {accept}"
            )


def report() -> None:
    units = measure.read_units(UNITS)
    if not units:
        raise SystemExit(f"no results in {UNITS}; run step 8 first")
    by = {(u["variant"], u["concurrency"]): u for u in units}
    levels = {v: sorted(c for (w, c) in by if w == v) for v in VARIANTS}
    rows = []
    for (variant, c), u in sorted(by.items()):
        base = by.get(("none", c))
        row = {
            "variant": variant,
            "concurrency": c,
            **{
                k: u["summary"][k]
                for k in ("tokens_per_second", "mean_latency", "accuracy", "truncated")
            },
            "mean_acceptance_length": u["speculative"]["mean_acceptance_length"],
            "speedup": u["summary"]["tokens_per_second"] / base["summary"]["tokens_per_second"]
            if base
            else None,
        }
        if base:
            row["same_reply_as_plain"] = sum(
                a["reply"] == b["reply"] for a, b in zip(u["records"], base["records"], strict=True)
            )
        rows.append(row)
        print(row)
    result = {
        "problems": N,
        "same_concurrency_for_every_variant": len({tuple(v) for v in levels.values() if v}) == 1,
        "same_prompt_and_extraction_everywhere": len({u["format"] for u in units}) == 1,
        "rows": rows,
    }
    plot(rows, OUT / "step8_speculative.png")
    print(f"wrote {write_result(OUT / 'step8_speculative.json', result)}")


def plot(rows: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    from flab import plot as fplot

    fplot.use_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    names = {
        "none": "plain decoding",
        "eagle3": "EAGLE-3 (3 draft tokens)",
        "dflash": "DFlash (15 draft tokens)",
    }
    for i, variant in enumerate(VARIANTS):
        pts = sorted((r for r in rows if r["variant"] == variant), key=lambda r: r["concurrency"])
        if not pts:
            continue
        cs = [p["concurrency"] for p in pts]
        axes[0].plot(
            cs,
            [p["tokens_per_second"] for p in pts],
            "o-",
            color=fplot.COLORS[i],
            label=names[variant],
        )
        if variant != "none":
            axes[1].plot(
                cs, [p["speedup"] for p in pts], "o-", color=fplot.COLORS[i], label=names[variant]
            )
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("requests in flight")
    axes[0].set_ylabel("generated tokens per second, all requests")
    axes[0].set_title("Qwen3-8B in vLLM")
    axes[1].set_ylabel("throughput over plain decoding")
    axes[1].axhline(1.0, color=fplot.INK_SECONDARY, lw=0.8)
    axes[1].set_title("Speedup at the same concurrency")
    axes[0].legend(fontsize=8)
    fplot.save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--variants", default=",".join(VARIANTS), help="comma-separated, from none, eagle3, dflash"
    )
    parser.add_argument("--report", action="store_true", help="combine the result files and plot")
    args = parser.parse_args()
    if args.report:
        report()
        return
    checks = check_drafts()
    for variant in args.variants.split(","):
        if variant not in VARIANTS:
            parser.error(f"unknown variant {variant}")
        run_variant(variant, checks)


if __name__ == "__main__":
    main()
