# Same as solution/step1.py: nothing to write in this file.
"""Step 1: KV cache bytes per token for five models, read from their config.json.

Run with ./run.sh step1. Prints a table and writes step1_kv_per_token.json.
"""

from __future__ import annotations

import sys

from flab import results_dir, write_result

from . import kv_calc
from .hub import MODELS, GatedModel, load_config

# results/ for a full run of the solution, outputs/ (gitignored) otherwise.
OUT = results_dir(__package__)

KiB, MiB = 2**10, 2**20


def main() -> int:
    rows, skipped = [], []
    for repo, revision in MODELS:
        try:
            cfg = load_config(repo, revision)
        except GatedModel as err:
            print(f"Skipped: {err}\n")
            skipped.append({"model": repo, "reason": str(err)})
            continue
        spec = kv_calc.kv_spec(cfg, repo)
        row = {
            "model": repo,
            "revision": revision,
            "kind": spec.kind,
            "layers": spec.layers,
            "cache_layers": spec.cache_layers,
            "elems_per_token_per_layer": spec.elems_per_token_per_layer,
            "bytes_per_token_bf16": spec.bytes_per_token(2),
            "bytes_per_token_fp8": spec.bytes_per_token(1),
            "state_bytes_per_sequence": spec.state_bytes(),
            "max_context": spec.max_context,
        }
        if "kv_lora_rank" in cfg and cfg["kv_lora_rank"] is not None:
            # What the same layers would cache if they stored full keys and values.
            row["bytes_per_token_bf16_if_cached_as_mha"] = (
                spec.cache_layers * kv_calc.mla_as_mha_elems_per_layer(cfg) * 2
            )
        if cfg.get("num_nextn_predict_layers"):
            row["note"] = (
                f"{cfg['num_nextn_predict_layers']} multi-token-prediction layer not counted; "
                "it adds one more cache layer only when used for speculative decoding"
            )
        rows.append(row)

    print(
        f"{'model':42} {'attention':27} {'cache layers':>12} {'per layer':>9} "
        f"{'BF16/token':>12} {'FP8/token':>11} {'fixed state':>12}"
    )
    for r in rows:
        print(
            f"{r['model']:42} {r['kind']:27} {r['cache_layers']:>5} of {r['layers']:<4} "
            f"{r['elems_per_token_per_layer']:>9,} "
            f"{r['bytes_per_token_bf16'] / KiB:>8.2f} KiB "
            f"{r['bytes_per_token_fp8'] / KiB:>7.2f} KiB "
            f"{r['state_bytes_per_sequence'] / MiB:>8.2f} MiB"
        )
    print("\n'per layer' counts the numbers one cache layer stores per token. 'fixed state' is")
    print("the linear-attention state each sequence keeps, whatever its length.")
    for r in rows:
        if "bytes_per_token_bf16_if_cached_as_mha" in r:
            full = r["bytes_per_token_bf16_if_cached_as_mha"]
            print(
                f"{r['model']}: caching full keys and values would take {full / KiB:,.0f} KiB "
                f"per token, {full / r['bytes_per_token_bf16']:.0f}x the latent cache."
            )
        if "note" in r:
            print(f"{r['model']}: {r['note']}.")

    # The course's check: Qwen3-8B caches 147,456 bytes (144 KiB) per token in BF16.
    qwen = next((r for r in rows if r["model"] == "Qwen/Qwen3-8B"), None)
    check = None
    if qwen is not None:
        check = {"expected_bytes": 147_456, "got_bytes": qwen["bytes_per_token_bf16"]}
        check["passed"] = check["got_bytes"] == check["expected_bytes"]
        verdict = "passed" if check["passed"] else "FAILED"
        print(
            f"\nCheck {verdict}: Qwen3-8B caches {check['got_bytes']:,} bytes per token in BF16 "
            f"(the course says {check['expected_bytes']:,})."
        )

    path = write_result(
        OUT / "step1_kv_per_token.json",
        {"step": "step1", "models": rows, "skipped": skipped, "check_qwen3_8b": check},
    )
    print(f"Wrote {path}")
    return 0 if check is not None and check["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
