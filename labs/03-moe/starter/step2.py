# Same as solution/step2.py: nothing to write in this file.
"""Step 2: record the experts OLMoE-1B-7B chooses for every token, in every layer.

Run with ./run.sh step2 on a Mac with Apple silicon. Writes step2_routing.json and
step2_load.png.

1. Model: OLMoE-1B-7B-0924 (16 layers, 64 experts per layer, 8 per token), converted
   once to MLX's 4-bit format with mlx-lm's converter (routing.py). The first run
   downloads the original weights, 13.8 GB.
2. Hooks: every layer's router is wrapped by a recorder that keeps the 8 experts it
   chooses for each token, and also the 8 the original bfloat16 router would choose
   from the same input.
3. Text: 8 windows of 512 tokens from each of step 3's four domains (code, English,
   German, math), 16,384 tokens in all.

Checks: every token logs 16 x 8 = 128 expert ids, 8 different ones in each layer. In a
perfectly balanced layer each expert would get 8 / 64 = 1/8 of the tokens; the shares
in every layer must average exactly 1/8 (they add up to 8), and the step reports how
far the busiest and idlest experts are from it.
"""

from __future__ import annotations

import os
import time

import numpy as np

from flab import plot, results_dir, write_result

from . import corpus, routing
from .analysis import agreement, usage

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"
WINDOW = 64 if SMALL else 512
WINDOWS_PER_DOMAIN = 1 if SMALL else 8
BATCH = 8
EXAMPLE = "def add(a, b):\n    return a + b\n\nThe cat sat on the mat. Die Katze saß."


def figure(load: np.ndarray, top_k: int, path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    plot.use_style()
    balanced = top_k / load.shape[1]
    lim = np.log2(1 / balanced)  # a share of 1 is the most an expert can get
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [3, 1]})
    ratio = np.clip(np.log2(np.maximum(load, 1e-9) / balanced), -lim, lim)
    im = left.imshow(
        ratio, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim)
    )
    left.set_xlabel("expert")
    left.set_ylabel("layer")
    left.set_yticks(range(load.shape[0]))
    left.tick_params(axis="y", labelsize=7)
    left.set_title("Share of tokens per expert, against balanced")
    left.grid(False)
    fig.colorbar(im, ax=left, label="log2(share / balanced): red busier, blue idler")
    layers = np.arange(load.shape[0])
    right.plot(load.max(axis=1), layers, marker="o", label="busiest expert")
    right.plot(load.min(axis=1), layers, marker="o", label="idlest expert")
    right.axvline(balanced, color=plot.INK_SECONDARY, linestyle="--", linewidth=1, label="balanced")
    right.set_yticks(layers)
    right.tick_params(axis="y", labelsize=7)
    right.invert_yaxis()
    right.set_xlim(0, None)
    right.set_xlabel("share of tokens")
    right.set_ylabel("layer")
    right.set_title("Busiest and idlest expert")
    right.legend(loc="center")
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


def main() -> int:
    started = time.perf_counter()
    print(
        "Loading a tiny random OLMoE."
        if SMALL
        else "Loading the 4-bit model (converted on the first run)."
    )
    converting = not SMALL and not (routing.MLX_MODEL / "config.json").exists()
    model, tokenizer = routing.load_model(SMALL)
    load_seconds = time.perf_counter() - started
    load_memory = routing.peak_memory_gb(reset=True)
    print(
        f"  Loaded in {load_seconds:.0f} s{', converting it first' if converting else ''}; "
        f"MLX held at most {load_memory:.1f} GB."
    )
    from mlx_lm.utils import compute_bits_per_weight

    bits = compute_bits_per_weight(model)  # mlx-lm's own count, scales and offsets included
    # The original bfloat16 routers; a small run's random model is not quantized, so
    # there its own routers stand in.
    references = routing.router_weights(model) if SMALL else routing.original_routers()
    logs = routing.install_recorders(model, references)
    cfg = model.args
    layers, n_experts, k = cfg.num_hidden_layers, cfg.num_experts, cfg.num_experts_per_tok

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    docs = {d: corpus.load_documents(d) for d in corpus.DOMAINS}
    seps = {d: corpus.separator(d) for d in corpus.DOMAINS}
    windows = corpus.build(docs, seps, encode, WINDOW, WINDOWS_PER_DOMAIN)
    all_windows = np.concatenate([windows[d] for d in corpus.DOMAINS])
    print(f"Routing {all_windows.size:,} tokens ({WINDOWS_PER_DOMAIN} windows per domain).")
    run = routing.record(model, logs, all_windows, BATCH)
    experts = run["experts"]
    print(f"  {run['tokens_per_second']:,.0f} tokens per second.")

    # Check 1: 16 x 8 ids per token, 8 different ones in each layer, all valid.
    per_token = experts.shape[1] * experts.shape[2]
    ordered = np.sort(experts, axis=-1)
    distinct = bool((ordered[..., 1:] != ordered[..., :-1]).all())
    valid = int(experts.max()) < n_experts
    ids_ok = per_token == layers * k and distinct and valid
    # Check 2: shares average 1/8 in every layer.
    load = usage(experts, n_experts)
    balanced = k / n_experts
    mean_ok = bool(np.allclose(load.mean(axis=1), balanced))
    quant = agreement(experts, run["reference_experts"])

    # One short text, token by token, for the README: which experts layers 0 and 15 chose.
    ids = encode(EXAMPLE)
    one = routing.record(model, logs, np.asarray([ids]), 1)["experts"]
    example = [
        {
            "token": tokenizer.decode([t]),
            "layer_0": one[i, 0].tolist(),
            f"layer_{layers - 1}": one[i, -1].tolist(),
        }
        for i, t in enumerate(ids)
    ]

    print(
        f"\nCheck {'passed' if ids_ok else 'FAILED'}: every token logged {per_token} expert ids "
        f"({layers} layers x {k}), {k} different ones per layer, all below {n_experts}."
    )
    print(
        f"Check {'passed' if mean_ok else 'FAILED'}: in every layer the {n_experts} experts' "
        f"shares average {balanced:.4f} = {k}/{n_experts}."
    )
    print(f"\n{'layer':>5} {'idlest':>7} {'busiest':>8} {'MaxVio':>7}")
    maxvio = (load.max(axis=1) - balanced) / balanced
    for layer in range(layers):
        print(
            f"{layer:>5} {load[layer].min():>7.4f} {load[layer].max():>8.4f} {maxvio[layer]:>7.2f}"
        )
    print(
        f"\n4-bit router against the original bfloat16 router, on the same inputs: "
        f"{quant['overlap']:.1%} of the 8 experts in common, the same 8 for "
        f"{quant['same_set']:.1%} of token-layers."
    )

    figure(load, k, OUT / "step2_load.png")
    path = write_result(
        OUT / "step2_routing.json",
        {
            "step": "03-moe step2",
            "model": routing.MODEL,
            "revision": routing.REVISION,
            "quantization": "mlx-lm convert -q: 4 bits, groups of 64, routers included",
            "checks": {"128_ids_per_token": ids_ok, "shares_average_1_8": mean_ok},
            "tokens": int(len(experts)),
            "tokens_per_domain": {d: int(windows[d].size) for d in corpus.DOMAINS},
            "ids_per_token": per_token,
            "load": load.tolist(),
            "max_violation_per_layer": maxvio.tolist(),
            "min_share_per_layer": load.min(axis=1).tolist(),
            "max_share_per_layer": load.max(axis=1).tolist(),
            "experts_never_chosen": int((load == 0).sum()),
            "router_quantization": quant,
            "example": example,
            "tokens_per_second": run["tokens_per_second"],
            "bits_per_weight": bits,
            "converted_in_this_run": converting,
            "conversion": routing.conversion_info(),
            "load_seconds": load_seconds,
            "peak_memory_gb_loading": load_memory,
            "peak_memory_gb_routing": routing.peak_memory_gb(),
            "seconds": time.perf_counter() - started,
            "settings": {
                "window": WINDOW,
                "windows_per_domain": WINDOWS_PER_DOMAIN,
                "batch": BATCH,
            },
        },
    )
    print(f"Wrote {path}")
    return 0 if SMALL or (ids_ok and mean_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
