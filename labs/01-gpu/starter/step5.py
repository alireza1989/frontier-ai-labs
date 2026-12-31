# Same as solution/step5.py: nothing to write in this file.
"""Step 5: the roofline sheet for one Qwen3-8B decoder layer on an H100.

Run with ./run.sh step5. It is arithmetic only, so it runs on any CPU in about a second and
needs no GPU; it belongs to Tier 1 because step 6 measures its predictions on an H100.

For prefill of 2,048 tokens and decode at batch 1, 8, 64 and 256 (2,048 tokens of context
per sequence), it counts each op's FLOPs and minimum bytes from configs/qwen3-8b.json
(roofline.py), predicts its time from the H100's datasheet peaks, and says whether it is
memory- or compute-bound. Writes step5_roofline.json and step5_roofline.png.

--check-hub downloads config.json from the Hub at the pinned commit and stops if it differs
from the copy in configs/.
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request

from flab import results_dir, write_result

from . import roofline

OUT = results_dir(__package__)


def check_hub() -> None:
    with urllib.request.urlopen(roofline.CONFIG_URL, timeout=30) as response:
        remote = response.read()
    local = roofline.CONFIG_PATH.read_bytes()
    if remote != local:
        raise SystemExit(f"configs/qwen3-8b.json differs from {roofline.CONFIG_URL}")
    print(f"configs/qwen3-8b.json matches {roofline.CONFIG_URL}")


def print_sheet(s: dict) -> None:
    print(f"\n{s['case']['name']} ({s['tokens']} rows through the matmuls)")
    print(f"  {'op':<15} {'GFLOP':>9} {'MB':>9} {'FLOP/B':>8} {'bound':>8} {'predicted us':>13}")
    for r in s["ops"]:
        print(
            f"  {r['op']:<15} {r['flops'] / 1e9:>9.3f} {r['bytes'] / 1e6:>9.2f} "
            f"{r['intensity']:>8.1f} {r['bound']:>8} {r['predicted_us']:>13.2f}"
        )
    print(
        f"  {'layer':<15} {s['flops'] / 1e9:>9.3f} {s['bytes'] / 1e6:>9.2f} "
        f"{s['intensity']:>8.1f} {s['bound']:>8} {s['predicted_us']:>13.2f}"
    )


def plot(sheets: list[dict], hw: roofline.Hardware, path) -> None:
    import matplotlib.pyplot as plt

    from flab import plot as fplot

    fplot.use_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    xs = [0.1 * 1.25**i for i in range(60)]
    ax.plot(xs, [min(hw.peak_flops, hw.bandwidth * x) / 1e12 for x in xs], color=fplot.INK)
    ax.axvline(hw.ridge, color=fplot.AXIS, linestyle=":", linewidth=1)
    ax.annotate(f"ridge {hw.ridge:.0f} FLOP/byte", (hw.ridge * 1.1, 2), fontsize=8)
    for i, s in enumerate(sheets):
        color = fplot.COLORS[i % len(fplot.COLORS)]
        mm = s["matmul_intensity"]
        ax.scatter([mm], [min(hw.peak_flops, hw.bandwidth * mm) / 1e12], color=color, marker="o")
        lay = s["intensity"]
        ax.scatter([lay], [min(hw.peak_flops, hw.bandwidth * lay) / 1e12], color=color, marker="x")
        # Labels sit below and to the right of each point, clear of the roof line.
        ax.annotate(
            s["case"]["name"],
            (mm, min(hw.peak_flops, hw.bandwidth * mm) / 1e12),
            xytext=(8, -12),
            textcoords="offset points",
            fontsize=7,
            color=color,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP per byte)")
    ax.set_ylabel("attainable TFLOP/s (roofline)")
    ax.set_title(f"One Qwen3-8B layer on the {hw.name} roofline")
    ax.text(
        0.01,
        0.97,
        "o matmuls only   x whole layer",
        transform=ax.transAxes,
        fontsize=8,
        va="top",
        color=fplot.INK_SECONDARY,
    )
    fplot.save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check-hub", action="store_true", help="compare the config with the Hub")
    parser.add_argument("--context", type=int, default=2048, help="tokens of context at decode")
    args = parser.parse_args()
    if args.check_hub:
        check_hub()

    shape = roofline.load_shape()
    hw = roofline.H100_SXM
    cases = roofline.standard_cases(context=args.context)
    sheets = [roofline.sheet(shape, c, hw) for c in cases]
    print(
        f"Qwen3-8B layer: {shape.layer_params / 1e6:.1f} M matmul weights, {hw.name} ridge "
        f"{hw.ridge:.0f} FLOP/byte ({hw.peak_flops / 1e12:.0f} TFLOP/s / "
        f"{hw.bandwidth / 1e12:.2f} TB/s)"
    )
    for s in sheets:
        print_sheet(s)
    print()
    sentences = [roofline.explain(s, hw) for s in sheets]
    for line in sentences:
        print(line)

    OUT.mkdir(parents=True, exist_ok=True)
    plot(sheets, hw, OUT / "step5_roofline.png")
    result = {
        "config": {
            "repo": roofline.CONFIG_REPO,
            "revision": roofline.CONFIG_REVISION,
            "sha256": hashlib.sha256(roofline.CONFIG_PATH.read_bytes()).hexdigest(),
        },
        "shape": shape.__dict__,
        "hardware": hw.__dict__ | {"ridge": hw.ridge},
        "bytes_per_number": roofline.BYTES,
        "decode_context": args.context,
        "cases": sheets,
        "sentences": sentences,
    }
    print(f"wrote {write_result(OUT / 'step5_roofline.json', result)}")


if __name__ == "__main__":
    main()
