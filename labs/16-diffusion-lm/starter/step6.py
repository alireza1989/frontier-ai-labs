# Same as solution/step6.py: nothing to write in this file.
"""Step 6: map accuracy against throughput on 200 GSM8K problems, at batch sizes 1 and 32.

Run with ./run.sh step6 on a machine with an NVIDIA GPU. run.sh calls this with `--model llada`
and `--model dream` in tier1/, `--model qwen` in tier1-vllm/, then `--report`.

The dLLMs sweep Fast-dLLM's two settings with the dual cache: the confidence threshold (0.5, 0.7,
0.9, 0.95, 1.0) at blocks of 32 tokens, and the block size (8, 16, 64) at threshold 0.9. Qwen2.5
runs once per batch size, greedy, in vLLM, at most 256 tokens like the dLLMs, which cuts off
many of its answers (the README has the numbers).

Batch 32 runs all 200 problems; batch 1 runs the first 50 by default (`--batch1-n=200` for all),
because 200 problems one at a time for all eight settings of two models would take several more
hours. The plot puts each setting's accuracy on all 200 problems (from batch 32) against its
throughput at each batch size. The padding is masked, but the answers still differ between the
batch sizes (bfloat16 rounding differs between the runs), so the report counts how many batch-1
replies match the batch-32 ones and gives the batch-32 accuracy on the same 50 problems.

Writes one file per model, setting and batch size to results/step6/ and skips those that exist;
`--report` writes results/step6_frontier.json and step6_frontier.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from flab import results_dir, write_result

from . import bench, gsm8k, measure

OUT = results_dir(__package__)
UNITS = OUT / "step6"
LOGS = Path("outputs") / "logs"
N = 200
BATCHES = (1, 32)


def problems_for(batch: int, batch1_n: int) -> list[dict]:
    problems = gsm8k.load_problems(N)
    return problems[:batch1_n] if batch == 1 else problems


def run_dllm(name: str, batch1_n: int) -> None:
    from . import fastdllm

    todo = [
        (setting, batch, measure.unit_path(UNITS, name, measure.label(setting), batch))
        for setting in measure.grid()
        for batch in BATCHES
    ]
    todo = [t for t in todo if not measure.skip(t[2])]
    if not todo:
        return
    wrapper = fastdllm.load(name)
    for batch in BATCHES:
        fastdllm.warm_up(
            wrapper, problems_for(32, batch1_n), bench.settings(measure.DEFAULT), batch
        )
    for setting, batch, path in todo:
        bench.dllm_unit(wrapper, name, problems_for(batch, batch1_n), setting, batch, path)


def run_ar(batch1_n: int) -> None:
    todo = [(b, measure.unit_path(UNITS, measure.AR, "vllm", b)) for b in BATCHES]
    todo = [t for t in todo if not measure.skip(t[1])]
    if not todo:
        return
    with bench.ar_server(LOGS / "step6_vllm.log") as server:
        bench.warm_up_ar(server)
        for batch, path in todo:
            bench.ar_unit(server, problems_for(batch, batch1_n), batch, path)


def report() -> None:
    units = measure.read_units(UNITS)
    if not units:
        raise SystemExit(f"no results in {UNITS}; run the models first")
    formats = measure.check_formats(units, gsm8k.expected_fingerprint)
    by_key = {(u["model"], u["label"], u["batch_size"]): u for u in units}
    rows = []
    for (model, label, batch), u in sorted(by_key.items()):
        full = by_key.get((model, label, 32))
        row = {
            "model": model,
            "setting": label,
            "batch_size": batch,
            "problems": u["summary"]["problems"],
            "accuracy": u["summary"]["accuracy"],
            "tokens_per_second": u["summary"]["tokens_per_second"],
            "mean_tokens": u["summary"]["mean_tokens"],
            "truncated": u["summary"]["truncated"],
            "accuracy_200": full["summary"]["accuracy"] if full else None,
        }
        if batch == 1 and full:
            ids = {r["id"] for r in u["records"]}
            big = {r["id"]: r for r in full["records"] if r["id"] in ids}
            row["same_reply_as_batch_32"] = sum(
                r["reply"] == big[r["id"]]["reply"] for r in u["records"]
            )
            row["accuracy_32_on_these"] = sum(big[i]["correct"] for i in ids) / len(ids)
        rows.append(row)
        print(
            f"{model:6s} {label:16s} batch {batch:3d}: accuracy {row['accuracy']:.3f} "
            f"on {row['problems']}, {row['tokens_per_second']:.1f} tokens/s"
        )
    result = {
        "problems": N,
        **formats,
        "rows": rows,
    }
    plot(rows, OUT / "step6_frontier.png")
    print(f"wrote {write_result(OUT / 'step6_frontier.json', result)}")
    if formats["mismatched"]:
        raise SystemExit(f"another prompt or answer check in: {formats['mismatched']}")


def plot(rows: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter

    from flab import plot as fplot

    fplot.use_style()
    ar_label = measure.LABELS[measure.AR]
    ar_full = [r for r in rows if r["model"] == measure.AR and r["batch_size"] == 32]
    if ar_full:
        cut, n = ar_full[0]["truncated"], ar_full[0]["problems"]
        ar_label += f", {cut} of {n} cut off at {measure.GEN_LENGTH} tokens"
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5), sharey=True)
    for ax, batch in zip(axes, BATCHES, strict=True):
        for i, model in enumerate(measure.MODELS):
            pts = [
                r
                for r in rows
                if r["model"] == model
                and r["batch_size"] == batch
                and r["accuracy_200"] is not None
            ]
            if not pts:
                continue
            color = fplot.COLORS[i]
            if model == measure.AR:
                ax.scatter(
                    [p["tokens_per_second"] for p in pts],
                    [p["accuracy_200"] for p in pts],
                    marker="*",
                    s=160,
                    color=color,
                    label=ar_label,
                )
                continue
            sweep = sorted(
                (p for p in pts if "-b32-" in p["setting"]), key=lambda p: p["tokens_per_second"]
            )
            ax.plot(
                [p["tokens_per_second"] for p in sweep],
                [p["accuracy_200"] for p in sweep],
                "o-",
                color=color,
                label=f"{measure.LABELS[model]}, threshold sweep (block 32)",
            )
            for k, p in enumerate(sweep):  # labels alternate above and below the line
                ax.annotate(
                    p["setting"].split("-")[-1],
                    (p["tokens_per_second"], p["accuracy_200"]),
                    fontsize=7,
                    color=color,
                    xytext=(3, 4) if k % 2 == 0 else (3, -10),
                    textcoords="offset points",
                )
            blocks = [p for p in pts if "-b32-" not in p["setting"]]
            ax.scatter(
                [p["tokens_per_second"] for p in blocks],
                [p["accuracy_200"] for p in blocks],
                marker="s",
                color=color,
                facecolors="none",
                label=f"{measure.LABELS[model]}, block 8, 16, 64 (t0.9)",
            )
            for p in blocks:
                ax.annotate(
                    p["setting"].split("-")[1],
                    (p["tokens_per_second"], p["accuracy_200"]),
                    fontsize=7,
                    color=color,
                    xytext=(-4, 4),
                    ha="right",
                    textcoords="offset points",
                )
        ax.set_xscale("log")
        low, high = ax.get_xlim()
        ticks = [10, 20, 30, 50, 70, 100, 200, 300, 500, 1000, 2000, 3000]
        ax.set_xticks([t for t in ticks if low <= t <= high])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("generated tokens per second, whole batch")
        ax.set_title(f"Batch size {batch}")
    axes[0].set_ylabel(f"GSM8K accuracy, first {N} test problems")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fplot.save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=measure.MODELS)
    parser.add_argument("--report", action="store_true", help="combine the result files and plot")
    parser.add_argument("--batch1-n", type=int, default=50, help="problems to run at batch 1")
    args = parser.parse_args()
    if args.report:
        report()
    elif args.model == measure.AR:
        run_ar(args.batch1_n)
    elif args.model:
        run_dllm(args.model, args.batch1_n)
    else:
        parser.error("give --model or --report")


if __name__ == "__main__":
    main()
