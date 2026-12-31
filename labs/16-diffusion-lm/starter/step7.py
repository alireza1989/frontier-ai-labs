# Same as solution/step7.py: nothing to write in this file.
"""Step 7: find the batch size at which the AR server's throughput overtakes each dLLM's.

Run with ./run.sh step7 on a machine with an NVIDIA GPU. run.sh calls this with `--model llada`
and `--model dream` in tier1/, `--model qwen` in tier1-vllm/, then `--report`.

Each model answers the first 64 GSM8K problems at batch sizes 1, 2, 4, 8, 16 and 32 (`--batches=...`
changes the list; 64 needs more memory than an A100 with 40 GB has for LLaDA). The dLLMs use
Fast-dLLM's main setting (dual cache, blocks of 32, threshold 0.9); Qwen2.5 runs in vLLM. Throughput
is measure.throughput for all three: the tokens generated over the whole batch, up to and
including each answer's stop token, divided by the seconds from the prompts going in to the last
answer coming out (the brief's check).

Writes one file per model and batch size to results/step7/ and skips those that exist;
`--report` writes results/step7_crossover.json and step7_crossover.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from flab import results_dir, write_result

from . import bench, gsm8k, measure

OUT = results_dir(__package__)
UNITS = OUT / "step7"
LOGS = Path("outputs") / "logs"
N = 64
BATCHES = (1, 2, 4, 8, 16, 32)


def run_dllm(name: str, batches: list[int]) -> None:
    from . import fastdllm

    todo = [(b, measure.unit_path(UNITS, name, None, b)) for b in batches]
    todo = [t for t in todo if not measure.skip(t[1])]
    if not todo:
        return
    problems = gsm8k.load_problems(N)
    wrapper = fastdllm.load(name)
    for batch, path in todo:
        fastdllm.warm_up(wrapper, problems, bench.settings(measure.DEFAULT), batch)
        bench.dllm_unit(wrapper, name, problems, measure.DEFAULT, batch, path)


def run_ar(batches: list[int]) -> None:
    todo = [(b, measure.unit_path(UNITS, measure.AR, None, b)) for b in batches]
    todo = [t for t in todo if not measure.skip(t[1])]
    if not todo:
        return
    problems = gsm8k.load_problems(N)
    with bench.ar_server(LOGS / "step7_vllm.log") as server:
        bench.warm_up_ar(server)
        for batch, path in todo:
            bench.ar_unit(server, problems, batch, path)


def report() -> None:
    units = measure.read_units(UNITS)
    if not units:
        raise SystemExit(f"no results in {UNITS}; run the models first")
    formats = measure.check_formats(units, gsm8k.expected_fingerprint)
    tps: dict[str, dict[int, float]] = {}
    acc: dict[str, dict[int, float]] = {}
    for u in units:
        tps.setdefault(u["model"], {})[u["batch_size"]] = measure.throughput(u["waves"])
        acc.setdefault(u["model"], {})[u["batch_size"]] = u["summary"]["accuracy"]
    crossovers = {}
    if measure.AR in tps:
        for name in measure.DLLMS:
            if name in tps:
                crossovers[name] = measure.crossover(tps[measure.AR], tps[name])
                print(f"{name}: {crossovers[name]}")
    for model, by_batch in tps.items():
        line = ", ".join(f"{b}: {v:.0f}" for b, v in sorted(by_batch.items()))
        print(f"{model:6s} tokens/s by batch size: {line}")
    result = {
        "problems": N,
        "dllm_setting": measure.DEFAULT,
        **formats,
        "tokens_per_second": {m: dict(sorted(v.items())) for m, v in tps.items()},
        "accuracy": {m: dict(sorted(v.items())) for m, v in acc.items()},
        "crossover": crossovers,
    }
    plot(tps, crossovers, OUT / "step7_crossover.png")
    print(f"wrote {write_result(OUT / 'step7_crossover.json', result)}")
    if formats["mismatched"]:
        raise SystemExit(f"another prompt or answer check in: {formats['mismatched']}")


def plot(tps: dict, crossovers: dict, path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    from flab import plot as fplot

    fplot.use_style()
    fig, ax = plt.subplots()
    for i, model in enumerate(measure.MODELS):
        if model in tps:
            sizes = sorted(tps[model])
            ax.plot(
                sizes,
                [tps[model][b] for b in sizes],
                "o-",
                color=fplot.COLORS[i],
                label=measure.LABELS[model],
            )
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_yscale("log")
    ax.set_xlabel("batch size (requests at once)")
    ax.set_ylabel("generated tokens per second, whole batch")
    if crossovers and not any(c["dllm_ahead_at_smallest"] for c in crossovers.values()):
        title = "AR ahead at every batch size tried"
    elif crossovers:
        title = "AR overtakes at batch " + ", ".join(
            f"{measure.LABELS[m].split('-')[0]}: {c['ar_overtakes_at']}"
            for m, c in crossovers.items()
        )
    else:
        title = "Throughput by batch size"
    ax.set_title(title)
    ax.legend(fontsize=8)
    fplot.save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=measure.MODELS)
    parser.add_argument("--report", action="store_true", help="combine the result files and plot")
    parser.add_argument(
        "--batches",
        type=lambda text: [int(b) for b in text.split(",")],
        default=list(BATCHES),
        help="batch sizes, comma-separated, for example --batches=1,2,4,8,16,32,64",
    )
    args = parser.parse_args()
    if args.report:
        report()
    elif args.model == measure.AR:
        run_ar(args.batches)
    elif args.model:
        run_dllm(args.model, args.batches)
    else:
        parser.error("give --model or --report")


if __name__ == "__main__":
    main()
