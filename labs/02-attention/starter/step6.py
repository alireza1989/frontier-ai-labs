# Same as solution/step6.py: nothing to write in this file.
"""Step 6: measure effective context with a RULER subset and NoLiMa at 8k, 32k and 128k.

Run with ./run.sh step6 on a Linux machine with one H100 (80 GB), after step 4 or on its own.
For each model it starts one vLLM server with --max-model-len 131072 and a BF16 KV cache, and
scores two benchmarks (longctx.py):

- RULER, four synthetic tasks, 20 items each: baseline at 4,096 tokens (RULER's shortest
  standard length), then 8k, 32k and 128k.
- NoLiMa, its 58 needle and question pairs: baseline at 1,024 tokens (one of NoLiMa's own
  base lengths), then 8k, 32k and 128k.

The baseline of each benchmark is scored first, on the same items as the long runs. The
effective context is the longest length at which accuracy stays at or above 85% of the
baseline (longctx.effective_context).

Every (model, benchmark, length) is saved to step6/<model>/<benchmark>-<length>.json as soon as
it is scored, so after a spot machine was taken back the same command carries on, and a model
whose cells are all done doesn't start a server. At the end, step6_effective_context.json has
the table and step6_accuracy.png the chart. The server's startup numbers go to
step6/<model>/server.json; step 5 uses them for its BF16-cache comparison.

  ./run.sh step6                        both models
  ./run.sh step6 --model qwen3-8b       one model
"""

from __future__ import annotations

import argparse
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from flab import write_result

from . import longctx
from .client import chat, count_chat_tokens
from .serve import Server, ServerConfig, ensure_env
from .tier1 import BY_KEY, MODELS, OUT, SMALL, STEP6_KV_DTYPE, Model, done, length_axis, load

DIR = OUT / "step6"
TESTED = (2048, 4096, 8192) if SMALL else (8192, 32768, 131072)
BASELINE = {"ruler": 1024, "nolima": 512} if SMALL else {"ruler": 4096, "nolima": 1024}
RULER_ITEMS = 2 if SMALL else 20  # per task
NOLIMA_ITEMS = 4 if SMALL else None  # None: all 58 tests
SERVER_LEN = max(TESTED)
IN_FLIGHT = 16  # requests the client keeps in flight; the server schedules them
BENCHES = ("ruler", "nolima")


def cell_path(model_key: str, bench: str, length: int) -> Path:
    return DIR / model_key / f"{bench}-{length}.json"


def lengths(bench: str) -> list[int]:
    """Baseline first, then the tested lengths, shortest first."""
    return [BASELINE[bench], *TESTED]


def items_for(bench: str) -> list[longctx.Item]:
    if bench == "ruler":
        return [it for t in longctx.RULER_TASKS for it in longctx.ruler_items(t, RULER_ITEMS)]
    needle_set, _ = longctx.nolima_data()
    return longctx.nolima_items(longctx.nolima_tests(needle_set), NOLIMA_ITEMS)


def messages_fn(item: longctx.Item):
    if item.bench == "ruler":
        return lambda n: longctx.ruler_messages(item, n)
    _, books = longctx.nolima_data()
    return lambda n: longctx.nolima_messages(item, n, books)


def run_item(base: str, model: Model, item: longctx.Item, length: int, n0: int) -> dict:
    """Fit the item to `length` with the server's tokenizer, ask it, and score the answer."""
    render = messages_fn(item)
    target = length - item.max_tokens

    def count(n: int) -> int:
        return count_chat_tokens(base, model.key, render(n), model.chat_kwargs)

    n, tokens = longctx.fit(count, target, n0)
    reply = chat(base, model.key, render(n), item.max_tokens, model.chat_kwargs)
    return {
        "id": item.id,
        "task": item.task,
        "haystack_units": n,
        "prompt_tokens": tokens,
        "usage_prompt_tokens": reply["usage"].get("prompt_tokens"),
        "expected": item.answers,
        "answer": reply["text"][:300],
        "score": longctx.score(item, reply["text"]),
    }


def run_cell(base: str, model: Model, bench: str, length: int) -> dict:
    """Score every item of one benchmark at one length."""
    items = items_for(bench)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    # A first guess at the haystack size for each task, from its first item; the others start
    # from there and usually need one or two counts.
    guesses: dict[str, int] = {}
    first_of_task: dict[str, longctx.Item] = {}
    for it in items:
        key = it.task if bench == "ruler" else "nolima"
        first_of_task.setdefault(key, it)
    for key, it in first_of_task.items():
        unit_guess = 40 if bench == "ruler" else 30  # tokens per unit, roughly
        render = messages_fn(it)
        n, _ = longctx.fit(
            lambda n, r=render: count_chat_tokens(base, model.key, r(n), model.chat_kwargs),
            length - it.max_tokens,
            max(1, length // unit_guess),
        )
        guesses[key] = n

    def one(it: longctx.Item) -> dict:
        key = it.task if bench == "ruler" else "nolima"
        try:
            return run_item(base, model, it, length, guesses[key])
        except (RuntimeError, OSError, ValueError) as err:
            # Recorded and left out of the accuracy; the summary's check fails if any.
            return {"id": it.id, "task": it.task, "error": str(err)[:300], "score": None}

    with ThreadPoolExecutor(IN_FLIGHT) as pool:
        rows = list(pool.map(one, items))
    scored = [r for r in rows if r["score"] is not None]
    by_task: dict[str, list[float]] = {}
    for r in scored:
        task = r["task"] if bench == "ruler" else r["task"].split("_")[-1]  # NoLiMa: question type
        by_task.setdefault(task, []).append(r["score"])
    accuracy = 100 * sum(r["score"] for r in scored) / len(scored) if scored else 0.0
    # The prompt length the server reports for the chat request should be the one counted with
    # /tokenize while fitting; a difference means the two endpoints built different prompts.
    mismatches = sum(1 for r in scored if r["usage_prompt_tokens"] != r["prompt_tokens"])
    return {
        "step": "step6",
        "model": model.key,
        "benchmark": bench,
        "length": length,
        "baseline": length == BASELINE[bench],
        "started_at": started,
        "items": rows,
        "n_items": len(rows),
        "n_errors": len(rows) - len(scored),
        "prompt_length_mismatches": mismatches,
        "accuracy": accuracy,
        "accuracy_by_task": {k: 100 * sum(v) / len(v) for k, v in sorted(by_task.items())},
    }


def summarize(cells: dict[tuple[str, str, int], dict]) -> dict:
    """Accuracy per (model, benchmark, length), and the effective context with its checks."""
    rows, effective, checks = [], [], {}
    for model in MODELS:
        for bench in BENCHES:
            base_cell = cells.get((model.key, bench, BASELINE[bench]))
            tested = {
                L: cells[(model.key, bench, L)] for L in TESTED if (model.key, bench, L) in cells
            }
            for L in lengths(bench):
                c = cells.get((model.key, bench, L))
                if c:
                    rows.append(
                        {
                            "model": model.key,
                            "benchmark": bench,
                            "length": L,
                            "baseline": c["baseline"],
                            "accuracy": c["accuracy"],
                            "n_items": c["n_items"],
                            "accuracy_by_task": c["accuracy_by_task"],
                        }
                    )
            if base_cell is None:
                continue
            base_ids = [r["id"] for r in base_cell["items"]]
            same_items = all([r["id"] for r in c["items"]] == base_ids for c in tested.values())
            base_first = all(base_cell["started_at"] <= c["started_at"] for c in tested.values())
            checks[f"{model.key}/{bench}"] = {
                "baseline_scored_first": base_first,
                "same_items_at_every_length": same_items,
                "no_failed_requests": all(
                    c.get("n_errors", 0) == 0 for c in [base_cell, *tested.values()]
                ),
            }
            eff = longctx.effective_context(
                base_cell["accuracy"], {L: c["accuracy"] for L, c in tested.items()}
            )
            effective.append(
                {
                    "model": model.key,
                    "benchmark": bench,
                    "baseline_length": BASELINE[bench],
                    "baseline_accuracy": base_cell["accuracy"],
                    "lengths_tested": sorted(tested),
                    **eff,
                }
            )
    return {"rows": rows, "effective": effective, "checks": checks}


def draw(rows: list[dict], effective: list[dict], path: Path) -> None:
    """One panel per benchmark: accuracy against length, a line per model, and each model's
    85%-of-baseline threshold as a dotted line."""
    import matplotlib.pyplot as plt

    from flab import plot

    plot.use_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    for ax, bench, title in zip(axes, BENCHES, ("RULER subset", "NoLiMa"), strict=True):
        for color, model in zip(plot.COLORS, MODELS, strict=False):
            mine = sorted(
                (r for r in rows if r["model"] == model.key and r["benchmark"] == bench),
                key=lambda r: r["length"],
            )
            if not mine:
                continue
            ax.plot(
                [r["length"] for r in mine],
                [r["accuracy"] for r in mine],
                "o-",
                color=color,
                label=model.label,
            )
            eff = next(
                (e for e in effective if e["model"] == model.key and e["benchmark"] == bench), None
            )
            if eff:
                ax.axhline(eff["threshold"], color=color, linestyle=":", linewidth=1.2)
        ticks = lengths(bench)
        length_axis(ax, ticks)
        ax.set_xlabel("context length (tokens); the first point is the baseline")
        ax.set_title(title)
        ax.legend()
    axes[0].set_ylabel("accuracy (%); dotted: 85% of the baseline")
    axes[0].set_ylim(0, 105)
    plot.save(fig, path)


def main(argv: list[str] | None = None) -> int:
    global RULER_ITEMS
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=sorted(BY_KEY), action="append")
    parser.add_argument(
        "--ruler-items",
        type=int,
        help=f"items per RULER task (default {RULER_ITEMS}); fewer saves GPU time. Cells already "
        "scored with another number stay, and the same-items check then fails for them.",
    )
    args = parser.parse_args(argv)
    if args.ruler_items:
        RULER_ITEMS = args.ruler_items
    models = [BY_KEY[k] for k in args.model] if args.model else list(MODELS)

    ensure_env()
    longctx.nolima_data()  # download before the server holds the GPU
    failures = []
    for model in models:
        todo = [(b, L) for b in BENCHES for L in lengths(b) if not done(cell_path(model.key, b, L))]
        if not todo:
            continue
        cfg = ServerConfig(model, SERVER_LEN, STEP6_KV_DTYPE)
        try:
            with Server(cfg) as server:
                server_path = DIR / model.key / "server.json"
                if not server_path.is_file():
                    write_result(server_path, {"step": "step6", "server": server.info()})
                for bench, length in todo:
                    print(f"  {model.key} {bench} at {length} tokens", flush=True)
                    cell = run_cell(server.base_url, model, bench, length)
                    path = write_result(cell_path(model.key, bench, length), cell)
                    acc, n_items = cell["accuracy"], cell["n_items"]
                    print(f"  accuracy {acc:.1f}% on {n_items} items; wrote {path}", flush=True)
        except Exception as err:  # any failure: report it and go on with the next model
            traceback.print_exc()
            failures.append({"server": cfg.label(), "error": str(err)})
            print(f"  {cfg.label()} failed: {err}; going on with the next model", flush=True)

    cells = {}
    for model in MODELS:
        for bench in BENCHES:
            for L in lengths(bench):
                p = cell_path(model.key, bench, L)
                if p.is_file():
                    cells[(model.key, bench, L)] = load(p)
    if not cells:
        print("Nothing was scored; nothing to summarize.")
        return 1
    table = summarize(cells)

    print(
        f"\n{'model':12} {'benchmark':9} "
        + " ".join(f"{'base' if i == 0 else L:>7}" for i, L in enumerate([0, *TESTED]))
    )
    for model in MODELS:
        for bench in BENCHES:
            accs = []
            for L in lengths(bench):
                c = cells.get((model.key, bench, L))
                accs.append(f"{c['accuracy']:>6.1f}%" if c else f"{'-':>7}")
            print(f"{model.key:12} {bench:9} " + " ".join(accs))
    for e in table["effective"]:
        eff = e["effective"]
        said = e.get("note") or (
            f"at least {eff:,}"
            if e["holds_at_all"]
            else f"{eff:,}"
            if eff
            else f"below {TESTED[0]:,}"
        )
        print(
            f"Effective context, {e['model']} on {e['benchmark']}: {said} tokens "
            f"(threshold {e['threshold']:.1f}%)"
        )
    checks_ok = all(all(v.values()) for v in table["checks"].values()) and bool(table["checks"])
    print(f"Check (baseline first, on the same items): {'passed' if checks_ok else 'FAILED'}")

    OUT.mkdir(parents=True, exist_ok=True)
    draw(table["rows"], table["effective"], OUT / "step6_accuracy.png")
    path = write_result(
        OUT / "step6_effective_context.json",
        {
            "step": "step6",
            "server_max_model_len": SERVER_LEN,
            "kv_cache_dtype": STEP6_KV_DTYPE,
            "baseline_lengths": BASELINE,
            "tested_lengths": list(TESTED),
            "ruler_tasks": list(longctx.RULER_TASKS),
            "ruler_items_per_task": RULER_ITEMS,
            "nolima_revision": longctx.NOLIMA_REVISION,
            "threshold_ratio": 0.85,
            "failures_this_run": failures,
            **table,
        },
    )
    print(f"Wrote {path} and {OUT / 'step6_accuracy.png'}")
    return 0 if checks_ok and not failures else 1


if __name__ == "__main__":
    sys.exit(main())
