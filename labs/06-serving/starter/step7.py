# Same as solution/step7.py: nothing to write in this file.
"""Step 7: speculative decoding. Serve Qwen3-8B on vLLM with no drafter, with an EAGLE-3
drafter and with n-gram (prompt lookup) speculation, keep 1 to 64 requests in flight, and find
the concurrency at which each stops making decoding faster.

Status: ran on 31 December 2026 on one H100 80 GB (results/step7_speculative.json and
results/step7/).

Run with ./run.sh step7 (vLLM only). `--plan` prints the runs and starts nothing.

Speculative decoding only pays when the drafts are accepted, and that depends on the text,
so this step sends real prompts as chat messages, greedy, with Qwen3's thinking off:

- chat: the first question of each of MT-Bench's 80 (HuggingFaceH4/mt_bench_prompts, pinned
  to a commit; downloaded into data/ the first time). Answers are new text, where an EAGLE
  drafter can guess and prompt lookup has little to copy.
- edit: six of this lab's own Tier 0 source files, each with the request to return the file
  with one comment added at the top. The answer copies the prompt almost word for word, the
  case prompt lookup is made for, and what a coding agent does when it rewrites a file.

The drafter is the one the brief names, RedHatAI/Qwen3-8B-speculator.eagle3, proposing 3
tokens a step. N-gram speculation uses the settings of vLLM's own example
(docs/features/speculative_decoding/n_gram.md at v0.36.0): 5 tokens, n-grams up to 4.

At each concurrency the step sends max(16, 2 x concurrency) requests, twice (two repeats on
the same server), and records the median TPOT, the throughput, and vLLM's own counts of
drafted and accepted tokens (`vllm:spec_decode_*` in /metrics). With greedy decoding a
drafter should not change the answer, so the step also records the share of answers that are
identical to the run without one. Results go to results/step7/, one file per configuration,
written after every measurement so a rerun resumes.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import urllib.request
from pathlib import Path

from flab import write_result

from .analysis import spec_crossover
from .engines import Server, with_knob
from .loadgen import Turn, metric_deltas, run_closed
from .tier1 import OUT, SMALL, load, stored

MT_BENCH = (
    "https://huggingface.co/datasets/HuggingFaceH4/mt_bench_prompts/resolve/"
    "e3a795c5e9a82ee40611c416b8a7786c73198991/raw/question.jsonl"
)
DATA = Path("data")
EDIT_FILES = [
    "step1.py",
    "agent_chat.py",
    "costmodel.py",
    "workloads.py",
    "mac_decode.py",
    "serving.py",
]
DRAFTER = "RedHatAI/Qwen3-8B-speculator.eagle3"
DRAFTER_REVISION = "1bd6def50bb39f63760358017b4ce070929a5fb7"
CONFIGS = {
    "none": None,
    "eagle3": {
        "method": "eagle3",
        "model": DRAFTER,
        "revision": DRAFTER_REVISION,
        "num_speculative_tokens": 3,
    },
    "ngram": {"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4},
}
CONCURRENCY = (1, 8) if SMALL else (1, 4, 8, 16, 32, 64)
MAX_TOKENS = {"chat": 128, "edit": 400} if SMALL else {"chat": 512, "edit": 1600}
REPEATS = 2
SPEC_COUNTERS = (
    "vllm:spec_decode_num_drafts_total",
    "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
)


def chat_prompts() -> list[str]:
    """MT-Bench's first-turn questions, downloaded once into data/."""
    path = DATA / "mt_bench_question.jsonl"
    if not path.is_file():
        DATA.mkdir(exist_ok=True)
        with urllib.request.urlopen(MT_BENCH, timeout=60) as r:
            path.write_bytes(r.read())
    return [json.loads(line)["prompt"][0] for line in path.read_text().splitlines() if line]


def edit_prompts() -> list[str]:
    """Ask for one of this lab's files back with a comment added: the answer copies the prompt."""
    out = []
    for name in EDIT_FILES:
        code = (Path("solution") / name).read_text()
        out.append(
            "Here is a Python file from a teaching repository.\n\n"
            f"```python\n{code}```\n\n"
            "Return the whole file with one change: add the line `# Reviewed.` at the very top. "
            "Change nothing else. Reply with the file only, in one Python code block."
        )
    return out


def prompt_sets() -> dict[str, list[str]]:
    sets = {"chat": chat_prompts(), "edit": edit_prompts()}
    return {k: v[:8] for k, v in sets.items()} if SMALL else sets


def turns_for(prompts: str, texts: list[str], n: int) -> list[Turn]:
    """`n` requests that cycle through the prompt set, named so the same request can be
    found in every configuration's results."""
    return [
        Turn(
            f"{prompts}-{i}",
            messages=[{"role": "user", "content": texts[i % len(texts)]}],
            max_tokens=MAX_TOKENS[prompts],
            ignore_eos=False,
        )
        for i in range(n)
    ]


def requests_at(concurrency: int) -> int:
    return max(4, concurrency) if SMALL else max(16, 2 * concurrency)


def config_path(config: str) -> Path:
    return OUT / "step7" / f"vllm-{config}.json"


def measure_point(server: Server, prompts: str, texts: list[str], c: int, rep: int) -> dict:
    turns = turns_for(prompts, texts, requests_at(c))
    before = server.metrics()
    records, wall = run_closed(server.base_url, turns, c)
    counters = metric_deltas(before, server.metrics())
    good = [r for r in records if r.ok]
    drafts = counters.get(SPEC_COUNTERS[0], 0.0)
    accepted = counters.get(SPEC_COUNTERS[2], 0.0)
    row = {
        "prompts": prompts,
        "concurrency": c,
        "repeat": rep,
        "requests": len(records),
        "errors": len(records) - len(good),
        # A drafter's step can emit several tokens in one streamed event; TPOT divides by the
        # server's token count, so it stays the time per token. One-token answers have none.
        "tpot_median_s": st.median(r.tpot for r in good if r.completion_tokens > 1),
        "ttft_median_s": st.median(r.ttft for r in good),
        "output_tokens": sum(r.completion_tokens for r in good),
        "throughput_tokens_per_s": sum(r.completion_tokens for r in good) / wall,
        "spec_counters": {k: counters.get(k, 0.0) for k in SPEC_COUNTERS},
        "mean_acceptance_length": 1 + accepted / drafts if drafts else None,
        "requests_detail": [r.compact() for r in sorted(records, key=lambda r: r.id)],
    }
    print(
        f"  {prompts} concurrency {c:3} repeat {rep}: TPOT median {row['tpot_median_s'] * 1000:.2f}"
        f" ms, {row['throughput_tokens_per_s']:.0f} tok/s, acceptance length "
        f"{row['mean_acceptance_length']}",
        flush=True,
    )
    return row


def point_key(row: dict) -> tuple:
    return row["prompts"], row["concurrency"], row["repeat"]


def answers(row: dict) -> dict[str, str]:
    """A hash of each answer's text, by request id."""
    return {d["id"]: d["text_sha1"] for d in row["requests_detail"] if d["error"] is None}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--plan", action="store_true", help="print what would run, start nothing")
    args = p.parse_args(argv)

    sets = None
    for config, spec in CONFIGS.items():
        path = config_path(config)
        rows = load(path)["points"] if stored(path) else []
        have = {point_key(r) for r in rows}
        todo = [
            (s, c, rep)
            for rep in range(REPEATS)
            for s in ("chat", "edit")
            for c in CONCURRENCY
            if (s, c, rep) not in have
        ]
        server = Server("vllm", with_knob("speculative", spec))
        print(f"{config}: {len(todo)} measurements to do. Server: {' '.join(server.cmd)}")
        if args.plan or not todo:
            continue
        sets = sets or prompt_sets()
        with server:
            info = server.info()
            run_closed(server.base_url, turns_for("chat", sets["chat"], 4), 4)  # warm-up
            for s, c, rep in todo:
                rows.append(measure_point(server, s, sets[s], c, rep))
                result = {"config": config, "speculative": spec, "server": info, "points": rows}
                write_result(path, result)
    if args.plan:
        return

    rows = []
    for config in CONFIGS:
        path = config_path(config)
        if not stored(path):
            print("some configurations are missing; rerun this step to finish them")
            return
        rows += [r | {"config": config} for r in load(path)["points"]]
    same: dict[str, list[bool]] = {}
    base = {point_key(r): answers(r) for r in rows if r["config"] == "none"}
    for r in rows:
        if r["config"] == "none":
            continue
        ref = base.get(point_key(r), {})
        pairs = [(a, ref[k]) for k, a in answers(r).items() if k in ref]
        key = f"{r['config']}, {r['prompts']}"
        same.setdefault(key, []).extend(a == b for a, b in pairs)
    out = {
        "configs": CONFIGS,
        "rows": [{k: v for k, v in r.items() if k != "requests_detail"} for r in rows],
        "crossover": spec_crossover(rows),
        "identical_answer_share": {k: sum(v) / len(v) for k, v in same.items() if v},
    }
    for key, d in out["crossover"].items():
        speedups = ", ".join(f"{p['concurrency']}: {p['speedup']:.2f}x" for p in d["points"])
        print(f"{key}: speedup by concurrency {speedups}; stops paying at {d['stops_paying_at']}")
    print(f"wrote {write_result(OUT / 'step7_speculative.json', out)}")
    draw(out, OUT / "step7_speculative.png")


def draw(out: dict, path) -> None:
    from flab import plot

    plot.use_style()
    fig, axes = plot.plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, prompts in zip(axes, ("chat", "edit"), strict=True):
        for color, config in zip(plot.COLORS, CONFIGS, strict=False):
            pick = [r for r in out["rows"] if r["config"] == config and r["prompts"] == prompts]
            cs = sorted({r["concurrency"] for r in pick})
            ys = [
                st.mean(r["tpot_median_s"] * 1000 for r in pick if r["concurrency"] == c)
                for c in cs
            ]
            ax.plot(cs, ys, marker="o", color=color, label=config)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("requests in flight")
        ax.set_ylabel("median TPOT (ms)")
        ax.set_title(f"{prompts} prompts", fontsize=10)
        ax.legend(fontsize=8)
    plot.save(fig, path)


if __name__ == "__main__":
    main()
