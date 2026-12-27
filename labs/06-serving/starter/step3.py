# Same as solution/step3.py: nothing to write in this file.
"""Step 3: serve a small model locally and measure TTFT and TPOT with the prompt cache on and off.

Run with ./run.sh step3 (about 10 minutes on an M1 Pro, plus a 1 GB download the first time).
Writes step3_local_serving.json and a figure.

`mlx_lm server` (mlx-lm 0.32.2) serves mlx-community/Qwen3-1.7B-4bit. The client sends a
multi-turn agent-like trace (agent_chat.py), one request at a time, with temperature 0:
`SESSIONS` sessions of `TURNS` turns that share a long system prompt. Each turn's prompt is
the previous turn's prompt plus a few hundred tokens.

Prompt cache on: the server's default behaviour (`--prompt-cache-size 10`). Off:
`--prompt-cache-size 0`, which keeps nothing between requests. The server's own report of
how many prompt tokens came from the cache (`cached_tokens`) is recorded for every request,
so the table shows that the setting did what it says. Each configuration runs in a fresh
server, so the cache starts empty. The whole comparison repeats `REPEATS` times, on then off,
to show the spread.
"""

from __future__ import annotations

import os
import statistics as st

from flab import plot, results_dir, write_result

from .agent_chat import session
from .serving import MODEL_REPO, MODEL_REVISION, chat, model_path, server

SMALL = os.environ.get("FLAB_SMALL") == "1"
OUT = results_dir(__package__)
PORT = 8765
SESSIONS = 2 if SMALL else 3
TURNS = 3 if SMALL else 6
REPEATS = 1 if SMALL else 3
MAX_TOKENS = 24 if SMALL else 48


def run_trace(port: int) -> list[dict]:
    """Every request of the trace, in order, after one warm-up request."""
    chat(port, [{"role": "user", "content": "Say hello."}], max_tokens=4)
    rows = []
    for s in range(SESSIONS):
        for turn, messages in enumerate(session(s, TURNS)):
            t = chat(port, messages, MAX_TOKENS)
            rows.append(
                {
                    "session": s,
                    "turn": turn + 1,
                    "ttft_s": t.ttft,
                    "tpot_s": t.tpot,
                    "prompt_tokens": t.prompt_tokens,
                    "cached_tokens": t.cached_tokens,
                    "completion_tokens": t.completion_tokens,
                }
            )
            print(
                f"    s{s} turn {turn + 1}: prompt {t.prompt_tokens:5} cached {t.cached_tokens:5} "
                f"TTFT {t.ttft:6.3f} s  TPOT {t.tpot * 1000:5.1f} ms",
                flush=True,
            )
    return rows


def summarise(runs: list[list[dict]]) -> dict:
    """Median over the repeats of each group's median TTFT, with the lowest and highest repeat."""

    def group(pred):
        per_run = []
        for rows in runs:
            sel = [r for r in rows if pred(r)]
            per_run.append(
                {
                    "ttft_s": st.median(r["ttft_s"] for r in sel),
                    "tpot_s": st.median(r["tpot_s"] for r in sel),
                    "prompt_tokens": st.median(r["prompt_tokens"] for r in sel),
                    "cached_tokens": st.median(r["cached_tokens"] for r in sel),
                }
            )
        out = {"requests_per_run": len(sel)}
        for key in ("ttft_s", "tpot_s", "prompt_tokens", "cached_tokens"):
            vals = [p[key] for p in per_run]
            out[key] = {"median": st.median(vals), "min": min(vals), "max": max(vals)}
        return out

    return {
        "first request of the trace": group(lambda r: r["session"] == 0 and r["turn"] == 1),
        "turn 1 of a later session": group(lambda r: r["session"] > 0 and r["turn"] == 1),
        "turns 2 and later": group(lambda r: r["turn"] > 1),
    }


def draw(cache_runs: dict[str, list[list[dict]]], path) -> None:
    plot.use_style()
    fig, ax = plot.plt.subplots(figsize=(6.4, 4))
    for color, (name, runs) in zip(plot.COLORS, cache_runs.items(), strict=False):
        turns = sorted({r["turn"] for r in runs[0]})
        mid = [
            st.median(
                r["ttft_s"] for rows in runs for r in rows if r["turn"] == t and r["session"] > 0
            )
            for t in turns
        ]
        ax.plot(turns, mid, marker="o", color=color, label=f"prompt cache {name}")
    ax.set_xlabel("turn within a session (sessions 2 and later)")
    ax.set_ylabel("TTFT, median (s)")
    ax.set_ylim(bottom=0)
    ax.legend()
    plot.save(fig, path)


def main() -> None:
    model = model_path()
    cache_runs: dict[str, list[list[dict]]] = {"on": [], "off": []}
    for rep in range(REPEATS):
        for name, size in (("on", 10), ("off", 0)):
            print(f"repeat {rep + 1}, prompt cache {name}", flush=True)
            with server(PORT, size, model):
                cache_runs[name].append(run_trace(PORT))
    summary = {name: summarise(runs) for name, runs in cache_runs.items()}
    for name, groups in summary.items():
        for g, v in groups.items():
            print(
                f"cache {name:3} | {g:27} | TTFT {v['ttft_s']['median']:.3f} s "
                f"({v['ttft_s']['min']:.3f} to {v['ttft_s']['max']:.3f}) | TPOT "
                f"{v['tpot_s']['median'] * 1000:.1f} ms | "
                f"cached {v['cached_tokens']['median']:.0f} "
                f"of {v['prompt_tokens']['median']:.0f}"
            )
    draw(cache_runs, OUT / "step3_ttft_by_turn.png")
    path = write_result(
        OUT / "step3_local_serving.json",
        {
            "server": "mlx_lm server (mlx-lm 0.32.2), one client, one request at a time",
            "model": MODEL_REPO,
            "model_revision": MODEL_REVISION,
            "sessions": SESSIONS,
            "turns_per_session": TURNS,
            "repeats": REPEATS,
            "max_tokens": MAX_TOKENS,
            "cache_on_flag": "--prompt-cache-size 10 (the default)",
            "cache_off_flag": "--prompt-cache-size 0",
            "summary": summary,
            "requests": cache_runs,
        },
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
