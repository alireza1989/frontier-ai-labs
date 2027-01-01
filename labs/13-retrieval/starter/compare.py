# Same as solution/compare.py: nothing to write in this file.
"""What steps 6 to 8 share: loading the tools, running the fixed pipeline and the agent on a
question, and the cost estimate printed before a paid run.

The fixed pipeline is step 5's: the top 5 chunks of the Tier 0 pipeline and one call of
`answer.ask`. The agent gets the same pipeline as its search tool, plus read_page and grep, and
the same model. Both are timed from the question to the answer, retrieval and tools included.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import torch

from .agent import Caps, LiteLLMModel, run_agent
from .answer import ask
from .grade import pages_of, score, summarize
from .metrics import paired_gain
from .shared import DATA, Searcher, load_data
from .tools import Tools

WORK = DATA.parent / "work" / (__package__ or "script")

# Tokens per question I assume for the estimate printed before a run: step 5's fixed pipeline
# used about 2,800 input and 270 output tokens a question. The agent figure is a guess (about
# four calls over a growing history); the run records the real numbers.
FIXED_GUESS = (2_800, 300)
AGENT_GUESS = (20_000, 1_000)


def parser(doc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=doc.splitlines()[0])
    p.add_argument("--model", help="a litellm model id; use step 5's (needed unless --rescore)")
    p.add_argument("--limit", type=int, default=None, help="only the first N questions (a dry run)")
    p.add_argument("--budget", type=float, default=5.0, help="stop before spending more (USD)")
    p.add_argument("--max-steps", type=int, default=Caps.max_steps, help="agent tool-call turns")
    p.add_argument("--max-tokens", type=int, default=Caps.max_tokens, help="agent token cap")
    p.add_argument("--price-in", type=float, default=0.10, help="USD per M input tokens, estimate")
    p.add_argument(
        "--price-out", type=float, default=0.50, help="USD per M output tokens, estimate"
    )
    p.add_argument(
        "--rescore",
        action="store_true",
        help="recompute the checks of the saved result file from its answers; no API calls",
    )
    return p


def check_args(p: argparse.ArgumentParser, args) -> None:
    if not args.model and not args.rescore:
        p.error("--model is required (or --rescore to rescore a saved run)")


def estimate(args, n: int, fixed: bool = True) -> None:
    """Print what the run should cost, and the most the agent's caps allow."""
    price = (args.price_in / 1e6, args.price_out / 1e6)
    per_fixed = FIXED_GUESS[0] * price[0] + FIXED_GUESS[1] * price[1] if fixed else 0.0
    per_agent = AGENT_GUESS[0] * price[0] + AGENT_GUESS[1] * price[1]
    # the caps: max_tokens, plus one answer call after the cap with a full history and 2,000 out
    worst_agent = args.max_tokens * price[1] + args.max_tokens * price[0] + 2_000 * price[1]
    print(
        f"Cost estimate for {n} questions at ${args.price_in}/M input and ${args.price_out}/M "
        f"output tokens: about ${n * (per_fixed + per_agent):.2f} (a guess from step 5's tokens "
        f"and about 20,000 agent tokens a question); roughly at most "
        f"${n * (per_fixed + worst_agent):.2f} if every agent run hit its token cap. The run "
        f"stops at --budget ${args.budget}."
    )


def load_tools():
    data = load_data(WORK)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    searcher = Searcher(data, device, WORK)
    return data, searcher, Tools(data.chunks, searcher)


def run_fixed(model_id: str, data, searcher, question: str, gold: list[list[str]]) -> dict:
    started = time.perf_counter()
    shown = [data.chunks[i] for i in searcher(question, 5)]
    retrieval = time.perf_counter() - started
    answer, usage = ask(model_id, question, shown)
    ids = [c["id"] for c in shown]
    return {
        "answer": answer,
        "shown": ids,
        **score(answer, gold, ids),
        **usage,
        "seconds": time.perf_counter() - started,
        "retrieval_seconds": retrieval,
    }


def run_agent_timed(model, tools, question: str, gold: list[list[str]], caps: Caps) -> dict:
    started = time.perf_counter()
    out = run_agent(model, tools, question, caps)
    out["seconds"] = time.perf_counter() - started
    return {**out, **score(out["answer"], gold, out["seen"])}


def summary(rows: list[dict], n_hops: int, types: dict | None = None) -> dict:
    """Both approaches side by side: the automatic checks, costs per question, and the agent's
    tool use. With `types` (question id to type), also the answers citing all hops, by type."""
    out = {}
    for side in ("fixed", "agent"):
        runs = [r[side] for r in rows]
        out[side] = {
            "answers": len(runs),
            "all_hops_cited": sum(x["hops_cited"] == n_hops for x in runs),
            "hops_cited_counts": dict(sorted(Counter(x["hops_cited"] for x in runs).items())),
            "all_hops_shown": sum(x["hops_shown"] == n_hops for x in runs),
            "cited_nothing": sum(not x["cited"] for x in runs),
            "cited_an_id_not_shown": sum(not x["cited_only_shown"] for x in runs),
            "answer_chars_median": statistics.median(len(x["answer"]) for x in runs) if runs else 0,
            # breadth: the automatic check rewards citing many ids on many pages
            "cited_ids_mean": statistics.fmean([len(x["cited"]) for x in runs] or [0]),
            "cited_pages_mean": statistics.fmean([len(pages_of(x["cited"])) for x in runs] or [0]),
            "chunks_shown_mean": statistics.fmean(
                [len(x["seen"] if side == "agent" else x["shown"]) for x in runs] or [0]
            ),
            "per_question": summarize(runs),
        }
    agent = [r["agent"] for r in rows]
    out["fixed"]["retrieval_seconds_mean"] = statistics.fmean(
        [r["fixed"]["retrieval_seconds"] for r in rows] or [0.0]
    )
    out["agent"]["tool_seconds_mean"] = statistics.fmean(
        [a["tool_seconds"] for a in agent] or [0.0]
    )
    out["agent"]["stop_reasons"] = dict(Counter(a["stop"] for a in agent))
    out["agent"]["steps_counts"] = dict(sorted(Counter(a["steps"] for a in agent).items()))
    out["agent"]["tool_calls"] = dict(Counter(t["tool"] for a in agent for t in a["trace"]))
    out["agent"]["tool_calls_per_question_counts"] = dict(
        sorted(Counter(len(a["trace"]) for a in agent).items())
    )
    out["agent"]["tool_calls_per_question"] = sum(len(a["trace"]) for a in agent) / max(
        len(agent), 1
    )
    if types:
        for side in ("fixed", "agent"):
            out[side]["all_hops_cited_by_type"] = {
                t: sum(r[side]["hops_cited"] == n_hops for r in rows if types[r["id"]] == t)
                for t in sorted(set(types.values()))
            }
    fixed_hit = [r["fixed"]["hops_cited"] == n_hops for r in rows]
    agent_hit = [r["agent"]["hops_cited"] == n_hops for r in rows]
    gained, lost, low, high = paired_gain(fixed_hit, agent_hit) if rows else (0, 0, 0.0, 0.0)
    gained_ids = [
        r["id"] for r, f, a in zip(rows, fixed_hit, agent_hit, strict=True) if a and not f
    ]
    out["agent_minus_fixed_all_hops_cited"] = {
        "gained": gained,
        "lost": lost,
        "ci95": [low, high],
        "gained_ids": gained_ids,
        # gains where the fixed pipeline had been shown every gold page but cited another page
        "gained_where_fixed_was_shown_all_gold_pages": [
            r["id"] for r in rows if r["id"] in gained_ids and r["fixed"]["hops_shown"] == n_hops
        ],
    }
    return out


def run_both(args, questions: list[dict], gold_of, save) -> tuple[list[dict], float]:
    """Run the fixed pipeline, then the agent, on each question; `save(rows, spent)` after each."""
    data, searcher, tools = load_tools()
    model = LiteLLMModel(args.model)
    caps = Caps(args.max_steps, args.max_tokens)
    # Warm up before timing anything: the first search moves the models to the device, and
    # litellm takes several seconds to import on the first call.
    searcher("warm-up query", 5)
    import litellm  # noqa: F401

    rows, spent = [], 0.0
    for q in questions[: args.limit]:
        if spent >= args.budget:
            print(f"Stopping: spent ${spent:.4f} of the ${args.budget} budget.")
            break
        gold = gold_of(q)
        fixed = run_fixed(args.model, data, searcher, q["question"], gold)
        agent = run_agent_timed(model, tools, q["question"], gold, caps)
        spent += fixed["cost_usd"] + agent["cost_usd"]
        rows.append(
            {"id": q["id"], "question": q["question"], "gold": gold, "fixed": fixed, "agent": agent}
        )
        print(
            f"{q['id']}: fixed cited {fixed['hops_cited']}/{len(gold)} gold "
            f"({fixed['seconds']:.1f} s); agent cited {agent['hops_cited']}/{len(gold)} after "
            f"{len(agent['trace'])} tool calls, {agent['stop']} ({agent['seconds']:.1f} s)  "
            f"${spent:.4f} so far"
        )
        save(rows, spent)
    return rows, spent


def rescore(path: Path, n_hops: int, types: dict | None = None) -> None:
    """Recompute the automatic checks and the summary of a saved step 7 or 8 result from the
    answers in it, with no API calls, for example after a change to the citation parser.
    The file keeps the environment of the run that made the answers and records the rescoring."""
    record = json.loads(path.read_text())
    result = record["result"]
    for r in result["rows"]:
        r["fixed"].update(score(r["fixed"]["answer"], r["gold"], r["fixed"]["shown"]))
        r["agent"].update(score(r["agent"]["answer"], r["gold"], r["agent"]["seen"]))
    result["summary"] = summary(result["rows"], n_hops, types)
    result["rescored"] = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "what": "checks and summary recomputed from the saved answers by --rescore",
    }
    path.write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(f"Rescored {path}.")
