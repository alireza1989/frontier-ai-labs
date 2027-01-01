# Same as solution/step8.py: nothing to write in this file.
"""Step 8: calibrate a judge on 50 labelled pairs of agent outputs, in both orders.

Run with ./run.sh step8 --runs 2 --yes   (paid: makes the job folders the pairs come from)
         ./run.sh step8                  writes outputs/pairs.json for you to label
         ./run.sh step8 --yes            (paid, a few cents: 100 judge calls; needs FLAB_API_MODEL)

A pair is two final agent outputs for the same task, one that passed and one that failed. The
pairs come from whichever job folders are on disk: step 2's runs (outputs/jobs/run1..run5) and
this step's own runs (outputs/jobs/pairs1, pairs2, ...). One pass and one fail of the same task
only happen on the tasks that flip, so `--runs N` runs step 4's flipping tasks N more times, with
PAIR_SAMPLES attempts each, and the same agent, model and settings as step 2.

Labelling: open outputs/pairs.json, add a "human" field to each pair ("A", "B" or "tie") by
reading both outputs, and save it as judge_labels.json in this folder, either as the list itself
or as {"note": "...", "pairs": [...]}. outputs/pairs_key.json says which output passed; don't open
it before you have labelled. Then run the step with --yes.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

from flab import results_dir, write_result

from . import bench, judge, stats
from .shared import LAB, OUTPUTS
from .step1 import summarise

OUT = results_dir(__package__)
LABELS = LAB / "judge_labels.json"
PAIRS, KEY = OUTPUTS / "pairs.json", OUTPUTS / "pairs_key.json"
N_PAIRS = 50
PAIR_SAMPLES = 3  # attempts per task in each of this step's runs
# How many pairs one output may appear in. Pairs of the same task share outputs, so 50 pairs hold
# fewer than 100 distinct outputs and the pairs are not independent of each other. The committed
# run had no cap and reused 7 of its 63 outputs 4 or 5 times; this keeps a later run flatter.
MAX_USES_PER_OUTPUT = 3
TAIL_CHARS = 3000  # how much of the end of each agent's log goes into a pair


def flipping_tasks() -> list[str]:
    """The tasks that passed in some of step 2's runs and failed in others (from step 4)."""
    names = json.loads((OUT / "step4_passk.json").read_text())["result"]["flipping_tasks"]
    return [n.split("/")[-1] for n in names]


def make_runs(model: str, rounds: int) -> dict:
    """Run the flipping tasks `rounds` times with PAIR_SAMPLES attempts each (paid)."""
    tasks = flipping_tasks()
    jobs = {}
    for i in range(1, rounds + 1):
        folder = bench.run_job(f"pairs{i}", tasks, model, samples=PAIR_SAMPLES)
        jobs[folder.name] = summarise(folder)
    return {
        "model": model,
        "tasks": tasks,
        "samples_per_task_per_job": PAIR_SAMPLES,
        "jobs": jobs,
        "total_cost_usd": sum(j["total_cost_usd"] for j in jobs.values()),
        "versions": bench.versions(),
    }


def job_folders() -> list[Path]:
    """Step 2's runs and this step's runs, whichever are on disk (not step 3's half-memory runs)."""
    if not bench.JOBS.exists():
        return []
    return sorted(
        p for p in bench.JOBS.iterdir() if p.is_dir() and p.name.startswith(("run", "pairs"))
    )


def instruction(task: str) -> str:
    path = bench.DATASET_DIR / task.split("/")[-1] / "instruction.md"
    return path.read_text().strip() if path.exists() else task


def final_text(log: Path, chars: int = TAIL_CHARS) -> str:
    """The end of an agent's run as plain text: its last messages, the commands it ran and the
    start of what each printed, newest last, cut to `chars`. Harbor's trajectory.json (ATIF)
    repeats each message as reasoning_content and ends with token counts, so its raw tail would
    spend half the space on repeats; if the file is not in that format, the raw tail is used."""
    try:
        steps = json.loads(log.read_text())["steps"]
    except (ValueError, KeyError, TypeError):
        return log.read_text()[-chars:]
    parts: list[str] = []
    for step in reversed(steps):
        if step.get("source") != "agent":
            continue
        lines = [(step.get("message") or "").strip()]
        for call in step.get("tool_calls") or []:
            command = (call.get("arguments") or {}).get("command", "")
            if command and command != "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT":
                lines.append(f"$ {command}")
        for res in (step.get("observation") or {}).get("results") or []:
            content = res.get("content") or ""
            if "action was not executed" not in content:
                lines.append(content[:400])
        part = "\n".join(x for x in lines if x)
        if not part:  # a step with no message, no command and no output says nothing
            continue
        parts.insert(0, part)
        if sum(len(p) for p in parts) >= chars:
            break
    return "\n\n".join(parts)[-chars:]


def outputs_by_task(folders: list[Path]) -> dict[str, dict[str, list[tuple[str, str]]]]:
    """{task: {"pass": [(trial, text), ...], "fail": [...]}}, where text is the end of the agent's
    log. Trials with no reward (they crashed before the verifier) and trials with no log are left
    out: there is nothing to compare."""
    out: dict[str, dict[str, list[tuple[str, str]]]] = {}
    for folder in folders:
        rewards = stats.read_job(folder)
        for path in sorted(folder.glob("*/result.json")):
            r = json.loads(path.read_text())
            trial = rewards.get(r.get("trial_name"))
            log = path.parent / "agent" / "trajectory.json"
            if trial is None or trial["errored"] or not log.exists():
                continue
            side = "pass" if trial["reward"] >= 1.0 else "fail"
            name = f"{folder.name}/{r['trial_name']}"
            by_side = out.setdefault(r["task_name"], {"pass": [], "fail": []})
            by_side[side].append((name, final_text(log)))
    return out


def pair_up(good: list, bad: list) -> list[tuple]:
    """Every (passing, failing) combination for one task, ordered so that the first pairs share no
    output: each diagonal of the good x bad grid is a set of disjoint pairs."""
    width = max(len(good), len(bad))
    grid = [(g, b) for g in range(len(good)) for b in range(len(bad))]
    grid.sort(key=lambda gb: ((gb[0] - gb[1]) % width, gb[0]))
    return [(good[g], bad[b]) for g, b in grid]


def build_pairs(
    folders: list[Path],
    n: int = N_PAIRS,
    seed: int = 0,
    max_uses: int = MAX_USES_PER_OUTPUT,
) -> tuple[list, list]:
    """Up to `n` pairs, taken one task at a time in turn so they spread over the tasks, with the
    passing output put in A or B at random. No output goes into more than `max_uses` pairs.
    Returns the pairs and the key (which one passed)."""
    rng = random.Random(seed)
    per_task = {
        task: pair_up(sides["pass"], sides["fail"])
        for task, sides in sorted(outputs_by_task(folders).items())
    }
    order = sorted(per_task)
    rng.shuffle(order)
    picked, uses = [], Counter()
    for turn in range(max((len(v) for v in per_task.values()), default=0)):
        for t in order:
            if turn >= len(per_task[t]):
                continue
            good, bad = per_task[t][turn]
            if max(uses[good[0]], uses[bad[0]]) >= max_uses:
                continue
            uses[good[0]] += 1
            uses[bad[0]] += 1
            picked.append((t, (good, bad)))
    pairs, key = [], []
    for i, (task, (good, bad)) in enumerate(picked[:n], start=1):
        passed = rng.choice("AB")
        a, b = (good, bad) if passed == "A" else (bad, good)
        pair_id = f"p{i:02d}"
        pairs.append(
            {"id": pair_id, "task": task, "instruction": instruction(task), "A": a[1], "B": b[1]}
        )
        key.append({"id": pair_id, "task": task, "passed": passed, "A": a[0], "B": b[0]})
    return pairs, key


def ask(model: str, task: str, first: str, second: str) -> tuple[str | None, dict]:
    """The judge's pick ('first', 'second' or None) and the call's tokens and cost."""
    import litellm

    reply = litellm.completion(
        model=model,
        # The one-word answer needs one token, but a model that thinks before answering spends
        # its thinking against this limit: with max_tokens=5 claude-haiku-5-5 returned an empty
        # reply for 93 of 100 calls, and with 1,000 for 13 of them (finish_reason "length").
        max_tokens=4000,
        # drop_params leaves out the parameters a model does not take, the temperature among them
        # for claude-haiku-5-5 (`_warn_dropped_params` and `get_optional_params` in
        # https://github.com/BerriAI/litellm/blob/v1.115.0/litellm/utils.py). Such a model samples,
        # so a rerun gives a few different verdicts.
        temperature=0,
        drop_params=True,
        messages=[
            {"role": "user", "content": judge.PROMPT.format(task=task, first=first, second=second)}
        ],
    )
    usage = {
        "input_tokens": reply.usage.prompt_tokens,
        "output_tokens": reply.usage.completion_tokens,
        "cost_usd": litellm.completion_cost(completion_response=reply),
    }
    return judge.pick(reply.choices[0].message.content or ""), usage


def share(xs: list[bool]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def reward_check(pairs: list[dict], human: list, in_order: list, swapped: list) -> dict | None:
    """How the labels and the judge line up with the verifier's pass/fail, from pairs_key.json."""
    if not KEY.exists():
        return None
    key = {k["id"]: k for k in json.loads(KEY.read_text())}
    truth = []
    for p in pairs:
        row = key[p["id"]]
        assert row["task"] == p["task"], f"{p['id']}: the key is for another task"
        truth.append(row["passed"])
    decided = [(h, t) for h, t in zip(human, truth, strict=True) if h != "tie"]
    return {
        "labels_pick_the_passing_output": share(
            [h == t for h, t in zip(human, truth, strict=True)]
        ),
        "labels_tie": sum(h == "tie" for h in human),
        "labels_pick_the_passing_output_when_not_tie": share([h == t for h, t in decided]),
        "judge_in_order_picks_the_passing_output": share(
            [j == t for j, t in zip(in_order, truth, strict=True)]
        ),
        "judge_swapped_picks_the_passing_output": share(
            [j == t for j, t in zip(swapped, truth, strict=True)]
        ),
        "passing_output_in_A": sum(t == "A" for t in truth),
    }


def by_task(pairs: list[dict], human: list, in_order: list, swapped: list) -> dict:
    """Agreement and flips per task. Pairs of the same task share outputs, so a task the judge
    reads one way contributes several pairs that move together: this is the spread to look at."""
    out: dict[str, dict] = {}
    for p, h, i, sw in zip(pairs, human, in_order, swapped, strict=True):
        row = out.setdefault(
            p["task"], {"pairs": 0, "agree_in_order": 0, "agree_swapped": 0, "flips": 0}
        )
        row["pairs"] += 1
        row["agree_in_order"] += h == i
        row["agree_swapped"] += h == sw
        row["flips"] += i != sw
    return dict(sorted(out.items()))


def output_reuse() -> dict | None:
    """How many distinct agent outputs the pairs are built from, from pairs_key.json."""
    if not KEY.exists():
        return None
    uses = Counter()
    for row in json.loads(KEY.read_text()):
        uses[row["A"]] += 1
        uses[row["B"]] += 1
    return {
        "distinct_outputs": len(uses),
        "outputs_used_once": sum(v == 1 for v in uses.values()),
        "most_uses_of_one_output": max(uses.values(), default=0),
        "uses_per_output": dict(sorted(Counter(uses.values()).items())),
    }


def main() -> None:
    if "--runs" in sys.argv:
        if "--yes" not in sys.argv:
            print("--runs makes new Harbor runs with a paid API: add --yes. Not run.")
            return
        after = sys.argv[sys.argv.index("--runs") + 1 :]
        if not after or not after[0].isdigit() or after[0] == "0":
            raise SystemExit("--runs takes a number of rounds, for example --runs 2 --yes")
        rounds = int(after[0])
        result = make_runs(bench.need_api(), rounds)
        print({k: v for k, v in result.items() if k != "versions"})
        print(f"wrote {write_result(OUT / 'step8_runs.json', result)}")
        return
    if not LABELS.exists():
        pairs, key = build_pairs(job_folders())
        if not pairs:
            print("needs job folders in outputs/jobs (step 2's runs or --runs). Not run.")
            return
        PAIRS.write_text(json.dumps(pairs, indent=1))
        KEY.write_text(json.dumps(key, indent=1))
        tasks = len({p["task"] for p in pairs})
        print(f"wrote {len(pairs)} pairs from {tasks} tasks to {PAIRS}; label them (see docstring)")
        return
    if "--yes" not in sys.argv:
        print("labels found; pass --yes to run the judge (paid, about 100 calls). Not run.")
        return
    model = bench.need_api()
    labels = json.loads(LABELS.read_text())
    pairs = labels["pairs"] if isinstance(labels, dict) else labels
    human, in_order, swapped, calls, rows = [], [], [], [], []
    for p in pairs:
        task = p.get("instruction") or p["task"]
        first, use1 = ask(model, task, p["A"], p["B"])
        second, use2 = ask(model, task, p["B"], p["A"])
        human.append(p["human"])
        in_order.append(judge.to_original(first, False))
        swapped.append(judge.to_original(second, True))
        calls += [first, second]
        rows.append({"id": p.get("id"), "task": p["task"], "human": p["human"]})
        rows[-1] |= {"judge_in_order": in_order[-1], "judge_swapped": swapped[-1]}
        for use in (use1, use2):
            for k in use:
                rows[-1][k] = rows[-1].get(k, 0) + use[k]
    result = {
        "model": model,
        "labels_note": labels.get("note") if isinstance(labels, dict) else None,
        **judge.summarise(human, in_order, swapped),
        "human_ties": human.count("tie"),
        "judge_calls": len(calls),
        "judge_unparsed_replies": calls.count(None),
        "judge_said_first": share([c == "first" for c in calls]),
        "reward_check": reward_check(pairs, human, in_order, swapped),
        "by_task": by_task(pairs, human, in_order, swapped),
        "output_reuse": output_reuse(),
        "judge_cost_usd": sum(r["cost_usd"] for r in rows),
        "judge_tokens": {k: sum(r[k] for r in rows) for k in ("input_tokens", "output_tokens")},
        "per_pair": rows,
    }
    print({k: v for k, v in result.items() if k != "per_pair"})
    print(f"wrote {write_result(OUT / 'step8_judge.json', result)}")


if __name__ == "__main__":
    main()
