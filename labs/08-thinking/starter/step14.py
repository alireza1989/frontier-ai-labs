# Starter version of solution/step14.py: write the parts marked TODO.
# (Made from the solution by scripts/make_starter.py.)
"""Step 14: think in parallel. Four paths from one prompt, then a trained merge step that reads
all four and answers, against self-consistency at the same token count.

Run with ./run.sh step14 on the GPU machine (the Tier 1 environment in tier1/).

1. paths: Qwen3-0.6B writes four paths for each of 2,400 training questions, with Tier 0's
   prompt and sampling (temperature 0.7, top-p 0.95, at most 768 tokens). The four come from one
   request with n = 4, so vLLM reads the shared prompt once and the paths share its cache.
2. merge: GRPO (LoRA, tier2.toml [grpo] with [step14]'s lengths) trains Qwen3-0.6B as the merge
   step. Its prompt holds the question and the four paths (MERGE below); its reward is 1 if its
   final answer is right (Tier 0's verifier), else 0. No answer is given to it.
3. The comparison, on the 200 problems. Qwen3-0.6B samples 16 replies per problem (the samples
   step 15 also uses); the first four are the paths. The trained merge step reads them and
   answers greedily, and so does the untrained model with the same prompt, to show what training
   added. Self-consistency votes over the first N samples for N = 1 to 16. A merged answer costs
   the four paths plus the merge step's own reply, in generated tokens, the measure Tier 0's
   chart uses. "The same token count" is the smallest N whose self-consistency spends at least
   as many tokens. Reading the four paths is prompt processing, not generation; its tokens are
   saved separately.

Writes step14_parallel.json and step14_parallel.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from flab import write_result

from . import tier2 as T
from .metrics import majority_correct
from .verifier import is_correct

STAGE = "step14-merge"
MERGE = (
    "Below are a problem and {n} independent attempts at it. Some attempts may be wrong or "
    "unfinished. Compare them, decide which final answer is right, and explain briefly. End "
    "with the final answer in \\boxed{{}}.\n\nProblem:\n{question}\n\n{attempts}"
)


def merge_user(question: str, paths: list[str]) -> str:
    """The merge step's user turn: the question and the paths, numbered."""
    attempts = "\n\n".join(f"Attempt {i + 1}:\n{p.strip()}" for i, p in enumerate(paths))
    return MERGE.format(n=len(paths), question=question, attempts=attempts)


def matched_n(sc_tokens: list[float], budget: float) -> int | None:
    """The smallest N (1-based) whose self-consistency spends at least `budget` mean tokens per
    problem. `sc_tokens[i]` is the mean tokens of self-consistency with N = i + 1 (it grows with
    N). None if even the largest N spends less."""
    raise NotImplementedError("TODO: write matched_n, see its docstring")


# --- the stages --------------------------------------------------------------------------------


def paths_file(base: Path) -> Path:
    return base / "step14" / "train_paths.json"


def make_paths(cfg: dict, base: Path) -> list[dict]:
    """Four paths for each training question, saved once."""
    path = paths_file(base)
    if path.exists():
        return T.read_json(path)
    s, k = cfg["sampling"], cfg["step14"]["paths"]
    questions = T.train_pool(cfg)[: cfg["step14"]["train_questions"]]
    policy = T.policy_dir(cfg, base)
    tok = T.tokenizer(policy)
    gen = T.make_generator(policy, cfg)
    replies = gen(
        [T.chat_prompt(tok, q["user"]) for q in questions],
        k,
        s["temperature"],
        s["top_p"],
        s["max_tokens"],
        seed=cfg["data"]["seed"],
    )
    rows = [
        {**q, "paths": [T.scored(r, q["gold"]) for r in reps]}
        for q, reps in zip(questions, replies, strict=True)
    ]
    T.save_json(path, rows)
    return rows


def train_merge(cfg: dict, base: Path, stop_after: int | None = None) -> dict:
    policy = T.policy_dir(cfg, base)
    tok = T.tokenizer(policy)
    rows = [
        {
            "prompt": T.chat_prompt(
                tok, merge_user(r["question"], [p["text"] for p in r["paths"]])
            ),
            "gold": r["gold"],
        }
        for r in make_paths(cfg, base)
    ]

    def rewards_of(prompts, completions, gold, lengths):
        right = [is_correct(c, g) for c, g in zip(completions, gold, strict=True)]
        return [float(x) for x in right], right

    return T.train_grpo(STAGE, T.merge_run(cfg), rows, rewards_of, cfg, base, policy, stop_after)


def merge_file(base: Path, label: str) -> Path:
    return base / "step14" / f"merge-{label}.json"


def merge_eval(label: str, model: Path, cfg: dict, base: Path, package: str) -> list[dict]:
    """The merge step's greedy answers on the 200 problems, over the first four of each problem's
    samples. Saved once per label."""
    path = merge_file(base, label)
    if path.exists():
        return T.read_json(path)
    samples = T.run_eval("base", T.policy_dir(cfg, base), cfg, base, "samples", package)
    k = cfg["step14"]["paths"]
    tok = T.tokenizer(model)
    prompts = [
        T.chat_prompt(
            tok,
            merge_user(q["question"], [r["text"] for r in it["replies"][:k]]),
        )
        for q, it in zip(T.eval_problems(cfg), samples["items"], strict=True)
    ]
    run = T.merge_run(cfg)
    gen = T.make_generator(model, cfg)
    replies = gen(prompts, 1, 0.0, 1.0, run["max_completion_length"], seed=cfg["data"]["seed"])
    rows = [
        {
            "id": it["id"],
            "prompt_tokens": len(tok(p)["input_ids"]),
            **T.scored(reps[0], it["gold"]),
        }
        for it, p, reps in zip(samples["items"], prompts, replies, strict=True)
    ]
    T.save_json(path, rows)
    return rows


def run_merge_eval(label: str, model: Path, cfg: dict, base: Path, package: str) -> list[dict]:
    if T.on_gpu(cfg) and not merge_file(base, label).exists():
        T.child(package, "step14", ["--merge-eval", label, "--model", str(model)], cfg["smoke"])
    return merge_eval(label, model, cfg, base, package)


# --- the comparison -------------------------------------------------------------------------------


def compare(samples: dict, merges: dict[str, list[dict]], k: int) -> dict:
    items = samples["items"]
    n_max = len(items[0]["replies"])
    sc = []
    for n in range(1, n_max + 1):
        right = [
            majority_correct([r["answer"] for r in it["replies"][:n]], it["gold"]) for it in items
        ]
        toks = [sum(r["tokens"] for r in it["replies"][:n]) for it in items]
        sc.append(
            {**T.summary(f"self-consistency, N = {n}", right, toks), "n": n, "correct": right}
        )
    path_tokens = [sum(r["tokens"] for r in it["replies"][:k]) for it in items]
    ceiling = [any(r["correct"] for r in it["replies"][:k]) for it in items]
    majority = sc[k - 1]["correct"]
    out = {
        "self_consistency": [{kk: v for kk, v in r.items() if kk != "correct"} for r in sc],
        "paths": {
            "mean_tokens_of_four": sum(path_tokens) / len(items),
            f"pass@{k}_ceiling": sum(ceiling) / len(items),
            "cut_off_at_limit": sum(
                r["finish"] == "length" for it in items for r in it["replies"][:k]
            ),
        },
        "merge": {},
    }
    sc_tokens = [r["mean_tokens"] for r in sc]
    for label, rows in merges.items():
        right = [r["correct"] for r in rows]
        total = [p + r["tokens"] for p, r in zip(path_tokens, rows, strict=True)]
        row = T.summary(
            f"merge step ({label}) over {k} paths",
            right,
            total,
            {
                "mean_merge_tokens": sum(r["tokens"] for r in rows) / len(rows),
                "mean_prompt_tokens_read": sum(r["prompt_tokens"] for r in rows) / len(rows),
                "no_answer": sum(r["answer"] is None for r in rows),
                "cut_off_at_limit": sum(r["finish"] == "length" for r in rows),
                "right_where_majority_wrong": sum(
                    a and not m for a, m in zip(right, majority, strict=True)
                ),
                "wrong_where_majority_right": sum(
                    m and not a for a, m in zip(right, majority, strict=True)
                ),
                "right_where_no_path_right": sum(
                    a and not c for a, c in zip(right, ceiling, strict=True)
                ),
                f"minus_self_consistency_{k}": T.paired_diff(majority, right),
            },
        )
        n_star = matched_n(sc_tokens, row["mean_tokens"])
        row["matched_self_consistency_n"] = n_star
        if n_star is not None:
            row["matched_self_consistency"] = {
                "accuracy": sc[n_star - 1]["accuracy"],
                "mean_tokens": sc[n_star - 1]["mean_tokens"],
                "merge_minus_it": T.paired_diff(sc[n_star - 1]["correct"], right),
            }
        out["merge"][label] = row
    return out


def plot(result: dict, path: Path) -> None:
    from flab import plot as fplot

    fplot.use_style()
    fig, ax = fplot.plt.subplots(figsize=(8, 5))
    sc = result["self_consistency"]
    ax.plot(
        [r["mean_tokens"] for r in sc],
        [r["accuracy"] for r in sc],
        marker="o",
        markersize=3,
        label="self-consistency, N = 1 to 16",
    )
    for label, r in result["merge"].items():
        ax.plot(
            [r["mean_tokens"]],
            [r["accuracy"]],
            marker="*" if label == "trained" else "D",
            markersize=12 if label == "trained" else 7,
            linestyle="none",
            label=f"4 paths + merge step ({label})",
        )
    ax.set_xscale("log")
    ax.set_xlabel("mean generated tokens per problem (log scale)")
    ax.set_ylabel("accuracy on the 200 problems")
    ax.set_title("Qwen3-0.6B: four parallel paths and a merge step")
    ax.legend(fontsize=8)
    print(f"wrote {fplot.save(fig, path)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--stage", choices=("paths", "merge"), help="run one stage only")
    p.add_argument("--stop-after", type=int)
    p.add_argument("--merge-eval", help=argparse.SUPPRESS)
    p.add_argument("--model", help=argparse.SUPPRESS)
    p.add_argument("--in-process", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    cfg = T.load(smoke=a.smoke)
    base, out = T.root(__package__, a.smoke), T.results(__package__, a.smoke)
    if a.merge_eval:
        merge_eval(a.merge_eval, Path(a.model), cfg, base, __package__)
        return
    gpu = T.on_gpu(cfg)
    for stage in (a.stage,) if a.stage else ("paths", "merge"):
        print(f"== step 14: {stage}", flush=True)
        if gpu and not a.in_process:
            args = ["--stage", stage, "--in-process"]
            args += ["--stop-after", str(a.stop_after)] if a.stop_after else []
            T.child(__package__, "step14", args, a.smoke)
        elif stage == "paths":
            make_paths(cfg, base)
        else:
            meta = train_merge(cfg, base, a.stop_after)
            if "stopped_at" in meta:
                print(f"merge: stopped after step {meta['stopped_at']}; rerun to resume")
                return
    if a.in_process or a.stage:
        return
    from .train import final_dir, finished

    meta = finished(base, STAGE)
    if meta is None:
        print("the merge step isn't finished; rerun to resume")
        return
    policy = T.policy_dir(cfg, base)
    samples = T.run_eval("base", policy, cfg, base, "samples", __package__)
    merges = {
        "trained": run_merge_eval("trained", final_dir(base, STAGE), cfg, base, __package__),
        "untrained": run_merge_eval("untrained", policy, cfg, base, __package__),
    }
    k = cfg["step14"]["paths"]
    result = compare(samples, merges, k)
    for label, r in result["merge"].items():
        print(
            f"merge ({label}): accuracy {r['accuracy']:.3f} at {r['mean_tokens']:.0f} tokens; "
            f"self-consistency N = {r['matched_self_consistency_n']} at the same tokens: "
            f"{r.get('matched_self_consistency', {}).get('accuracy')}"
        )
    train_paths = make_paths(cfg, base)
    result.update(
        {
            "train_paths": {
                "questions": len(train_paths),
                "share_of_paths_right": sum(p["correct"] for r in train_paths for p in r["paths"])
                / sum(len(r["paths"]) for r in train_paths),
                "questions_where_paths_disagree": sum(
                    len({p["correct"] for p in r["paths"]}) > 1 for r in train_paths
                ),
            },
            "merge_run": {
                "record": {kk: v for kk, v in meta.items() if kk != "log_history"},
                "log_history": meta["log_history"],
                "rollouts": T.rollouts(base, STAGE),
            },
            "per_problem_merge": merges,
            "samples_seconds": samples["seconds"],
            "example_merge_prompt": merge_user(
                T.eval_problems(cfg)[0]["question"],
                [r["text"] for r in samples["items"][0]["replies"][:k]],
            ),
            "config": cfg,
        }
    )
    print(f"wrote {write_result(out / 'step14_parallel.json', result)}")
    if not cfg["smoke"]:
        plot(result, out / "step14_parallel.png")


if __name__ == "__main__":
    main()
