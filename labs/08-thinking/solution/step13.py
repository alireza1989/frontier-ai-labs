"""Step 13: shorten thinking. GRPO with a length penalty that applies only to right answers.

Run with ./run.sh step13 on the GPU machine (the Tier 1 environment in tier1/). Then, on a Mac,
./run.sh step13 --mlx scores the trained models with Tier 0's own MLX code, so the new points sit
on Tier 0's curve measured the same way as everything else on it.

The model is Qwen3-0.6B with Tier 0's prompt, the model of Tier 0's chart. Three GRPO runs from
it, identical except for the penalty's weight alpha (tier2.toml [step13]):

    reward = 1{right} x (1 - alpha x sigmoid((length - mean) / std))

where mean and std are over the right replies to the same prompt in the rollout (Arora and
Zanette 2025, "Training Language Models to Reason Efficiently", eq. 4 and 5). A wrong reply gets
0 whatever its length, so a right answer always beats a wrong one, and among right answers the
shorter ones get more. alpha = 0 is the control: GRPO on correctness alone, so what GRPO itself
does to length and accuracy can be told from what the penalty does. Every run uses Dr. GRPO's
loss (tier2.toml [grpo]), which has no length bias of its own.

"Easy" problems are fixed before training from Tier 0's samples of this model: those where at
least 12 of the 16 samples were right (68 of the 200). The brief's aim is a third fewer tokens on
them without losing accuracy. Every model answers the 200 problems greedily (at most 768 tokens,
Tier 0's settings), with vLLM on the GPU and, with --mlx, with MLX on a Mac.

Writes step13_length.json (GPU runs and vLLM scores), step13_mlx.json (--mlx) and
step13_curve.png (Tier 0's curve with the new points).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from flab import write_result

from . import tier2 as T
from .verifier import is_correct


def stage_name(alpha: float) -> str:
    return f"step13-alpha-{alpha}"


def length_penalised(right: list[bool], lengths: list[int], alpha: float) -> list[float]:
    """Rewards for one prompt's group of replies: 0 for a wrong reply, and for a right one
    1 - alpha * sigmoid((length - mean) / std), where mean and std (the population standard
    deviation) are over the lengths of the group's right replies only. If std is 0 (one right
    reply, or all the same length) the normalised length is 0, so each right reply gets
    1 - alpha / 2. alpha = 0 gives plain correctness (1 or 0)."""
    # BEGIN SOLUTION
    kept = [n for r, n in zip(right, lengths, strict=True) if r]
    if not kept:
        return [0.0] * len(right)
    mean = sum(kept) / len(kept)
    std = math.sqrt(sum((n - mean) ** 2 for n in kept) / len(kept))
    out = []
    for r, n in zip(right, lengths, strict=True):
        if not r:
            out.append(0.0)
            continue
        z = (n - mean) / std if std > 0 else 0.0
        out.append(1.0 - alpha / (1.0 + math.exp(-z)))
    return out
    # END SOLUTION


def group_rewards(prompts: list[str], right: list[bool], lengths: list[int], alpha: float):
    """`length_penalised` over each group of replies to the same prompt, in the input order."""
    groups: dict[str, list[int]] = {}
    for i, p in enumerate(prompts):
        groups.setdefault(p, []).append(i)
    out = [0.0] * len(prompts)
    for idx in groups.values():
        vals = length_penalised([right[i] for i in idx], [lengths[i] for i in idx], alpha)
        for i, v in zip(idx, vals, strict=True):
            out[i] = v
    return out


def rewards_for(alpha: float):
    def rewards_of(prompts, completions, gold, lengths):
        right = [is_correct(c, g) for c, g in zip(completions, gold, strict=True)]
        return group_rewards(prompts, right, lengths, alpha), right

    return rewards_of


def train_rows(cfg: dict, policy: Path) -> list[dict]:
    tok = T.tokenizer(policy)
    return [{"prompt": T.chat_prompt(tok, q["user"]), "gold": q["gold"]} for q in T.train_pool(cfg)]


def train(alpha: float, cfg: dict, base: Path, stop_after: int | None = None) -> dict:
    policy = T.policy_dir(cfg, base)
    run = cfg["grpo"]
    return T.train_grpo(
        stage_name(alpha),
        run,
        train_rows(cfg, policy),
        rewards_for(alpha),
        cfg,
        base,
        policy,
        stop_after,
    )


# --- the comparison -------------------------------------------------------------------------------


def describe(label: str, per_problem: list[dict], easy: set[str], base_rows=None) -> dict:
    """Accuracy and tokens of one model's greedy answers, overall, on easy problems and by source.
    `per_problem` rows are {"id", "source", "correct", "tokens", "finish"}."""
    right = [r["correct"] for r in per_problem]
    toks = [r["tokens"] for r in per_problem]
    e = [r for r in per_problem if r["id"] in easy]
    by_source = {}
    for src in sorted({r["source"] for r in per_problem}):
        rows = [r for r in per_problem if r["source"] == src]
        by_source[src] = {
            "accuracy": sum(r["correct"] for r in rows) / len(rows),
            "mean_tokens": sum(r["tokens"] for r in rows) / len(rows),
        }
    out = T.summary(
        label,
        right,
        toks,
        {
            "easy": {
                "problems": len(e),
                "accuracy": sum(r["correct"] for r in e) / max(len(e), 1),
                "mean_tokens": sum(r["tokens"] for r in e) / max(len(e), 1),
            },
            "by_source": by_source,
            "cut_off_at_limit": sum(r["finish"] == "length" for r in per_problem),
        },
    )
    if base_rows is not None:
        b_easy = [r["tokens"] for r in base_rows if r["id"] in easy]
        out["easy_token_cut_vs_base"] = 1 - out["easy"]["mean_tokens"] / (
            sum(b_easy) / max(len(b_easy), 1)
        )
        out["accuracy_minus_base"] = T.paired_diff([r["correct"] for r in base_rows], right)
    return out


def rows_of(record: dict) -> list[dict]:
    """Per-problem rows from a tier2.evaluate greedy record."""
    return [
        {
            "id": it["id"],
            "source": it["source"],
            "correct": it["replies"][0]["correct"],
            "tokens": it["replies"][0]["tokens"],
            "finish": it["replies"][0]["finish"],
        }
        for it in record["items"]
    ]


def compare(models: dict[str, list[dict]], easy: set[str], cfg: dict) -> dict:
    """Every model against the base model and against the control run, and the brief's check
    for each penalised run: at least a third fewer tokens on easy problems than the base model,
    and overall accuracy not below the base model's (point estimates; the intervals are saved)."""
    base = models["base"]
    rows = {
        name: describe(name, r, easy, base if name != "base" else None)
        for name, r in models.items()
    }
    control = models.get(stage_name(0.0))
    target = cfg["step13"]["target_cut"]
    for name, r in models.items():
        if not name.startswith("step13-"):
            continue
        if control is not None and name != stage_name(0.0):
            rows[name]["accuracy_minus_control"] = T.paired_diff(
                [x["correct"] for x in control], [x["correct"] for x in r]
            )
            c_easy = [x["tokens"] for x in control if x["id"] in easy]
            rows[name]["easy_token_cut_vs_control"] = 1 - rows[name]["easy"]["mean_tokens"] / (
                sum(c_easy) / max(len(c_easy), 1)
            )
        rows[name]["check"] = {
            "easy_cut_at_least_target": rows[name]["easy_token_cut_vs_base"] >= target,
            "accuracy_not_below_base": rows[name]["accuracy"] >= rows["base"]["accuracy"],
        }
    return rows


# --- the chart ------------------------------------------------------------------------------------

LABELS = {"base": "Qwen3-0.6B, greedy"}


def label_of(name: str) -> str:
    if name in LABELS:
        return LABELS[name]
    alpha = float(name.rsplit("-", 1)[1])
    return "GRPO, correctness only" if alpha == 0 else f"GRPO + length penalty, alpha {alpha}"


def plot(vllm_rows: dict | None, mlx_rows: dict | None, path: Path) -> None:
    """Tier 0's curve (step5_curve.json, in grey) with step 13's greedy points on it: one colour
    per model, a star where MLX scored it (Tier 0's harness), a diamond where vLLM did."""
    from flab import plot as fplot

    curve = T.read_json(T.LAB / "results" / "step5_curve.json")["result"]["lines"]
    fplot.use_style()
    fig, ax = fplot.plt.subplots(figsize=(10.5, 5.4))
    for family, pts in curve.items():
        ax.plot(
            [p["mean_tokens"] for p in pts],
            [p["accuracy"] for p in pts],
            marker="o",
            markersize=3,
            linewidth=1,
            color="0.6",
            alpha=0.8,
            linestyle="--" if "ceiling" in family else "-",
        )
        last = pts[-1]
        ax.annotate(
            family,
            (last["mean_tokens"], last["accuracy"]),
            fontsize=7,
            color="0.4",
            xytext=(4, 2),
            textcoords="offset points",
        )
    names = ["base"] + sorted(
        {n for rows in (vllm_rows, mlx_rows) if rows for n in rows if n.startswith("step13-")}
    )
    colours = dict(
        zip(names, fplot.plt.rcParams["axes.prop_cycle"].by_key()["color"], strict=False)
    )
    markers = {"mlx": ("*", 14), "vllm": ("D", 7)}
    for kind, rows in (("mlx", mlx_rows), ("vllm", vllm_rows)):
        for name in names:
            if not rows or name not in rows:
                continue
            r = rows[name]
            m, size = markers[kind]
            where = "MLX" if kind == "mlx" else "vLLM"
            label = label_of(name) + (
                " (Tier 0's own point)" if kind == "mlx" and name == "base" else ""
            )
            ax.plot(
                [r["mean_tokens"]],
                [r["accuracy"]],
                marker=m,
                markersize=size,
                linestyle="none",
                color=colours[name],
                label=f"{where}: {label}",
            )
    ax.set_xscale("log")
    ax.set_xlabel("mean generated tokens per problem (log scale)")
    ax.set_ylabel("accuracy on the 200 problems")
    ax.set_title("Qwen3-0.6B: Tier 0's curve (grey) and step 13's greedy answers")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.12, 1.0))
    fig.subplots_adjust(left=0.07, right=0.66)
    print(f"wrote {fplot.save(fig, path)}")


# --- scoring with MLX on a Mac (Tier 0's harness) ----------------------------------------------


def mlx_models(cfg: dict, base: Path) -> dict[str, Path]:
    """Each run's adapters (copied back from the GPU machine into models/<run>/adapter), merged
    onto Qwen3-0.6B at Tier 0's commit with PEFT on the CPU, once."""
    from .modelio import fetch_model
    from .train import merge_snapshot, stage_dir

    hub = fetch_model()
    out = {}
    for alpha in cfg["step13"]["alphas"]:
        name = stage_name(alpha)
        adapter = stage_dir(base, name) / "adapter"
        if not (adapter / "adapter_config.json").exists():
            raise SystemExit(f"no adapters at {adapter}; copy them back from the GPU machine")
        out[name] = merge_snapshot(hub, adapter, stage_dir(base, name) / "merged-mlx")
    return out


def run_mlx(cfg: dict, base: Path, out: Path) -> dict:
    """Greedy answers with Tier 0's code (modelio, loops.run_samples), for every trained model."""
    from . import data, loops, modelio
    from .shared import MAX_TOKENS, SEED

    problems = data.load_problems()
    easy = T.easy_ids(cfg)
    t0 = T.read_json(T.TIER0_SAMPLES)["result"]
    base_rows = [
        {
            "id": pid,
            "source": pid.split("-")[0],
            "correct": bool(g[0]),
            "tokens": g[1],
            "finish": "length" if g[1] >= MAX_TOKENS else "eos",
        }
        for pid, g in zip(t0["problem_ids"], t0["greedy"], strict=True)
    ]
    models = {"base": base_rows}
    paths = {"base (rerun on this Mac)": modelio.fetch_model(), **mlx_models(cfg, base)}
    for name, path in paths.items():
        model, tok = modelio.load(path)
        greedy = loops.run_samples(model, tok, problems, 1, MAX_TOKENS, 0.0, 1.0, SEED)
        models[name] = [
            {
                "id": p.id,
                "source": p.source,
                "correct": g[0].correct,
                "tokens": g[0].n_tokens,
                "finish": "length" if g[0].n_tokens >= MAX_TOKENS else "eos",
            }
            for p, g in zip(problems, greedy, strict=True)
        ]
        print(f"  {name}: accuracy {sum(r['correct'] for r in models[name]) / len(problems):.3f}")
        del model
    rows = compare(models, easy, cfg)
    rerun = models.pop("base (rerun on this Mac)")
    rows["base (rerun on this Mac)"]["same_verdict_as_tier0"] = sum(
        a["correct"] == b["correct"] for a, b in zip(rerun, base_rows, strict=True)
    )
    result = {
        "what": "Greedy answers of step 13's models with Tier 0's MLX code and settings. 'base' "
        "is Tier 0's own greedy run (results/step3_samples.json, on the M1 Pro); 'base (rerun "
        "on this Mac)' is the same code rerun here, to show how far a rerun moves.",
        "easy_problems": sorted(easy),
        "models": rows,
        "per_problem": {**models, "base (rerun on this Mac)": rerun},
        "config": cfg,
    }
    print(f"wrote {write_result(out / 'step13_mlx.json', result)}")
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--stage", help="train one run only, e.g. step13-alpha-0.2")
    p.add_argument("--stop-after", type=int, help="stop after N steps (to test resuming)")
    p.add_argument("--mlx", action="store_true", help="score the copied-back models with MLX")
    p.add_argument("--plot", action="store_true", help="redraw step13_curve.png from the results")
    p.add_argument("--in-process", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    cfg = T.load(smoke=a.smoke)
    base, out = T.root(__package__, a.smoke), T.results(__package__, a.smoke)
    if a.plot:
        files = [out / "step13_length.json", out / "step13_mlx.json"]
        rows = [T.read_json(f)["result"]["models"] if f.exists() else None for f in files]
        plot(rows[0], rows[1], out / "step13_curve.png")
        return
    if a.mlx:
        mlx_rows = run_mlx(cfg, base, out)
        vllm = out / "step13_length.json"
        vllm_rows = T.read_json(vllm)["result"]["models"] if vllm.exists() else None
        plot(vllm_rows, mlx_rows, out / "step13_curve.png")
        return
    alphas = cfg["step13"]["alphas"]
    names = [stage_name(x) for x in alphas]
    if a.stage:
        if a.stage not in names:
            raise SystemExit(f"--stage must be one of {names}")
        alphas = [alphas[names.index(a.stage)]]
    for alpha in alphas:
        name = stage_name(alpha)
        print(f"== step 13: {name}", flush=True)
        if T.on_gpu(cfg) and not a.in_process:
            args = ["--stage", name, "--in-process"]
            args += ["--stop-after", str(a.stop_after)] if a.stop_after else []
            T.child(__package__, "step13", args, a.smoke)
        else:
            meta = train(alpha, cfg, base, a.stop_after)
            if "stopped_at" in meta:
                print(f"{name}: stopped after step {meta['stopped_at']}; rerun to resume")
                return
    if a.in_process or a.stage:
        return
    from .train import final_dir, finished

    if any(finished(base, n) is None for n in names):
        print("not every run finished; rerun to resume")
        return
    policy = T.policy_dir(cfg, base)
    records = {"base": T.run_eval("base", policy, cfg, base, "greedy", __package__)}
    for n in names:
        records[n] = T.run_eval(n, final_dir(base, n), cfg, base, "greedy", __package__)
    models = {k: rows_of(r) for k, r in records.items()}
    easy = T.easy_ids(cfg)
    rows = compare(models, easy, cfg)
    for name, r in rows.items():
        print(
            f"{name}: accuracy {r['accuracy']:.3f}, {r['mean_tokens']:.0f} tokens; easy "
            f"{r['easy']['mean_tokens']:.0f} tokens"
            + (f", cut {r['easy_token_cut_vs_base']:.1%}" if "easy_token_cut_vs_base" in r else "")
        )
    runs = {}
    for n in names:
        meta = finished(base, n)
        runs[n] = {
            "record": {k: v for k, v in meta.items() if k != "log_history"},
            "log_history": meta["log_history"],
            "rollouts": T.rollouts(base, n),
        }
    result = {
        "easy_problems": sorted(easy),
        "easy_rule": f"at least {cfg['step13']['easy_min_right']} of Tier 0's 16 samples right",
        "models": rows,
        "per_problem": models,
        "eval_seconds": {k: r["seconds"] for k, r in records.items()},
        "runs": runs,
        "config": cfg,
    }
    print(f"wrote {write_result(out / 'step13_length.json', result)}")
    if not cfg["smoke"]:
        plot(rows, None, out / "step13_curve.png")


if __name__ == "__main__":
    main()
