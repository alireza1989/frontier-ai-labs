# Same as solution/step10.py: nothing to write in this file.
"""Step 10: test the sharpening claim. pass@k for k from 1 to 64, base model against RL model.

Run with ./run.sh step10 on the GPU machine after step 7. For the base model and step 7's GSM8K
model, 64 replies per problem on Tier 0's 200 problems (temperature 0.6 and top-p 0.95, my
choice; tier1.toml [eval]). From the number of right replies c out of n = 64 on each problem,
pass@k is the unbiased estimate 1 - C(n - c, k) / C(n, k) (metrics.pass_at_k),
averaged over the problems. With n = 64, pass@64 is simply the share of problems with at least
one right reply.

Yue et al. report that RL wins at k = 1 but the base model catches up or wins at large k: RL makes
the model pick right answers it could already reach more often (sharpening) rather than reach new
ones (expanding). The verdict sentence comes from two differences, RL minus base, at k = 1 and at
k = 64, each with a 95% interval from resampling the 200 problems (metrics.verdict says which
pattern counts as which). It also reports the smallest k at which the base model is at least as
good as RL, if there is one.

The same samples give the base model's self-consistency (majority vote over the first 4, 8, 16
and 64 replies), with tokens counted for every reply drawn, for step 11's table. Writes
step10_passk.json and step10_passk.png.
"""

from __future__ import annotations

import argparse

from flab import write_result

from . import tier1_config as C
from .evaluate import model_for, run_eval
from .metrics import bootstrap_diff, majority_correct, pass_curve, verdict

MODELS = {"base": "base model", "gsm8k": "after GRPO (step 7)"}


def counts(record: dict) -> list[int]:
    return [sum(it["correct"]) for it in record["items"]]


def self_consistency(record: dict, ns: list[int]) -> list[dict]:
    """Majority vote over each problem's first N replies, and the tokens those N replies cost."""
    rows = []
    for n in ns:
        right = [majority_correct(it["answers"][:n], it["gold"]) for it in record["items"]]
        tokens = [sum(it["tokens"][:n]) for it in record["items"]]
        rows.append(
            {
                "method": f"self-consistency, N = {n}",
                "n": n,
                "accuracy": sum(right) / len(right),
                "mean_tokens": sum(tokens) / len(tokens),
            }
        )
    return rows


def plot(ks: list[int], curves: dict[str, list[float]], path) -> None:
    from flab import plot as fplot

    fplot.use_style()
    fig, ax = fplot.plt.subplots()
    for name, values in curves.items():
        ax.plot(ks, [100 * v for v in values], marker="o", markersize=3, label=MODELS[name])
    ax.set_xscale("log", base=2)
    ax.set_xlabel("k (samples per problem)")
    ax.set_ylabel("pass@k (%)")
    ax.set_title("pass@k on the 200 problems")
    ax.legend()
    print(f"wrote {fplot.save(fig, path)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cfg = C.load(smoke=a.smoke)
    root, out = C.root(__package__, a.smoke), C.results(__package__, a.smoke)
    from .train import finished

    if finished(root, "gsm8k") is None:
        raise SystemExit("step 10 needs step 7's GSM8K model; run ./run.sh step7 first")
    records = {
        name: run_eval(name, model_for(name, cfg, root), cfg, root, "samples", __package__)
        for name in MODELS
    }
    n = cfg["eval"]["samples"]
    if n < 64 and not cfg["smoke"]:
        raise SystemExit(f"the brief's check needs at least 64 samples per problem, not {n}")
    ks = list(range(1, n + 1))
    c = {name: counts(r) for name, r in records.items()}
    curves = {name: pass_curve(c[name], n, ks) for name in records}
    d1 = bootstrap_diff(c["base"], c["gsm8k"], n, 1)
    dk = bootstrap_diff(c["base"], c["gsm8k"], n, n)
    sentence = verdict(d1, dk, n)
    catch_up = next((k for k in ks if curves["base"][k - 1] >= curves["gsm8k"][k - 1]), None)
    print(sentence)
    for k in (1, 2, 4, 8, 16, 32, 64):
        if k <= n:
            print(f"pass@{k}: base {curves['base'][k - 1]:.3f}, RL {curves['gsm8k'][k - 1]:.3f}")
    plot(ks, curves, out / "step10_passk.png")
    ns = [m for m in (4, 8, 16, 64) if m <= n]
    result = {
        "samples_per_problem": n,
        "sampling": {
            k: records["base"]["settings"][k] for k in ("temperature", "top_p", "max_tokens")
        },
        "ks": ks,
        "pass_at_k": curves,
        "diff_rl_minus_base": {"k1": d1, f"k{n}": dk},
        "verdict": sentence,
        "smallest_k_where_base_catches_up": catch_up,
        "correct_counts": c,
        "summary": {name: r["summary"] for name, r in records.items()},
        "base_self_consistency": self_consistency(records["base"], ns),
        "rl_self_consistency": self_consistency(records["gsm8k"], ns),
        "eval_seconds": {name: r["seconds"] for name, r in records.items()},
        "config": cfg,
    }
    print(f"wrote {write_result(out / 'step10_passk.json', result)}")


if __name__ == "__main__":
    main()
