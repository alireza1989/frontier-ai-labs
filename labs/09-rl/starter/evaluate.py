# Same as solution/evaluate.py: nothing to write in this file.
"""Step 11's scoring: the base model and each trained adapter on the held-out tasks.

    python -m solution.evaluate [--smoke]

Every model answers every held-out task `samples` times with the training sampling settings
(temperature 1, one reply) and once greedily. Replies are scored by `rollout.score`, the function
the training loop uses, so a reply gets the same reward here as it would in training. The base
model and the `main` adapter also answer the training tasks they were trained on, so the two
gains can be set side by side. Each model's scores are saved under evals/ and reused when the
settings and the adapter are the same.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import calibrate as cal
from . import loop, rlconfig
from . import rollout as R

SCORED_RUNS = ("main", "lag1", "lag2", "no_tis", "fp16")


def models_to_score(root: Path) -> dict[str, Path | None]:
    """ "base" and every finished run that step 11 compares (the step 7 runs are too short)."""
    out: dict[str, Path | None] = {"base": None}
    for name in SCORED_RUNS:
        if loop.finished(root, name):
            out[name] = rlconfig.run_dir(root, name) / "final"
    return out


def score_model(sampler, tok, adapter, version, tasks, dbs, cfg) -> dict:
    """Sampled and greedy replies of one model on `tasks`, scored as in training."""
    run, e = cfg["runs"]["main"], cfg["eval"]
    sampler.set_adapter(adapter, version)
    by_id = {t["id"]: t for t in tasks}
    out = {}
    for mode, temperature, k in (("sampled", run["temperature"], e["samples"]), ("greedy", 0.0, 1)):
        jobs = [(t, g) for g, t in enumerate(tasks) for _ in range(k)]
        eps = R.rollout(
            sampler, tok, jobs, dbs, 1, e["max_tokens"], run["max_model_len"], temperature
        )
        R.score(eps, by_id, dbs)
        rates = cal.pass_rates([{"id": x.task_id, "reward": x.reward} for x in eps])
        out[mode] = {
            "samples_per_task": k,
            "mean_reward": sum(x.reward for x in eps) / len(eps),
            "pass_rate": sum(rates.values()) / len(rates),
            "by_level": cal.by_level(rates, tasks),
            "pass_rates": rates,
        }
        if mode == "greedy":
            out["greedy_replies"] = {x.task_id: {"reply": x.reply, "reward": x.reward} for x in eps}
    return out


def evaluate(cfg: dict, root: Path) -> dict:
    heldout = loop.read_tasks("heldout")
    if cfg["eval"].get("heldout_tasks"):
        heldout = heldout[: cfg["eval"]["heldout_tasks"]]
    train_pool = loop.training_pool(root)
    ref = loop.model_ref(cfg, root)
    run = loop.run_settings(cfg, "main")
    sampler = loop.make_sampler(
        run, ref, loop.use_vllm(cfg), loop.trainer_device(run, cfg["smoke"])
    )
    tok = loop.load_tokenizer(ref)
    dbs = loop.databases(root)
    results = {}
    for version, (name, adapter) in enumerate(models_to_score(root).items(), start=10_000):
        meta = json.loads((adapter / "flab_run.json").read_text()) if adapter else None
        for split, tasks in (("heldout", heldout), ("train", train_pool)):
            if split == "train" and name not in ("base", "main"):
                continue
            settings = {
                "eval": cfg["eval"],
                "model": cfg["model"],
                "split": [t["id"] for t in tasks],
                "adapter": meta and meta["finished_at"],
                "smoke": cfg["smoke"],
            }
            path = root / "evals" / f"{name}-{split}.json"
            if path.exists() and json.loads(path.read_text())["digest"] == rlconfig.digest(
                settings
            ):
                results[f"{name}/{split}"] = json.loads(path.read_text())
                continue
            scores = score_model(sampler, tok, adapter, version, tasks, dbs, cfg)
            record = {
                "model": name,
                "split": split,
                "digest": rlconfig.digest(settings),
                "tasks": len(tasks),
                **scores,
            }
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, indent=2) + "\n")
            results[f"{name}/{split}"] = record
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = rlconfig.load(a.smoke)
    for key, r in evaluate(cfg, rlconfig.root(__package__, a.smoke)).items():
        print(key, {m: round(r[m]["pass_rate"], 3) for m in ("sampled", "greedy")})


if __name__ == "__main__":
    main()
