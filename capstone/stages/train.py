"""Week 21, train: base model -> distilled -> GRPO on maths -> GRPO on SQL, each checkpoint gated
on the forgetting suite, then one scoreboard for the base and the final model.

    ./run.sh train --small    on a laptop: a tiny random model and each lab's smoke sizes
    ./run.sh train            on one H100: needs every PRE-REGISTER value in configs/train.toml
                              and configs/model.toml, and stops if a checkpoint fails the gate

Parts, in order (lab: what runs):

    base       09: --small only, make the tiny random base model (lab 09's tiny.make)
    distill    08: teacher traces and LoRA SFT on them (lab 08 step 11's traces and SFT)
    gate       19: the forgetting suite on the distilled model against the base
    math_rl    08: GRPO on GSM8K from the distilled model (lab 08's distill_rl run)
    gate       19: the same on the maths model
    sql_calibrate 09: lab 09's calibration of the SQL tasks for the maths model
    sql_rl     09: lab 09's GRPO loop on the SQL tasks, adapter merged
    gate       19: the same on the SQL model, which is the trained model if it passes
    scoreboard 07: GSM8K, MATH-500 and IFEval for the base and the trained model

Each lab works in a folder named after a digest of its merged config and its start model, so a
rerun with other settings starts afresh rather than reuse a finished run made with the old ones.

Writes <results>/train.json: each part's record (with the lab environment it ran in), the gates,
the GPU-hours of each part, and the path of the trained model for the next stages.
"""

from __future__ import annotations

import sys
import time

from . import common as c

STAGE = "train"


def lab_env(mode: c.Mode) -> str | None:
    """Labs 07, 08, 09 and 19 keep their CUDA builds in tier1/; smoke runs use the main one."""
    return None if mode.small else "tier1"


def overrides_08(cfgs: dict, small: bool) -> dict:
    """The capstone's settings in lab 08's tier1.toml. --small changes nothing: the lab's smoke
    tables pick tiny models, made-up traces and a few steps."""
    if small:
        return {}
    m, d = cfgs["model"]["model"], cfgs["train"]["distill"]
    steps = cfgs["train"]["grpo"]["math_steps"]
    return {
        "models": {
            "base": m["base"],
            "base_revision": m["revision"],
            "teacher": d["teacher"],
            "teacher_revision": d["teacher_revision"],
        },
        "traces": {
            "teacher_prompts": d["teacher_prompts"],
            "keep": d["traces"],
            "min_keep": d["min_traces"],
        },
        # Lab 08's config check wants the runs it compares to share their length; only
        # distill_rl runs here.
        "runs": {
            "gsm8k": {"steps": steps, "snapshot_steps": []},
            "gsm8k_fixed": {"steps": steps},
            "distill_rl": {"steps": steps},
        },
    }


def overrides_09(cfgs: dict, small: bool) -> dict:
    """One H100, so vLLM and the trainer share it (lab 09's "colocate" layout), and the run's
    length. Lab 09's other runs take the same length so its config check still holds."""
    if small:
        return {}
    steps = cfgs["train"]["grpo"]["sql_steps"]
    return {"train": {"layout": "colocate", "steps": steps}, "runs": {"main": {"steps": steps}}}


def max_drop(cfgs: dict, small: bool) -> float:
    return cfgs["train"]["small" if small else "gate"]["max_drop_points"]


def plan(mode: c.Mode, cfgs: dict) -> list[dict]:
    """The parts in order: name, lab, driver, environment and spec. Paths are filled at run
    time from earlier parts' records ("from": the part whose model to start from)."""
    env = lab_env(mode)
    gate = {"lab": "19-continual", "driver": "lab19_gate.py", "env": env, "spec": {}}
    parts = []
    if mode.small:
        dest = str(mode.outputs / "models" / "base")
        parts.append(
            {
                "name": "base",
                "lab": "09-rl",
                "driver": "lab09_sql.py",
                "env": None,
                "spec": {"action": "tiny", "dest": dest},
            }
        )
    parts += [
        {
            "name": "distill",
            "lab": "08-thinking",
            "driver": "lab08_train.py",
            "env": env,
            "spec": {"action": "distill"},
            "config": overrides_08(cfgs, mode.small),
        },
        {**gate, "name": "gate_distill", "gate": "distill"},
        {
            "name": "math_rl",
            "lab": "08-thinking",
            "driver": "lab08_train.py",
            "env": env,
            "spec": {"action": "math_rl"},
            "config": overrides_08(cfgs, mode.small),
        },
        {**gate, "name": "gate_math_rl", "gate": "math_rl"},
        # Lab 09 runs its calibration and its training in separate processes (loop.ensure),
        # because vLLM holds its GPU memory until its process ends; so do these two parts.
        {
            "name": "sql_calibrate",
            "lab": "09-rl",
            "driver": "lab09_sql.py",
            "env": env,
            "spec": {"action": "sql_calibrate"},
            "config": overrides_09(cfgs, mode.small),
            "from": "math_rl",
        },
        {
            "name": "sql_rl",
            "lab": "09-rl",
            "driver": "lab09_sql.py",
            "env": env,
            "spec": {"action": "sql_rl", "dest": str(mode.outputs / "models" / "trained")},
            "config": overrides_09(cfgs, mode.small),
            "from": "math_rl",
        },
        {**gate, "name": "gate_sql_rl", "gate": "sql_rl"},
    ]
    for label in ("base", "trained"):
        parts.append(
            {
                "name": f"scoreboard_{label}",
                "lab": "07-posttraining",
                "driver": "lab07_scoreboard.py",
                "env": env,
                "spec": {"label": label},
                "score": label,
            }
        )
    return parts


def run(mode: c.Mode, cfgs: dict) -> dict:
    base = c.base_model(mode, cfgs)
    limit = max_drop(cfgs, mode.small)
    records: dict[str, dict] = {}
    models = {"base": base}
    t0 = time.perf_counter()
    for part in plan(mode, cfgs):
        spec = dict(part["spec"], base=base)
        extra_env, config, starts = {}, None, [base]
        if "config" in part:
            path = mode.work / "configs" / f"{part['lab']}.toml"
            config = c.lab_config(part["lab"], part["config"], path)
            extra_env["FLAB_TIER1_CONFIG"] = str(config)
        if "from" in part:
            spec["start"] = models[part["from"]]
            starts = [models[part["from"]]]
        if "gate" in part:
            spec |= {"checkpoint": models[part["gate"]], "label": part["gate"], "max_drop": limit}
            spec["base_digest"] = c.model_digest(base)
        if "score" in part:
            # Lab 07 reuses a saved score by label and settings; the label carries the
            # model's digest, so a retrained model is scored again.
            model = models[part["score"]]
            spec |= {"model": model, "row": part["score"]}
            spec["label"] = f"{part['score']}-{c.model_digest(model)}"
        folder = c.work_folder(part["lab"], config, *starts) if config else None
        rec = c.run_driver(
            mode, part["name"], part["lab"], part["driver"], spec, part["env"], extra_env, folder
        )
        records[part["name"]] = rec
        result = rec["result"]
        if "model" in result and part["name"] != "base":
            models[part["name"]] = c.model_ref(result["model"])
        if part["name"] == "sql_rl":
            models["trained"] = models["sql_rl"]
        if "gate" in part and not result["passed"]:
            print(f"{part['gate']} failed the forgetting gate; stopping here.", file=sys.stderr)
            c.write_stage(mode, summary(mode, records, models, t0, stopped=part["name"]))
            sys.exit(c.EXIT_GATE)
    return summary(mode, records, models, t0)


def summary(mode: c.Mode, records: dict, models: dict, t0: float, stopped: str | None = None):
    gpu_hours = {
        k: r["result"]["gpu_hours"] for k, r in records.items() if "gpu_hours" in r["result"]
    }
    gates = {
        r["result"]["checkpoint"]: {
            k: r["result"][k] for k in ("drop_points", "max_drop_points", "passed")
        }
        for k, r in records.items()
        if k.startswith("gate_")
    }
    scoreboard = {
        r["result"]["row"]: {b: v["headline"] for b, v in r["result"]["benchmarks"].items()}
        for k, r in records.items()
        if k.startswith("scoreboard_")
    }
    return {
        "status": f"stopped at {stopped}" if stopped else "finished",
        "base_model": models["base"],
        "final_model": None if stopped else models.get("trained"),
        "gates": gates,
        "scoreboard": scoreboard,
        "training_gpu_hours": gpu_hours,
        "part_seconds": {k: r["seconds"] for k, r in records.items()},
        "stage_seconds": time.perf_counter() - t0,
        "parts": records,
    }


def main(argv: list[str] | None = None) -> None:
    a = c.stage_args(STAGE, argv)
    cfgs = c.load_configs()
    mode = c.Mode(a.small, STAGE)
    if a.plan:
        for p in plan(mode, cfgs):
            print(f"{p['name']:18} {p['lab']:16} {p['driver']:22} env {p['env'] or 'main'}")
        return
    if not a.small:
        c.refuse_full(cfgs, STAGE)
    c.write_stage(mode, run(mode, cfgs))


if __name__ == "__main__":
    main()
