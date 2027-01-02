# Same as solution/step11.py: nothing to write in this file.
"""Step 11: follow Fast-dLLM v2's recipe to turn Qwen2.5-1.5B-Instruct into a block-diffusion model,
then measure the quality and speed it keeps.

Run with ./run.sh step11 on a Linux machine with one NVIDIA GPU with 40 GB (it ran on an A100
40 GB), in its own environment, tier2-fdv2/ (torch 2.7.1, transformers 4.53.1). blockdiff.py
explains the recipe.

    ./run.sh step11 data                  tokenize and pack the training data (CPU, about 10 min)
    ./run.sh step11 train                 the block-diffusion fine-tune (resumes after a stop)
    ./run.sh step11 train --objective=ar  the same data source, rows and steps with the AR loss, as
                                          a control (the paper's "Nemo-FT" baseline)
    ./run.sh step11 eval                  GSM8K for every model and setting that has no file yet
    ./run.sh step11 report                the summary and plots, from results/ (no GPU)

Scale. The paper fine-tuned on about 3.15 billion tokens (6,000 steps of 256 rows of 2,048) on 64
A100s. Here `--tokens` (default 40 million) on one A100, with steps of 32 rows.

Evaluation: the first 200 GSM8K test problems, with the prompt and answer check of steps 5 to 8
(gsm8k.py) and the same system message for every model, greedy, at most 512 new tokens. Every
model runs at batch 32 on all 200, and the main ones also at batch 1 on the first 50, for
latency. Throughput is measured as in Tier 1: tokens up to and including the stop token, over the
seconds from the prompts going in to the last answer coming out, with the GPU synchronised.
Block-diffusion models decode with Fast-dLLM's `batch_sample`: blocks of 32, sub-blocks of 8,
at threshold 1.0 (one token a pass, the paper's accuracy setting) and 0.9 (parallel), and 0.9
with its sub-block cache (the paper's speed setting). The AR models decode with transformers'
`generate` and its KV cache.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

from flab import results_dir, write_result

from . import blockdiff as bd
from . import gsm8k, measure

OUT = results_dir(__package__)
UNITS = OUT / "step11"
WORK = Path("outputs") / "step11"
N_BATCH32, N_BATCH1 = 200, 50
MAX_NEW = 512
SETTINGS = {
    "t1.0": {"threshold": 1.0, "use_block_cache": False},
    "t0.9": {"threshold": 0.9, "use_block_cache": False},
    "t0.9-cache": {"threshold": 0.9, "use_block_cache": True},
}


def data_path(objective: str) -> Path:
    return WORK / f"data_{objective}.npz"


def make_data(tokens: int) -> None:
    tok = bd.tokenizer()
    for objective, block in (("bd", bd.BLOCK), ("ar", None)):
        path = data_path(objective)
        if path.exists():
            print(f"{path} exists")
            continue
        info = bd.build_data(tok, tokens, path, block)
        info.update({"dataset": bd.DATA_REPO, "revision": bd.DATA_REVISION, "objective": objective})
        write_result(OUT / f"step11_data_{objective}.json", info)
        print(json.dumps(info))


def train(objective: str, batch: int, lr: float) -> None:
    import numpy as np

    rows = len(np.load(data_path(objective))["ids"])
    steps = rows // batch
    model = bd.converted() if objective == "bd" else bd.load_ar(None)
    out = WORK / objective
    log_path = out / "train_log.jsonl"
    out.mkdir(parents=True, exist_ok=True)
    if objective == "bd" and not (out / "step0.safetensors").exists():
        from safetensors.torch import save_model

        save_model(model, str(out / "step0.safetensors"))  # the starting point, evaluated too

    def log(row: dict) -> None:
        with log_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        if row["step"] % 10 == 0 or row["step"] == 1:
            print(json.dumps(row))

    info = bd.train(
        model,
        data_path(objective),
        out,
        batch=batch,
        lr=lr,
        warmup_share=500 / 6000,  # the paper's 500 warm-up steps of 6,000
        save_at=bd.save_points(steps),
        resume_every=100,
        log=log,
    )
    history = [json.loads(x) for x in log_path.read_text().splitlines()]
    write_result(
        OUT / f"step11_train_{objective}.json",
        {
            "objective": objective,
            "base": bd.BASE_REPO,
            "base_revision": bd.BASE_REVISION,
            "model_code": f"{bd.REF_REPO}@{bd.REF_REVISION} modeling.py"
            if objective == "bd"
            else "transformers Qwen2ForCausalLM",
            "lr": lr,
            "rows_per_step": batch,
            "seq_len": bd.SEQ_LEN,
            "tokens": info["steps"] * batch * bd.SEQ_LEN,
            "saved_steps": bd.save_points(steps) + [info["steps"]],
            **info,
            "tokens_per_second": info["steps"] * batch * bd.SEQ_LEN / info["seconds"],
            "peak_gib": max(h["peak_gib"] for h in history),
            "history": [
                {k: h[k] for k in ("step", "loss", "grad_norm", "lr", "tokens", "seconds")}
                for h in history
            ],
        },
    )


# --- evaluation ------------------------------------------------------------------------------


def batch_sample_fn():
    """Fast-dLLM's v2/generation_functions.py at the pinned commit (downloaded once)."""
    path = (
        Path("outputs") / "Fast-dLLM" / bd.FASTDLLM_COMMIT[:12] / "v2" / "generation_functions.py"
    )
    if not path.exists():
        url = f"https://raw.githubusercontent.com/NVlabs/Fast-dLLM/{bd.FASTDLLM_COMMIT}/v2/generation_functions.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r:
            path.write_bytes(r.read())
    spec = importlib.util.spec_from_file_location("fastdllm_v2_generation", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its @auto_docstring looks the module up by name
    spec.loader.exec_module(module)
    return module.Fast_dLLM_QwenForCausalLM.batch_sample


def prompts(tok, problems: list[dict]) -> list[list[int]]:
    return [
        tok.apply_chat_template(
            bd.messages(gsm8k.prompt(p["question"])), add_generation_prompt=True
        )
        for p in problems
    ]


def cut(ids: list[int]) -> tuple[list[int], bool]:
    """A reply's tokens up to and including the stop token, at most MAX_NEW, and whether it
    stopped."""
    ids = ids[:MAX_NEW]
    if bd.STOP_ID in ids:
        return ids[: ids.index(bd.STOP_ID) + 1], True
    return ids, False


def answer_bd(model, tok, sample, batch_ids: list[list[int]], setting: dict) -> list[list[int]]:
    """Fast-dLLM's batch_sample, called as its v2/eval.py does (prompts padded on the right with
    the mask token)."""
    import torch

    lens = [len(x) for x in batch_ids]
    width = max(lens)
    x = torch.tensor(
        [ids + [bd.MASK_ID] * (width - len(ids)) for ids in batch_ids], device=model.device
    )
    out = sample(
        model,
        x,
        tokenizer=tok,
        block_size=bd.BLOCK,
        small_block_size=bd.SUB_BLOCK,
        max_new_tokens=MAX_NEW,
        mask_id=bd.MASK_ID,
        min_len=min(lens),
        seq_len=torch.tensor(lens, device=model.device),
        stop_token=bd.STOP_ID,
        **setting,
    )
    return [out[i][lens[i] :].tolist() for i in range(len(batch_ids))]


def answer_ar(model, tok, batch_ids: list[list[int]]) -> list[list[int]]:
    import torch

    width = max(len(x) for x in batch_ids)
    pad = tok.pad_token_id
    x = torch.tensor([[pad] * (width - len(ids)) + ids for ids in batch_ids], device=model.device)
    mask = torch.tensor(
        [[0] * (width - len(ids)) + [1] * len(ids) for ids in batch_ids], device=model.device
    )
    out = model.generate(
        input_ids=x,
        attention_mask=mask,
        max_new_tokens=MAX_NEW,
        do_sample=False,
        eos_token_id=bd.STOP_ID,
        pad_token_id=pad,
        temperature=None,
        top_p=None,
        top_k=None,
    )
    return out[:, width:].tolist()


def run_unit(name: str, kind: str, model, tok, setting: str, batch: int) -> None:
    import torch

    n = N_BATCH32 if batch == 32 else N_BATCH1
    path = UNITS / f"{name}_{setting}_bs{batch}.json"
    if measure.skip(path):
        return
    problems = gsm8k.load_problems(n)
    ids = prompts(tok, problems)
    sample = batch_sample_fn() if kind == "bd" else None
    warm = ids[:batch]  # one untimed batch first (CUDA kernels, allocator)
    if kind == "bd":
        answer_bd(model, tok, sample, warm, SETTINGS[setting])
    else:
        answer_ar(model, tok, warm)
    records, waves = [], []
    for i in range(0, n, batch):
        part = ids[i : i + batch]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        raw = (
            answer_bd(model, tok, sample, part, SETTINGS[setting])
            if kind == "bd"
            else answer_ar(model, tok, part)
        )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        cuts = [cut(r) for r in raw]
        waves.append(
            {"size": len(part), "seconds": seconds, "tokens": sum(len(c) for c, _ in cuts)}
        )
        for p, (c, stopped) in zip(problems[i : i + batch], cuts, strict=True):
            reply = tok.decode(c, skip_special_tokens=True)
            records.append(
                {
                    "id": p["id"],
                    "reply": reply,
                    "answer": gsm8k.extract_answer(reply),
                    "gold": p["gold"],
                    "correct": gsm8k.is_correct(reply, p["gold"]),
                    "tokens": len(c),
                    "stopped": stopped,
                }
            )
    summary = measure.summarize(records, waves)
    write_result(
        path,
        {
            "model": name,
            "kind": kind,
            "setting": setting,
            "batch_size": batch,
            "max_new_tokens": MAX_NEW,
            "format": gsm8k.fingerprint(problems),
            "summary": summary,
            "waves": waves,
            "records": records,
        },
    )
    gzip_file(path)
    print(
        f"{name} {setting} bs{batch}: accuracy {summary['accuracy']:.3f}, "
        f"{summary['tokens_per_second']:.1f} tok/s"
    )


def gzip_file(path: Path) -> None:
    """Replace `path` with `path`.gz, as `gzip -9 -n` would (no name or time in the header)."""
    with open(path, "rb") as f, open(str(path) + ".gz", "wb") as out:
        with gzip.GzipFile(filename="", mode="wb", compresslevel=9, fileobj=out, mtime=0) as g:
            g.write(f.read())
    path.unlink()


def models_to_eval() -> list[tuple[str, str, Path | None, bool]]:
    """(name, kind, weights, main): `main` models also run at batch 1 and in every setting."""
    out = [("qwen", "ar", None, True), ("ref", "bd", None, True)]
    for objective in ("bd", "ar"):
        saved = sorted(
            (WORK / objective).glob("step*.safetensors"),
            key=lambda p: int(p.stem.removeprefix("step")),
        )
        for i, w in enumerate(saved):
            last = i == len(saved) - 1
            out.append((f"{objective}-{w.stem}", objective, w, last))
    return out


def evaluate(only: str | None) -> None:
    """Every model and setting without a result file; `only` (a comma-separated list of name
    prefixes) limits it, so two machines can share the work."""
    import torch

    tok = bd.tokenizer()
    prefixes = tuple(only.split(",")) if only else ("",)
    for name, kind, weights, main in models_to_eval():
        if not name.startswith(prefixes):
            continue
        if kind == "ar":
            settings = ["greedy"]
        else:
            settings = list(SETTINGS) if main else ["t1.0", "t0.9"]
        units = [(s, b) for s in settings for b in ((32, 1) if main else (32,))]
        if all(measure.skip(UNITS / f"{name}_{s}_bs{b}.json") for s, b in units):
            continue
        model = bd.load_ar(weights) if kind == "ar" else bd.load_bd(weights)
        model.eval()
        with torch.no_grad():
            for s, b in units:
                run_unit(name, kind, model, tok, s, b)
        del model
        torch.cuda.empty_cache()


# --- report ------------------------------------------------------------------------------------


def wave_times(unit: dict) -> dict[bool, list[float] | None]:
    """The [shortest, longest] seconds of a unit's waves (batches), split by whether the wave
    holds a reply cut off at MAX_NEW tokens. A wave ends with its slowest reply, so at batch 32
    the time mostly follows the longest reply in it."""
    size = unit["batch_size"]
    out: dict[bool, list[float]] = {True: [], False: []}
    for i, w in enumerate(unit["waves"]):
        part = unit["records"][i * size : (i + 1) * size]
        out[any(r["tokens"] >= MAX_NEW for r in part)].append(w["seconds"])
    return {k: [min(v), max(v)] if v else None for k, v in out.items()}


def report() -> None:
    units = measure.read_units(UNITS)
    if not units:
        raise SystemExit(f"no result files in {UNITS}")
    fp = {n: gsm8k.expected_fingerprint(n) for n in (N_BATCH32, N_BATCH1)}
    bad = [measure.unit_name(u) for u in units if u["format"] != fp[u["summary"]["problems"]]]
    if bad:
        raise SystemExit(f"prompt or problems differ from the current code's in: {bad}")
    train_info = {
        o: json.loads((OUT / f"step11_train_{o}.json").read_text())["result"]
        for o in ("bd", "ar")
        if (OUT / f"step11_train_{o}.json").exists()
    }
    rows = []
    for u in units:
        s = u["summary"]
        step = int(u["model"].split("step")[1]) if "-step" in u["model"] else None
        tokens = None
        if step is not None:
            t = train_info[u["kind"]]
            tokens = step * t["rows_per_step"] * t["seq_len"]
        first50 = [r for r in u["records"] if r["id"] < N_BATCH1]
        waves = wave_times(u)
        rows.append(
            {
                "model": u["model"],
                "kind": u["kind"],
                "setting": u["setting"],
                "batch_size": u["batch_size"],
                "train_step": step,
                "train_tokens": tokens,
                **{
                    k: s[k]
                    for k in (
                        "problems",
                        "accuracy",
                        "tokens_per_second",
                        "mean_tokens",
                        "truncated",
                    )
                },
                "accuracy_first_50": sum(r["correct"] for r in first50) / len(first50),
                "wave_seconds_with_a_512_token_reply": waves[True],
                "wave_seconds_without": waves[False],
            }
        )
    rows.sort(key=lambda r: (r["model"], r["setting"], r["batch_size"]))
    write_result(
        OUT / "step11_convert.json",
        {
            "what": "Qwen2.5-1.5B-Instruct turned into a block-diffusion model with Fast-dLLM v2's "
            "recipe, against the AR model and NVIDIA's own conversion, on 200 GSM8K problems",
            "formats_match": True,
            "paper_scale": {"tokens": 6000 * 256 * 2048, "gpus": 64, "gpu": "A100", "hours": 8},
            "train": {
                o: {k: v for k, v in t.items() if k != "history"} for o, t in train_info.items()
            },
            "rows": rows,
        },
    )
    plot(rows, train_info, OUT / "step11_convert.png")
    for r in rows:
        print(r)


def plot(rows: list[dict], train_info: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    from flab import plot as fplot

    fplot.use_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ax = axes[0]
    for o, t in train_info.items():
        h = t["history"]
        ax.plot([x["tokens"] / 1e6 for x in h], [x["loss"] for x in h], label=f"{o} loss", lw=0.8)
    ax.set_xlabel("training tokens (millions)")
    ax.set_ylabel("training loss")
    ax.legend()
    ax = axes[1]
    curves = (
        ("bd", "t1.0", "block diffusion, threshold 1.0"),
        ("bd", "t0.9", "block diffusion, threshold 0.9"),
        ("ar", "greedy", "AR control (same data source, rows, steps)"),
    )
    for kind, setting, label in curves:
        pts = sorted(
            (r["train_tokens"], r["accuracy"])
            for r in rows
            if r["kind"] == kind
            and r["setting"] == setting
            and r["batch_size"] == 32
            and r["train_tokens"] is not None
        )
        ax.plot([p[0] / 1e6 for p in pts], [p[1] for p in pts], marker="o", label=label)
    for r in rows:
        if (
            r["batch_size"] == 32
            and r["model"] in ("qwen", "ref")
            and r["setting"] in ("greedy", "t1.0")
        ):
            ax.axhline(
                r["accuracy"], ls="--", lw=0.8, color="grey" if r["model"] == "qwen" else "black"
            )
            name = "Qwen2.5-1.5B-Instruct" if r["model"] == "qwen" else "Fast_dLLM_v2_1.5B (NVIDIA)"
            ax.annotate(name, (0, r["accuracy"]), fontsize=8, va="bottom")
    ax.set_xlabel("training tokens (millions)")
    ax.set_ylabel("GSM8K accuracy, 200 problems")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax = axes[2]
    finals = {}
    for r in rows:  # the last saved step of each fine-tune
        if r["train_step"] is not None:
            finals[r["kind"]] = max(finals.get(r["kind"], 0), r["train_step"])
    names = {"qwen": "Qwen2.5 (AR)", "ref": "NVIDIA's v2", f"bd-step{finals.get('bd')}": "mine",
             f"ar-step{finals.get('ar')}": "AR control"}  # fmt: skip
    for b, m in ((1, "o"), (32, "s")):
        for r in rows:
            if r["batch_size"] == b and r["model"] in names:
                x, y = r["tokens_per_second"], r["accuracy_first_50"]
                ax.scatter(x, y, marker=m, color="tab:blue" if b == 1 else "tab:orange")
                ax.annotate(f"{names[r['model']]} {r['setting']}", (x, y), fontsize=6)
    ax.set_title("circles: batch 1, squares: batch 32 (first 50 problems)", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("tokens per second (log)")
    ax.set_ylabel("GSM8K accuracy, first 50 problems")
    fig.tight_layout()
    fplot.save(fig, path)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "stage", nargs="?", default="all", choices=["all", "data", "train", "eval", "report"]
    )
    p.add_argument("--objective", default="bd", choices=["bd", "ar"])
    p.add_argument("--tokens", type=int, default=40_000_000, help="training tokens (rows of 2,048)")
    p.add_argument("--batch", type=int, default=32, help="rows of 2,048 tokens per optimizer step")
    p.add_argument("--lr", type=float, default=2e-5, help="the paper's rate for the 1.5B model")
    p.add_argument(
        "--only", help="eval: only models whose names start with these (comma-separated)"
    )
    a = p.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if a.stage in ("all", "data"):
        make_data(a.tokens)
    if a.stage in ("all", "train"):
        train(a.objective, a.batch, a.lr)
    if a.stage in ("all", "eval"):
        evaluate(a.only)
    if a.stage in ("all", "report"):
        report()


if __name__ == "__main__":
    main()
