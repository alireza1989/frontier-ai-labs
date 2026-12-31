# Same as solution/bench.py: nothing to write in this file.
"""Run one unit of steps 5 to 7: a model, a setting and a batch size over a list of problems.

`dllm_unit` runs in `tier1/` (Fast-dLLM's models), `ar_unit` in `tier1-vllm/` (vLLM). Both write
the same fields, so the reports treat the three models the same way: the records (one per
problem), the batches ("waves") with their seconds and tokens, and the summary from
measure.summarize. Every file also stores gsm8k.fingerprint, the hash of the prompt template, the
answer patterns and the questions it ran, and the reports check it against the hash the current
code gives for that many problems (measure.check_formats).
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from flab import write_result

from . import gsm8k, measure


def settings(setting: dict, gen_length: int = measure.GEN_LENGTH):
    from .decode import Settings

    return Settings(gen_length=gen_length, **setting)


def dllm_unit(wrapper, name: str, problems: list[dict], setting: dict, batch: int, path: Path):
    """Answer `problems` with a dLLM at `setting` in batches of `batch` and write the unit file."""
    from . import fastdllm

    s = settings(setting)
    records, waves = fastdllm.answer(wrapper, problems, s, batch)
    waves = [asdict(w) for w in waves]
    result = {
        "model": name,
        "repo": fastdllm.MODELS[name]["repo"],
        "revision": fastdllm.MODELS[name]["revision"],
        "fastdllm_commit": fastdllm.FASTDLLM_COMMIT,
        "setting": {**setting, "gen_length": s.gen_length, "stop_early": s.stop_early},
        "label": s.label,
        "batch_size": batch,
        "format": gsm8k.fingerprint(problems),
        "summary": measure.summarize(records, waves),
        "mean_passes_per_batch": sum(w["passes"] for w in waves) / len(waves),
        "waves": waves,
        "records": records,
    }
    write_result(path, result)
    _print(name, s.label, batch, result["summary"])
    return result


def ar_server(log: Path):
    from . import serve

    cmd = serve.command(measure.AR_REPO, measure.AR_REVISION)
    return serve.Server(cmd, log)


def ar_unit(server, problems: list[dict], batch: int, path: Path):
    """Answer `problems` with the vLLM server, `batch` requests at a time, and write the unit."""
    from . import serve

    client = server.client()
    records, waves = [], []
    for i in range(0, len(problems), batch):
        part = problems[i : i + batch]
        out, seconds = serve.batch(
            client, [gsm8k.prompt(p["question"]) for p in part], measure.GEN_LENGTH
        )
        waves.append(
            {"size": len(part), "seconds": seconds, "tokens": sum(o["tokens"] for o in out)}
        )
        for p, o in zip(part, out, strict=True):
            records.append(
                {
                    "id": p["id"],
                    "reply": o["reply"],
                    "answer": gsm8k.extract_answer(o["reply"]),
                    "gold": p["gold"],
                    "correct": gsm8k.is_correct(o["reply"], p["gold"]),
                    "tokens": o["tokens"],
                    "stopped": o["stopped"],
                }
            )
    result = {
        "model": measure.AR,
        "repo": measure.AR_REPO,
        "revision": measure.AR_REVISION,
        "server": "vllm serve, greedy, max_tokens " + str(measure.GEN_LENGTH),
        "label": "vllm",
        "batch_size": batch,
        "format": gsm8k.fingerprint(problems),
        "summary": measure.summarize(records, waves),
        "waves": waves,
        "records": records,
    }
    write_result(path, result)
    _print(measure.AR, "vllm", batch, result["summary"])
    return result


def warm_up_ar(server) -> None:
    """One untimed request, so the server's first-request costs are not in a timing."""
    from . import serve

    serve.ask(server.client(), gsm8k.prompt("What is 2 + 3?"), 16)


def _print(name: str, label: str, batch: int, s: dict) -> None:
    print(
        f"{name:6s} {label:16s} batch {batch:3d}: accuracy {s['accuracy']:.3f} on {s['problems']}, "
        f"{s['tokens_per_second']:.1f} tokens/s ({s['tokens']} tokens in {s['seconds']:.1f} s)"
    )
