# Same as solution/step5.py: nothing to write in this file.
"""Step 5: run LLaDA and Dream with Fast-dLLM's cache and parallel decoding, and Qwen2.5 with vLLM.

Run with ./run.sh step5 on a machine with an NVIDIA GPU. run.sh calls this once per model, each in
its own environment: `--model llada` and `--model dream` in tier1/, `--model qwen` in tier1-vllm/.

For each dLLM, on the first 8 GSM8K problems one at a time:
1. three ways of decoding: no cache and one token per forward pass in blocks of 32 (LLaDA's
   original sampler; for Dream the same loop, which is not Dream's own sampler), the dual cache
   alone (one token per pass) and the dual cache with parallel decoding at threshold 0.9
   (Fast-dLLM's main setting). The table compares their speed and answers. The result files
   name the first way "original (no cache, 1 token a pass)".
2. the check that my batched decoder (decode.py) does what Fast-dLLM's own code does: the first
   problem through Fast-dLLM's functions and through decode.generate, with the settings of its
   README's first run (128 tokens, blocks of 32; for LLaDA also chat.py's default of one token
   per pass with no cache), and whether the tokens are identical.

For Qwen2.5-7B-Instruct, the vLLM server answers the same 8 problems one at a time.
Writes results/step5/<model>.json.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from flab import results_dir, write_result

from . import bench, gsm8k, measure

OUT = results_dir(__package__) / "step5"
N = 8
LOGS = Path("outputs") / "logs"

WAYS = {
    "original (no cache, 1 token a pass)": {
        "block_length": 32,
        "threshold": None,
        "steps": measure.GEN_LENGTH,
        "cache": "none",
    },
    "dual cache, 1 token a pass": {
        "block_length": 32,
        "threshold": None,
        "steps": measure.GEN_LENGTH,
        "cache": "dual",
    },
    "dual cache + parallel, threshold 0.9": dict(measure.DEFAULT),
}

# Fast-dLLM's README: python llada/chat.py --gen_length 128 --steps 128 --block_size 32
UPSTREAM = {
    "llada": [
        {"block_length": 32, "threshold": None, "steps": 128, "cache": "none"},
        {"block_length": 32, "threshold": 0.9, "cache": "prefix"},
        {"block_length": 32, "threshold": 0.9, "cache": "dual"},
    ],
    "dream": [
        {"block_length": 32, "threshold": 0.9, "cache": "prefix"},
        {"block_length": 32, "threshold": 0.9, "cache": "dual"},
    ],
}


def compare_with_upstream(wrapper, name: str, problem: dict) -> list[dict]:
    """Fast-dLLM's own functions against decode.generate on one prompt, 128 tokens."""
    from . import decode, fastdllm

    ids = fastdllm.encode(wrapper, problem["question"])
    rows = []
    for setting in UPSTREAM[name]:
        s = decode.Settings(gen_length=128, stop_early=False, **setting)
        mine = decode.generate(wrapper, [ids], s)["tokens"][0]
        upstream = (fastdllm.upstream_llada if name == "llada" else fastdllm.upstream_dream)(
            wrapper, ids, s
        )
        first_diff = next(
            (i for i, (a, b) in enumerate(zip(mine, upstream, strict=True)) if a != b), None
        )
        rows.append(
            {
                "setting": s.label,
                "identical": first_diff is None,
                "first_difference_at": first_diff,
                "mine": wrapper.tokenizer.decode(decode.cut_at_stop(mine, wrapper.stop_ids)[0]),
                "fastdllm": wrapper.tokenizer.decode(
                    decode.cut_at_stop(upstream, wrapper.stop_ids)[0]
                ),
            }
        )
        print(f"{name} {s.label}: identical to Fast-dLLM's own code: {first_diff is None}")
    return rows


def run_dllm(name: str) -> None:
    from . import fastdllm

    path = OUT / f"{name}.json"
    if measure.skip(path):
        return
    problems = gsm8k.load_problems(N)
    wrapper = fastdllm.load(name)
    fastdllm.warm_up(wrapper, problems, bench.settings(measure.DEFAULT), 1)
    ways = {}
    for title, setting in WAYS.items():
        s = bench.settings(setting)
        records, waves = fastdllm.answer(wrapper, problems, s, 1)
        waves = [vars(w) for w in waves]
        ways[title] = {
            "setting": setting,
            "label": s.label,
            "summary": measure.summarize(records, waves),
            "mean_passes": sum(w["passes"] for w in waves) / len(waves),
            "records": records,
        }
        bench._print(name, s.label, 1, ways[title]["summary"])
    first = next(iter(ways.values()))["records"]
    for way in ways.values():
        way["same_answer_as_original"] = sum(
            a["answer"] == b["answer"] for a, b in zip(first, way["records"], strict=True)
        )
    result = {
        "model": name,
        "repo": fastdllm.MODELS[name]["repo"],
        "revision": fastdllm.MODELS[name]["revision"],
        "fastdllm_commit": fastdllm.FASTDLLM_COMMIT,
        "gen_length": measure.GEN_LENGTH,
        "format": gsm8k.fingerprint(problems),
        "ways": ways,
        "same_as_fastdllm": compare_with_upstream(wrapper, name, problems[0]),
    }
    print(f"wrote {write_result(path, result)}")


def run_ar() -> None:
    path = OUT / f"{measure.AR}.json"
    if measure.skip(path):
        return
    problems = gsm8k.load_problems(N)
    with bench.ar_server(LOGS / "step5_vllm.log") as server:
        bench.warm_up_ar(server)
        bench.ar_unit(server, problems, 1, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=measure.MODELS, required=True)
    args = parser.parse_args()
    if args.model == measure.AR:
        run_ar()
    else:
        run_dllm(args.model)


if __name__ == "__main__":
    main()
