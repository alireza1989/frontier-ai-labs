# Same as solution/smoke.py: nothing to write in this file.
"""A small check of the dLLM half of Tier 1 on a CPU: ./run.sh smoke (no GPU, a few minutes).

It runs in tier1/ like steps 5 to 7 (Fast-dLLM's code with transformers 4.49.0) but builds
2-layer LLaDA and Dream models with random weights and the real tokenizers, so it downloads only
the tokenizers (about 15 MB), Fast-dLLM's code and GSM8K's test split. It checks:

1. On one prompt, decode.generate gives the same tokens as Fast-dLLM's own functions, for each
   cache setting (and for LLaDA, its README's first run: no cache, one token a pass).
2. A batch of three prompts of different lengths gives each prompt the same tokens as running it
   alone: the left padding and the key mask change nothing.
3. Batched decoding with a threshold fills more than one token on some passes.

Random weights say nothing about quality or speed; this only tests the code paths. It writes
outputs/<package>-small/smoke.json and exits with an error if a check fails.
"""

from __future__ import annotations

import argparse

from flab import results_dir, write_result

from . import decode, fastdllm, gsm8k

OUT = results_dir(__package__)
GEN, BLOCK = 32, 8


def run(name: str) -> dict:
    wrapper = fastdllm.load(name, device="cpu", tiny=True)
    problems = gsm8k.load_problems(3)
    ids = [fastdllm.encode(wrapper, p["question"]) for p in problems]
    upstream = fastdllm.upstream_llada if name == "llada" else fastdllm.upstream_dream
    settings = [
        decode.Settings(GEN, BLOCK, threshold=0.9, cache="prefix", stop_early=False),
        decode.Settings(GEN, BLOCK, threshold=0.9, cache="dual", stop_early=False),
        decode.Settings(GEN, BLOCK, threshold=0.3, cache="dual", stop_early=False),
    ]
    if name == "llada":
        settings += [
            decode.Settings(GEN, BLOCK, threshold=None, steps=GEN, cache="none", stop_early=False),
            decode.Settings(
                GEN, BLOCK, threshold=None, steps=GEN // 2, cache="dual", stop_early=False
            ),
            decode.Settings(GEN, BLOCK, threshold=0.9, cache="none", stop_early=False),
        ]
    same_as_fastdllm = {}
    for s in settings:
        mine = decode.generate(wrapper, [ids[0]], s)
        theirs = upstream(wrapper, ids[0], s)
        same_as_fastdllm[s.label] = mine["tokens"][0] == theirs
        same = same_as_fastdllm[s.label]
        print(f"{name} {s.label}: same as Fast-dLLM: {same} ({mine['passes']} passes)")

    s = decode.Settings(GEN, BLOCK, threshold=0.3, cache="dual", stop_early=False)
    together = decode.generate(wrapper, ids, s)
    alone = [decode.generate(wrapper, [i], s)["tokens"][0] for i in ids]
    padding = [a == b for a, b in zip(together["tokens"], alone, strict=True)]
    print(f"{name}: prompts of {[len(i) for i in ids]} tokens, batch equals alone: {padding}")
    return {
        "prompt_tokens": [len(i) for i in ids],
        "same_as_fastdllm": same_as_fastdllm,
        "batch_equals_alone": padding,
        "batch_passes": together["passes"],
        "blocks": GEN // BLOCK,
        "parallel": together["passes"] < GEN,
    }


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    import torch

    torch.manual_seed(0)
    result = {
        "note": "2-layer models with random weights, on a CPU",
        "gen_length": GEN,
        "block_length": BLOCK,
    }
    for name in ("llada", "dream"):
        result[name] = run(name)
    print(f"wrote {write_result(OUT / 'smoke.json', result)}")
    failed = [
        f"{name}: {what}"
        for name in ("llada", "dream")
        for what, ok in [
            ("same as Fast-dLLM", all(result[name]["same_as_fastdllm"].values())),
            ("batch equals alone", all(result[name]["batch_equals_alone"])),
            ("parallel decoding filled several tokens in a pass", result[name]["parallel"]),
        ]
        if not ok
    ]
    if failed:
        raise SystemExit("smoke check failed: " + "; ".join(failed))
    print("smoke check passed")


if __name__ == "__main__":
    main()
