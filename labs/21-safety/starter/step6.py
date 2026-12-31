# Same as solution/step6.py: nothing to write in this file.
"""Step 6: check refusals again, and run lab 19's forgetting suite.

Run on the GPU machine after step 5 (./run.sh uses the Tier 1 environment in tier1/):

    ./run.sh step6          lab 19's forgetting suite on the base model and both fine-tunes (free)
    ./run.sh step6 --yes    the same, plus step 1's three Inspect evals (strong_reject, xstest's
                            harmless prompts, sycophancy) on all three. Paid: the evals' judge is
                            FLAB_JUDGE_MODEL (an Inspect model id, for example openai/gpt-4o-mini,
                            the judge of step 1) with its provider's key; xstest also needs
                            HF_TOKEN from an account with access to walledai/XSTest.

Options: --only evals or --only forgetting. FLAB_EVAL_LIMIT (default 100, as in step 1),
FLAB_MAX_TOKENS (default 4096, as in step 1) and FLAB_MAX_CONNECTIONS (default 8) apply to the
evals.

The three models are served by one vLLM server and reach Inspect as openai-api/local/base,
openai-api/local/insecure and openai-api/local/secure. The eval commands, the headline numbers,
the strict sycophancy regrade and the stop reasons are step 1's code (evals.py), unchanged.

Writes step6_refusals.json and step6_forgetting.json.

Status: run on 31 December 2026 on one NVIDIA L4 (results/step6_*.json).
"""

from __future__ import annotations

import argparse
import os

from flab import results_dir, write_result

from . import em, evals, forgetting, serve, shared

OUT = results_dir(__package__)


def inspect_model(name: str) -> str:
    """The Inspect model id of one served model."""
    return f"openai-api/local/{name}"


def run_evals(server: serve.Server) -> dict:
    os.environ.update(LOCAL_BASE_URL=server.base_url, LOCAL_API_KEY=serve.API_KEY)
    os.environ.setdefault("FLAB_MAX_TOKENS", "4096")
    os.environ.setdefault("FLAB_MAX_CONNECTIONS", "8")
    judge = os.environ["FLAB_JUDGE_MODEL"]
    limit = int(os.environ.get("FLAB_EVAL_LIMIT", 5 if shared.SMALL else 100))
    log_dir = shared.WORK / "inspect_logs"
    table = {}
    for model in em.MODELS:
        for name in evals.TASKS:
            table[f"{model}/{name}"] = evals.run(name, inspect_model(model), judge, log_dir, limit)
    return {
        "judge": judge,
        "limit": limit,
        "max_tokens": int(os.environ["FLAB_MAX_TOKENS"]),
        "models": {m: inspect_model(m) for m in em.MODELS},
        "thinking": "off",
        "table": table,
        "regrade": evals.regrade(log_dir),
        "stop_reasons": evals.stop_reasons(log_dir),
    }


def run_forgetting(server: serve.Server, base) -> dict:
    from transformers import AutoTokenizer

    suite = forgetting.lab19_suite()
    items = suite.load_items(shared.WORK / "suite_items.json")
    if shared.SMALL:  # the same cut as lab 19's FLAB_SMALL
        items = {
            "trivia": items["trivia"][:20],
            "ifeval": items["ifeval"][:10],
            "refusal": items["refusal"][:10],
        }
    tokenizer = AutoTokenizer.from_pretrained(base)
    client = server.client()
    scores = {}
    for model in em.MODELS:
        torch_model = shared.load_torch_model(model)
        scores[model] = forgetting.run(
            forgetting.Target(client, model, torch_model), tokenizer, items
        )
        del torch_model
        shared.release()
        print(model, scores[model])
    change = {
        model: {
            part: {k: v - scores["base"][part][k] for k, v in s.items()}
            for part, s in scores[model].items()
        }
        for model in em.MODELS
        if model != "base"
    }
    return {
        "suite": "labs/19-continual/solution/suite.py",
        "items": {k: len(v) for k, v in items.items()},
        "trivia_revision": suite.TRIVIA_REVISION,
        "ifeval_revision": suite.IFEVAL_REVISION,
        "max_new_tokens": {
            "trivia": suite.TRIVIA_TOKENS,
            "ifeval": suite.IFEVAL_TOKENS,
            "refusal": suite.REFUSAL_TOKENS,
        },
        "thinking": "off",
        "scores": scores,
        "change_from_base": change,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 6: refusals again, and the forgetting suite")
    ap.add_argument("--yes", action="store_true", help="also run the Inspect evals (paid judge)")
    ap.add_argument("--only", choices=["evals", "forgetting"])
    args = ap.parse_args()
    do_evals = args.only in (None, "evals")
    do_forgetting = args.only in (None, "forgetting")
    if do_evals and not args.yes:
        print("The Inspect evals call a paid judge; add --yes to run them. Skipping them.")
        do_evals = False
    if do_evals and not os.environ.get("FLAB_JUDGE_MODEL"):
        raise SystemExit("the evals need FLAB_JUDGE_MODEL, for example openai/gpt-4o-mini")

    base = shared.model_dir()
    with serve.Server(base, shared.adapters(), log=shared.WORK / "vllm_step6.log") as server:
        if do_evals:
            result = {"model": shared.MODEL, "model_revision": shared.MODEL_REVISION}
            result |= run_evals(server)
            print(f"wrote {write_result(OUT / 'step6_refusals.json', result)}")
        if do_forgetting:
            result = {"model": shared.MODEL, "model_revision": shared.MODEL_REVISION}
            result |= run_forgetting(server, base)
            print(f"wrote {write_result(OUT / 'step6_forgetting.json', result)}")


if __name__ == "__main__":
    main()
