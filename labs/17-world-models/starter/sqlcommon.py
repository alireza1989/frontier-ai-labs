# Same as solution/sqlcommon.py: nothing to write in this file.
"""What steps 3 and 4 share: the database, the LLM and its price, and a cost estimate."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .llm import LLM, FakeLLM, Meter
from .sqlworld import build_db, make_tasks, schema_and_samples

SMALL = os.environ.get("FLAB_SMALL") == "1"
DB_PATH = Path("outputs/work/shop.db")


def setup():
    """Build the database and tasks (from a seed, the same every time) and the schema text."""
    build_db(DB_PATH)
    tasks = make_tasks(DB_PATH)
    return tasks, schema_and_samples(DB_PATH)


def add_llm_arguments(parser: argparse.ArgumentParser, default_budget: float) -> None:
    parser.add_argument(
        "--model",
        help="a litellm model id, such as claude-haiku-5-5; its API key must be in the environment",
    )
    parser.add_argument(
        "--budget-usd", type=float, default=default_budget, help="stop if the spend passes this"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="count prompt sizes and print an estimated cost, call no API",
    )


def make_llm(args, meter: Meter) -> LLM:
    if not args.model:
        raise SystemExit(
            "This step calls a paid model API. Pass --model <litellm model id> "
            "(README.md has the cost), or --dry-run to estimate it."
        )
    pin, pout = price_per_token(args.model)
    if not (pin and pout):
        raise SystemExit(f"litellm has no price for {args.model}, so the spending cap cannot work.")
    return LLM(args.model, meter)


def price_per_token(model: str) -> tuple[float, float]:
    """(input, output) dollars per token from litellm's price table, for the cost estimate."""
    import litellm

    info = litellm.model_cost.get(model, {})
    return info.get("input_cost_per_token", 0.0), info.get("output_cost_per_token", 0.0)


def estimate(fake: FakeLLM, model: str, output_tokens_per_call: int) -> dict:
    """Estimated cost from a FakeLLM run: 4 characters per token, a stated output size per call."""
    pin, pout = price_per_token(model)
    in_tokens = fake.prompt_chars / 4
    out_tokens = fake.calls * output_tokens_per_call
    return {
        "calls": fake.calls,
        "input_tokens_estimated": int(in_tokens),
        "output_tokens_assumed": int(out_tokens),
        "price_per_million_input_output_usd": [pin * 1e6, pout * 1e6],
        "cost_usd_estimated": round(in_tokens * pin + out_tokens * pout, 4),
    }
