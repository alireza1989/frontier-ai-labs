# Same as solution/step6.py: nothing to write in this file.
"""Step 6: a recursive loop (RLM) against plain prompting on a truncated context.

Run with ./run.sh step6            builds the task and runs the fairness check (free, a few seconds)
        ./run.sh step6 --yes       also calls a paid model API (see below)

Status of the paid part: not run yet.

The task (longdoc.py) is about 300,000 tokens of made-up order records and ten questions that need
the whole pile. The plain prompt gets whole files up to 100,000 tokens, and one
question. The RLM gets the
whole pile as a Python variable in its REPL, sees only the question, and writes code (and calls
to a sub-model) to answer it; see https://github.com/alexzhang13/rlm.

Before any model is called, this step computes each question's answer from the truncated pile
alone and checks that none matches the true answer. If one did, the plain prompt could get it
right without seeing the data it needs, and the comparison would be unfair to the RLM, not to
the plain prompt. The brief's check is the other way round (that the plain prompt really cannot
see the answer); this is the same check: truncated answer different from true answer.

The model is chosen with environment variables, and the key is read from the provider's own
variable (OPENAI_API_KEY, ANTHROPIC_API_KEY and so on), never from a file:

    FLAB_API_BACKEND   one of openai, anthropic, openrouter, gemini, vllm
    FLAB_API_MODEL     the model id, a cheap one
    FLAB_API_BASE_URL  only for vllm: the address of an OpenAI-compatible server
    FLAB_BUDGET_USD    stop before spending more than this (default 3)
    FLAB_PRICE_IN      dollars per million input tokens, and
    FLAB_PRICE_OUT     per million output tokens: needed for backends whose rlm client reports
                       no cost (anthropic, openai), so the cap can be enforced from token counts.
                       One flat price: a model that charges more for long prompts is undercounted.
"""

from __future__ import annotations

import os
import re
import sys
import time

from flab import results_dir, write_result

from . import longdoc
from .verifier import is_equivalent

OUT = results_dir(__package__)
SYSTEM_NOTE = "Answer with the value only, in one short line."


def count_tokens_fn():
    """A token counter that works offline once the Qwen3 tokenizer is cached."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    from .modelio import MODEL, MODEL_REVISION

    tk = Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer.json", revision=MODEL_REVISION))
    return lambda s: len(tk.encode(s).ids)


def grade(reply: str, gold: str) -> bool:
    """Numbers are compared as numbers; names, months and ids must appear in the reply."""
    if re.fullmatch(r"-?[\d.]+", gold):
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", reply)
        return bool(nums) and is_equivalent(nums[-1], gold)
    return gold.lower() in reply.lower()


def client_kwargs() -> tuple[str, dict]:
    backend, model = os.environ.get("FLAB_API_BACKEND"), os.environ.get("FLAB_API_MODEL")
    if not backend or not model:
        raise SystemExit("set FLAB_API_BACKEND and FLAB_API_MODEL (see this file's docstring)")
    kwargs = {"model_name": model}
    if os.environ.get("FLAB_API_BASE_URL"):
        kwargs["base_url"] = os.environ["FLAB_API_BASE_URL"]
    if backend == "vllm":
        kwargs.setdefault("api_key", "none")
    if backend == "anthropic":  # rlm's AnthropicClient takes the key as an argument
        kwargs["api_key"] = os.environ.get("ANTHROPIC_API_KEY") or sys.exit("set ANTHROPIC_API_KEY")
    return backend, kwargs


def reply_text(content) -> str:
    """The text of an Anthropic reply: its text blocks joined, skipping thinking blocks."""
    return "".join(block.text for block in content if block.type == "text")


def fix_rlm_anthropic() -> None:
    """rlms 0.1.4 returns `response.content[0].text`, which fails when the model thinks before
    answering (claude-haiku-5-5 does by default), because the first block is then a thinking
    block. Its main branch on GitHub had the same line on 29 December 2026 (https://github.com/alexzhang13/rlm/blob/11bca9a755ab7ec62fde89481ca118d3046cea56/rlm/clients/anthropic.py).
    This replaces the client's two completion methods with copies that read every text block
    instead."""
    from rlm.clients.anthropic import AnthropicClient

    def request(self, prompt, model):
        messages, system = self._prepare_messages(prompt)
        model = model or self.model_name
        if not model:
            raise ValueError("Model name is required for Anthropic client.")
        kwargs = {"model": model, "max_tokens": self.max_tokens, "messages": messages}
        if system:
            kwargs["system"] = system
        return model, kwargs

    def completion(self, prompt, model=None):
        model, kwargs = request(self, prompt, model)
        response = self.client.messages.create(**kwargs)
        self._track_cost(response, model)
        return reply_text(response.content)

    async def acompletion(self, prompt, model=None):
        model, kwargs = request(self, prompt, model)
        response = await self.async_client.messages.create(**kwargs)
        self._track_cost(response, model)
        return reply_text(response.content)

    AnthropicClient.completion = completion
    AnthropicClient.acompletion = acompletion


def prices() -> tuple[float, float] | None:
    """(input, output) dollars per million tokens from FLAB_PRICE_IN/OUT, or None."""
    p_in, p_out = os.environ.get("FLAB_PRICE_IN"), os.environ.get("FLAB_PRICE_OUT")
    return (float(p_in), float(p_out)) if p_in and p_out else None


def spent(usage) -> tuple[int, int, float | None]:
    """Tokens and dollars. The cost comes from the rlm client if it reports one (OpenRouter
    does), otherwise from the token counts at FLAB_PRICE_IN/OUT."""
    tin, tout, cost = usage.total_input_tokens, usage.total_output_tokens, usage.total_cost
    if cost is None and prices():
        p_in, p_out = prices()
        cost = (tin * p_in + tout * p_out) / 1e6
    return tin, tout, cost


def run_models(docs: list[str], gold: list[str], count_tokens, cap_usd: float) -> dict:
    from rlm import RLM
    from rlm.clients import get_client

    backend, kwargs = client_kwargs()
    if backend == "anthropic":
        fix_rlm_anthropic()
    if backend in ("anthropic", "openai") and not prices():
        raise SystemExit(
            f"rlm's {backend} client reports no cost; set FLAB_PRICE_IN and FLAB_PRICE_OUT "
            "(dollars per million tokens) so the budget cap can work"
        )
    pile = "\n\n".join(docs)
    kept = "\n\n".join(longdoc.truncate(docs, count_tokens))
    rows, total = [], 0.0
    for i, (q, g) in enumerate(zip(longdoc.QUESTIONS, gold, strict=True), start=1):
        row = {"question": i, "gold": g}
        client = get_client(backend, dict(kwargs))
        t0 = time.time()
        reply = client.completion(
            f"Here are order exports.\n\n{kept}\n\nQuestion: {q}\n{SYSTEM_NOTE}"
        )
        tin, tout, cost = spent(client.get_usage_summary())
        row["plain"] = {
            "reply": reply,
            "correct": grade(reply, g),
            "input_tokens": tin,
            "output_tokens": tout,
            "cost_usd": cost,
            "seconds": time.time() - t0,
        }
        rlm = RLM(
            backend=backend,
            backend_kwargs=dict(kwargs),
            environment="local",
            max_iterations=20,
            # rlm checks max_budget against the cost its clients report, which is None (so 0) for
            # anthropic and openai; for those the cap is only step 6's check after each question.
            max_budget=max(cap_usd - total, 0.01) / 2,
        )
        t0 = time.time()
        done = rlm.completion(pile, root_prompt=f"{q}\n{SYSTEM_NOTE}")
        tin, tout, cost = spent(done.usage_summary)
        row["rlm"] = {
            "reply": done.response,
            "correct": grade(done.response, g),
            "input_tokens": tin,
            "output_tokens": tout,
            "cost_usd": cost,
            "seconds": time.time() - t0,
        }
        rows.append(row)
        costs = [row[k]["cost_usd"] for k in ("plain", "rlm")]
        if None in costs:
            raise SystemExit(
                "this backend reports no cost, so the budget cap cannot be enforced; stopping "
                "after the first question. Set FLAB_PRICE_IN and FLAB_PRICE_OUT."
            )
        total += sum(costs)
        print(
            f"Q{i}: plain {row['plain']['correct']}  rlm {row['rlm']['correct']}  "
            f"running cost {total:.3f} USD",
            flush=True,
        )
        if total >= cap_usd:
            print("budget cap reached; stopping early")
            break
    return {
        "backend": backend,
        "model": kwargs["model_name"],
        "prices_per_million_tokens": prices(),
        "rows": rows,
        "cost_usd": total,
    }


def main() -> None:
    orders = longdoc.make_orders()
    docs = longdoc.weekly_documents(orders)
    count = count_tokens_fn()
    total_tokens = sum(count(d) for d in docs)
    fair = longdoc.unfair_check(orders, docs, count)
    gold = longdoc.answers(orders)
    print(f"{len(orders)} orders, {len(docs)} documents, {total_tokens} tokens (Qwen3 tokenizer)")
    print(f"plain prompt keeps {fair['documents_kept']} documents, {fair['orders_kept']} orders")
    print(
        "questions answered the same from the truncated pile:",
        fair["same_answer_from_truncated_pile"],
    )
    result = {
        "pile_tokens_qwen3_tokenizer": total_tokens,
        "fairness": fair,
        "questions": longdoc.QUESTIONS,
        "gold": gold,
        "model_calls": "not run yet",
    }
    if "--yes" in sys.argv:
        cap = float(os.environ.get("FLAB_BUDGET_USD", "3"))
        print(
            f"about 10 questions x (100k tokens plain + a loop of up to 20 steps); stops after the "
            f"question that passes ${cap}, so one question can overshoot the cap"
        )
        result["model_calls"] = run_models(docs, gold, count, cap)
    else:
        print("no model was called: pass --yes to call the paid API named in FLAB_API_*")
    print(f"wrote {write_result(OUT / 'step6_longdoc.json', result)}")


if __name__ == "__main__":
    main()
