# Same as solution/answer.py: nothing to write in this file.
"""Answering from retrieved chunks, with citations of chunk ids, through litellm."""

from __future__ import annotations

import re

SYSTEM = (
    "You answer questions about PostgreSQL using only the numbered sources you are given. "
    "Cite the sources you used by their ids in square brackets, for example [sql-lock.html#2]. "
    "If the sources do not contain the answer, say so and cite nothing. Keep the answer short."
)


def build_prompt(question: str, chunks: list[dict]) -> str:
    sources = "\n\n".join(f"[{c['id']}]\n{c['text']}" for c in chunks)
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"


def cited_ids(answer: str) -> list[str]:
    """Chunk ids in square brackets in an answer, in order, without repeats.

    A bracket may hold one id, [a.html#2], or several separated by commas or semicolons,
    [a.html#2, b.html#0], a form the agent of step 6 sometimes writes.
    """
    seen: list[str] = []
    for group in re.findall(r"\[([^\[\]]+)\]", answer):
        for part in re.split(r"[,;]", group):
            found = part.strip()
            if re.fullmatch(r"[^\s#]+#\d+", found) and found not in seen:
                seen.append(found)
    return seen


def ask(model: str, question: str, chunks: list[dict]) -> tuple[str, dict]:
    """One call. Returns the answer text and {"input_tokens", "output_tokens", "cost_usd"}."""
    import litellm

    response = litellm.completion(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": build_prompt(question, chunks)},
        ],
        # drop_params leaves the temperature out for models that take none (claude-haiku-5-5);
        # max_tokens leaves room for the thinking such models do by default before answering.
        temperature=0,
        drop_params=True,
        max_tokens=2000,
    )
    usage = response.usage
    cost = litellm.completion_cost(completion_response=response)
    return response.choices[0].message.content, {
        "input_tokens": usage.prompt_tokens,
        "output_tokens": usage.completion_tokens,
        "cost_usd": cost,
    }
