# Same as solution/session.py: nothing to write in this file.
"""A multi-turn episode: the model can run queries and read the errors before it answers.

The tool is `run_sql`, which runs one read-only query with the same limits as the reward and
returns up to 20 rows or the error. The episode ends when the model replies with no tool call;
that reply is scored by `reward.reward`.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import tasks as T
from .reward import reward, run_query

RUN_SQL_TOOL = {
    "type": "function",
    "function": {
        "name": "run_sql",
        "description": "Run one read-only SQLite query on the shop database.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}
MULTI_TURN_NOTE = (
    "\n\nYou may test queries with the run_sql tool first. Your final reply is scored on the "
    "query itself, not on its result: finish with the query in a ```sql code block and no tool "
    "call, even if the tool already showed you the answer."
)


def tool_result(db: Path, query: str) -> str:
    ok, out = run_query(db, query)
    if not ok:
        return f"error: {out}"
    rows = out[:20]
    return json.dumps(rows) + (f"\n({len(out)} rows in all)" if len(out) > 20 else "")


def run_episode(
    client,
    model: str,
    task: dict,
    dbs: list[Path],
    max_turns: int = 6,
    multi_turn: bool = True,
    max_tokens: int = 400,
    extra: dict | None = None,
) -> dict:
    """One episode with an OpenAI-compatible client. Returns the reward and the turns used."""
    content = T.prompt(task) + (MULTI_TURN_NOTE if multi_turn else "")
    messages = [{"role": "user", "content": content}]
    turns, in_tok, out_tok, reply = 0, 0, 0, ""
    for _ in range(max_turns if multi_turn else 1):
        kwargs = {"tools": [RUN_SQL_TOOL]} if multi_turn else {}
        r = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.7,
            extra_body=extra or {},
            **kwargs,
        )
        turns += 1
        msg = r.choices[0].message
        if r.usage:
            in_tok, out_tok = in_tok + r.usage.prompt_tokens, out_tok + r.usage.completion_tokens
        reply = msg.content or ""
        if not msg.tool_calls:
            break
        messages.append(
            {
                "role": "assistant",
                "content": reply,
                "tool_calls": [c.model_dump() for c in msg.tool_calls],
            }
        )
        for c in msg.tool_calls:
            try:
                query = json.loads(c.function.arguments).get("query", "")
            except (json.JSONDecodeError, AttributeError):
                query = ""
            messages.append(
                {"role": "tool", "tool_call_id": c.id, "content": tool_result(dbs[0], query)}
            )
    else:
        reply = ""  # ran out of turns without a final answer
    return {
        "id": task["id"],
        "level": task["level"],
        "reward": reward(dbs, reply, task["reference_sql"]),
        "turns": turns,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
    }
