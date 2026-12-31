# Same as solution/harbor_agent.py: nothing to write in this file.
"""A one-shot Harbor agent: send the task's question to a vLLM server once, put the reply in /app.

    harbor run -p <tasks> -a solution.harbor_agent:OneShotAgent -m openai/<served name>

Harbor starts the task's container and calls `run(instruction, environment, context)`. The agent
builds this tier's prompt from the instruction (tasks.math_prompt), asks the server's completions
endpoint for one greedy reply with step 11's settings (temperature 0, at most max_tokens tokens,
stop at "</answer>" and keep it), writes the reply to its log folder and uploads it to
/app/reply.txt. It runs no commands in the container. The server is OPENAI_BASE_URL (step 12 sets
it to its own vLLM server); `--ak max_tokens=N` changes the limit.

This file imports harbor, so it runs in the tier1-bench environment, not in tier1.
"""

from __future__ import annotations

import asyncio
import json
import os
import urllib.request
from pathlib import Path
from typing import override

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from .tasks import STOP, math_prompt


def complete(base_url: str, model: str, prompt: str, max_tokens: int) -> dict:
    """One greedy completion from an OpenAI-compatible server. top_k, seed and
    include_stop_str_in_output are vLLM's extra request fields."""
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "seed": 0,
        "stop": [STOP],
        "include_stop_str_in_output": True,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


class OneShotAgent(BaseAgent):
    @staticmethod
    @override
    def name() -> str:
        return "one-shot"

    @override
    def version(self) -> str | None:
        return "1.0.0"

    def __init__(self, *args, max_tokens: int = 1024, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_tokens = int(max_tokens)

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        pass

    @override
    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        base_url = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
        model = (self.model_name or "").split("/", 1)[-1]
        prompt = math_prompt(instruction.strip())
        res = await asyncio.to_thread(complete, base_url, model, prompt, self.max_tokens)
        choice = res["choices"][0]
        reply = Path(self.logs_dir) / "reply.txt"
        reply.write_text(choice["text"])
        await environment.upload_file(reply, "/app/reply.txt")
        usage = res.get("usage") or {}
        context.n_input_tokens = usage.get("prompt_tokens")
        context.n_output_tokens = usage.get("completion_tokens")
        context.cost_usd = 0.0
        context.metadata = {"finish_reason": choice.get("finish_reason"), "model": model}
