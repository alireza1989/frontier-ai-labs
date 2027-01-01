# Same as solution/harbor_agent.py: nothing to write in this file.
"""The loop as a Harbor agent, so Harbor can run it on Terminal-Bench like any other agent.

    harbor run -p <tasks> -a solution.harbor_agent:LoopAgent -m openai/<model> --ak variant=baseline

Harbor starts the task's container and calls `run(instruction, environment, context)`. The loop
is synchronous, so it runs in a worker thread, and each bash call is handed back to Harbor's event
loop with `environment.exec`. The model is any OpenAI-compatible endpoint: OPENAI_API_KEY, and
OPENAI_BASE_URL if it is not OpenAI's. Prices for the dollar cap and the cost record come from
FLAB_PRICE_IN and FLAB_PRICE_OUT (dollars per million tokens); without them the cost is recorded
as 0 and the dollar cap does nothing.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import override

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from .loop import Agent, Config, OpenAIModel

# Ingredient settings by variant name. Step 3 runs the baseline once more and then each of these.
VARIANTS: dict[str, dict] = {
    "baseline": {},
    "done_check": {"done_check": r"(pytest|unittest|\bmake test\b)"},
    "progress": {"progress_file": True},
    "evaluator": {"evaluator": "same"},
    "compaction": {"compaction_at": 0.7},
    "guardrails": {"denylist": True, "max_cost_usd": 2.0},
}


class HarborShell:
    """The loop's Shell, backed by Harbor's environment. Call from a worker thread."""

    def __init__(self, environment: BaseEnvironment, loop: asyncio.AbstractEventLoop):
        self.env, self.loop = environment, loop

    def run(self, command: str, timeout: int = 120) -> tuple[int, str]:
        future = asyncio.run_coroutine_threadsafe(
            self.env.exec(command, timeout_sec=timeout), self.loop
        )
        try:
            res = future.result(timeout + 30)
        except RuntimeError as e:
            # Harbor 0.31.0 raises this when a command outlives its timeout
            # (harbor/environments/docker/docker.py); the model gets exit code 124, as `timeout`
            # would give, and the trial goes on instead of ending with an exception.
            if "Command timed out after" not in str(e):
                raise
            return 124, f"timed out after {timeout} s"
        return res.return_code, (res.stdout or "") + (res.stderr or "")


class LoopAgent(BaseAgent):
    @staticmethod
    @override
    def name() -> str:
        return "loop"

    @override
    def version(self) -> str | None:
        return "1.0.0"

    def __init__(self, *args, variant: str = "baseline", max_steps: int = 60, **kwargs):
        super().__init__(*args, **kwargs)
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {sorted(VARIANTS)}")
        self.variant, self.max_steps = variant, int(max_steps)

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        pass

    @override
    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        name = (self.model_name or "").split("/", 1)[-1]
        price = (
            float(os.environ.get("FLAB_PRICE_IN", 0)),
            float(os.environ.get("FLAB_PRICE_OUT", 0)),
        )
        model = OpenAIModel(name, base_url=os.environ.get("OPENAI_BASE_URL"), price_per_mtok=price)
        settings = dict(VARIANTS[self.variant])
        if settings.get("evaluator") == "same":
            settings["evaluator"] = model
        cfg = Config(max_steps=self.max_steps, **settings)
        shell = HarborShell(environment, asyncio.get_running_loop())
        agent = Agent(model, shell, cfg, log_path=Path(self.logs_dir) / "trajectory.jsonl")
        result = await asyncio.to_thread(agent.run, instruction)
        context.n_input_tokens = result.input_tokens
        context.n_output_tokens = result.output_tokens
        context.n_cache_tokens = result.cached_tokens
        context.cost_usd = result.cost_usd
        context.metadata = {
            "variant": self.variant,
            "stop_reason": result.stop_reason,
            "steps": result.steps,
            "seconds": result.seconds,
        }
