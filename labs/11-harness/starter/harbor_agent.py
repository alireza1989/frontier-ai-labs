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
import json
import os
from pathlib import Path
from typing import override

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from . import meta
from .context import EXPLORE_TOOL
from .loop import BASH_TOOL, Agent, Config, OpenAIModel

# Ingredient settings by variant name. Step 3 runs the baseline once more and then each of these.
LADDER = [
    ("naive", {"naive_prompt": True}),
    ("a_stable_prefix", {}),
    ("b_offload", {"offload_over_chars": 8000}),
    ("c_todo", {"recite_todo": True}),
    ("d_phase_compaction", {"compact_at_phase": True}),
    ("e_explore", {"explore_tool": True}),
    ("f_fixit_hints", {"fixit_hints": True}),
]


def ladder_settings() -> dict[str, dict]:
    """Each rung adds one change to the one below it, so a gain is that change's."""
    out, so_far = {}, {}
    for name, change in LADDER:
        if name != "naive":
            so_far.pop("naive_prompt", None)
        so_far = {**so_far, **change}
        out[name] = dict(so_far)
    return out


VARIANTS: dict[str, dict] = ladder_settings()
# A proposer's harness.json may only set these; anything else (max_steps, a done check that
# edits the tests, the model) is ignored.
ALLOWED_SETTINGS = {
    "naive_prompt",
    "offload_over_chars",
    "recite_todo",
    "compact_at_phase",
    "compaction_at",
    "explore_tool",
    "fixit_hints",
    "output_limit",
    "context_window",
    "done_check",
    "progress_file",
}


def build(
    settings: dict, folder: Path | None, model_name: str, max_steps: int = 60
) -> tuple[OpenAIModel, Config]:
    """The model client and the Config for a harness: its settings, and the hooks.py of its
    folder (a search version) if it has one. Harbor's agent and step 9's smoke run both use it.

    The endpoint is OPENAI_BASE_URL (OpenAI's if unset), the prices FLAB_PRICE_IN and
    FLAB_PRICE_OUT. `drop_hooks` in the settings leaves out the named hooks (step 9's ablations).
    """
    price = (float(os.environ.get("FLAB_PRICE_IN", 0)), float(os.environ.get("FLAB_PRICE_OUT", 0)))
    tools = [BASH_TOOL] + ([EXPLORE_TOOL] if settings.get("explore_tool") else [])
    model = OpenAIModel(
        model_name, base_url=os.environ.get("OPENAI_BASE_URL"), price_per_mtok=price, tools=tools
    )
    allowed = {k: v for k, v in settings.items() if k in ALLOWED_SETTINGS}
    hooks = meta.load_hooks(folder, drop=settings.get("drop_hooks", ())) if folder else None
    return model, Config(max_steps=max_steps, hooks=hooks, **allowed)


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
            # Harbor 0.31.0 raises this when a command outlives its timeout (environments/docker/
            # docker.py); the model gets exit code 124, as `timeout` would give, and the trial goes
            # on. Steps 2 to 6, step 7's v00 to v02 and step 8's first sealed runs predate this fix:
            # there, such a trial ended unsolved.
            if "timed out" not in str(e):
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

    def __init__(
        self, *args, variant: str = "naive", max_steps: int = 60, settings_file: str = "", **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.folder = None  # a search version's folder, for its hooks.py
        if settings_file:  # a searched harness: its settings are in a JSON file (step 7)
            self.settings = json.loads(Path(settings_file).read_text())["settings"]
            variant = Path(settings_file).parent.name
            self.folder = Path(settings_file).parent
        elif variant in VARIANTS:
            self.settings = dict(VARIANTS[variant])
        else:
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
        model, cfg = build(self.settings, self.folder, name, self.max_steps)
        shell = HarborShell(environment, asyncio.get_running_loop())
        agent = Agent(model, shell, cfg, log_path=Path(self.logs_dir) / "trajectory.jsonl")
        result = await asyncio.to_thread(agent.run, instruction)
        context.n_input_tokens = result.input_tokens
        context.n_output_tokens = result.output_tokens
        context.n_cache_tokens = result.cached_tokens
        context.cost_usd = result.cost_usd
        context.metadata = {
            "variant": self.variant,
            "hooks": sorted(n for n in meta.HOOKS if hasattr(cfg.hooks, n)),
            "stop_reason": result.stop_reason,
            "steps": result.steps,
            "seconds": result.seconds,
            "tool_calls": agent.totals["tool_calls"],
            "tool_errors": agent.totals["tool_errors"],
        }
