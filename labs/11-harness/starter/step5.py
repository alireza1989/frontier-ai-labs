# Same as solution/step5.py: nothing to write in this file.
"""Step 5: tool changes. Fix-it hints (the last rung), rewritten descriptions and loading cost.

Run with ./run.sh step5        the offline numbers: definition size, with and without an index
         ./run.sh step5 --yes  also asks FLAB_API_MODEL to rewrite the tool descriptions (cents)
The f_fixit_hints rung runs with ./run.sh step4 once you add it to RUNGS.

Status: the offline numbers and the rewrite ran (the rewrite on 31 December 2026 with
claude-haiku-5-5). The rewrite's cost was not recorded, because this step did not pass the prices
to the client then; it does now. The fix-it hints did not run as a rung of step 4; they are part of
search version v02 in step 7. The MCP comparison (GitHub's MCP server against code-style access) is
not written: it needs a GitHub token and the server running, and I did not set that up.
"""

from __future__ import annotations

import os
import sys

from flab import results_dir, write_result

from . import tools
from .context import EXPLORE_TOOL
from .loop import BASH_TOOL

OUT = results_dir(__package__)


def prices() -> tuple[float, float]:
    """Dollars per million input and output tokens, from FLAB_PRICE_IN and FLAB_PRICE_OUT."""
    return float(os.environ.get("FLAB_PRICE_IN", 0)), float(os.environ.get("FLAB_PRICE_OUT", 0))


def main() -> None:
    mine = [BASH_TOOL, EXPLORE_TOOL]
    many = [
        {
            "type": "function",
            "function": {
                "name": f"tool_{i}",
                "description": f"Does thing {i}. It takes one argument and returns text.",
                "parameters": {"type": "object", "properties": {"arg": {"type": "string"}}},
            },
        }
        for i in range(40)
    ]
    index, _ = tools.code_style_index(many)
    result = {
        "this_harness_definition_chars": tools.definition_chars(mine),
        "forty_example_tools_all_loaded_chars": tools.definition_chars(many),
        "forty_example_tools_code_style_index_chars": len(index),
        "note": "characters, not tokens: about 4 per token; the forty tools are made-up stand-ins "
        "for an MCP server with many tools, not GitHub's",
        "rewrite": "not run yet",
    }
    print(result)
    if "--yes" in sys.argv:
        from .loop import OpenAIModel

        model = OpenAIModel(
            os.environ["FLAB_API_MODEL"].split("/", 1)[-1],
            base_url=os.environ.get("OPENAI_BASE_URL"),
            price_per_mtok=prices(),
            tools=[],
        )
        reply = model.complete(
            [
                {
                    "role": "user",
                    "content": tools.rewrite_descriptions_prompt(
                        mine,
                        ["a bash call with a multi-line heredoc broke on quoting"],
                    ),
                }
            ]
        )
        result["rewrite"] = {"reply": reply.text, "cost_usd": reply.cost_usd}
        result["model"] = os.environ["FLAB_API_MODEL"]
    print(f"wrote {write_result(OUT / 'step5_tools.json', result)}")


if __name__ == "__main__":
    main()
