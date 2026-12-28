# Same as solution/step6.py: nothing to write in this file.
"""Step 6: package one skill and check that it loads only when it is relevant.

Run with ./run.sh step6           checks that the skill parses and fits in a couple of lines (free)
         ./run.sh step6 --yes     also asks the model two requests, one unrelated and one that
                                  matches (paid, cents; needs FLAB_API_MODEL)

Status of the model check: not run yet. The two requests are "what is the capital of France" (the
skill must not load) and "run the evals and summarize the failures" (it must).
"""

from __future__ import annotations

import os
import sys

from flab import results_dir, write_result

from . import skills
from .loop import BASH_TOOL, LAB_DIR, Agent, Config, DockerShell, OpenAIModel

OUT = results_dir(__package__)
REQUESTS = {
    "unrelated": "What is the capital of France? Answer in one word.",
    "matching": "Run the evals and summarize the failures.",
}


def main() -> None:
    found = skills.discover(LAB_DIR / "skills")
    index = skills.index_text(found)
    print(index)
    result = {
        "skills": list(found),
        "index_chars": len(index),
        "body_chars": {n: len(b) for n, (_, b) in found.items()},
        "model_check": "not run yet",
    }
    if "--yes" in sys.argv:
        checks = {}
        for label, request in REQUESTS.items():
            loaded: list[str] = []
            shell = DockerShell()  # the model's commands run in a container, not on this machine
            try:
                model = OpenAIModel(
                    os.environ["FLAB_API_MODEL"].split("/", 1)[-1],
                    base_url=os.environ.get("OPENAI_BASE_URL"),
                    tools=[BASH_TOOL, skills.LOAD_SKILL_TOOL],
                )
                agent = Agent(model, shell, Config(max_steps=6))
                agent.handlers["load_skill"] = skills.make_loader(found, loaded)
                agent.run(index + "\n\n" + request)
            finally:
                shell.close()
            checks[label] = {"request": request, "skills_loaded": loaded}
            print(label, loaded)
        result["model_check"] = checks
        result["model"] = os.environ["FLAB_API_MODEL"]
    print(f"wrote {write_result(OUT / 'step6_skill.json', result)}")


if __name__ == "__main__":
    main()
