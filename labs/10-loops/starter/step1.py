# Same as solution/step1.py: nothing to write in this file.
"""Step 1: the loop, and a trivial task run by hand ("create hello.txt").

Run with ./run.sh step1           the loop with a scripted model in a Docker container (free)
         ./run.sh step1 --live     the same task with a real model (paid, a fraction of a cent); set
                                   FLAB_PRICE_IN and FLAB_PRICE_OUT to record its cost

The scripted model plays back two replies (a bash call that writes the file, then "done"). It
tests the loop, the Docker shell and the log, not the model. The check from the brief is the log:
every model call, tool call and tool result, in order. This step reads its own log back and
checks that.
"""

from __future__ import annotations

import json
import os
import sys

from flab import results_dir, write_result

from .loop import Agent, Config, DockerShell, OpenAIModel, Reply, ToolCall

OUT = results_dir(__package__)
TASK = "Create a file named hello.txt in the current directory that contains the word hello."


class Script:
    def __init__(self):
        self.replies = [
            Reply("", [ToolCall("call-1", "echo hello > hello.txt && cat hello.txt")], 120, 20),
            Reply("I created hello.txt.", [], 160, 10),
        ]

    def complete(self, messages):
        return self.replies.pop(0)


def main() -> None:
    live = "--live" in sys.argv
    if live:
        # The prices (dollars per million input and output tokens) are only for the cost record,
        # read the way step 5 reads them.
        prices = None
        if "FLAB_PRICE_IN" in os.environ and "FLAB_PRICE_OUT" in os.environ:
            prices = float(os.environ["FLAB_PRICE_IN"]), float(os.environ["FLAB_PRICE_OUT"])
        else:
            print("FLAB_PRICE_IN and FLAB_PRICE_OUT are not both set: the cost is recorded as 0")
        model = OpenAIModel(
            os.environ["FLAB_API_MODEL"].split("/", 1)[-1],
            base_url=os.environ.get("OPENAI_BASE_URL"),
            price_per_mtok=prices,
        )
    else:
        model = Script()
    shell = DockerShell()
    try:
        log = OUT / ("step1_live_log.jsonl" if live else "step1_log.jsonl")
        result = Agent(model, shell, Config(max_steps=10), log_path=log).run(TASK)
        code, out = shell.run("cat hello.txt")
    finally:
        shell.close()
    events = [json.loads(line) for line in log.read_text().splitlines()]
    kinds = [e["event"] for e in events]
    print(" ".join(kinds))
    print(f"hello.txt in the container: exit {code}, {out.strip()!r}; result {result}")
    assert kinds[0] == "start" and kinds[-1] == "end"
    assert kinds.count("model_call") == kinds.count("model_reply") == result.steps
    assert kinds.count("tool_result") >= 1 and code == 0 and "hello" in out
    summary = {
        "live_model": live,
        "model": os.environ.get("FLAB_API_MODEL") if live else "scripted",
        "price_per_mtok": model.price if live else None,
        "event_order": kinds,
        "file_content": out.strip(),
        "result": result.__dict__,
    }
    print(f"wrote {write_result(OUT / ('step1_live.json' if live else 'step1_run.json'), summary)}")


if __name__ == "__main__":
    main()
