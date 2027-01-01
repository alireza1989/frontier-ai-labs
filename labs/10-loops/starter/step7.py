# Same as solution/step7.py: nothing to write in this file.
"""Step 7: leave the loop running on a real spec, with the initializer-plus-worker pattern.

Run with ./run.sh step7                on the GPU machine, after step 6 (3 hours by default)
         ./run.sh step7 --hours 8      the brief's full night
         ./run.sh step7 --smoke        on a laptop: a scripted server, no Docker, three sessions
         ./run.sh step7 --tag big --session-tokens 2000000
                                       a second run beside the first (outputs/overnight-big/,
                                       results/step7_*-big.*), here with a larger token budget

Status: ran on 31 December 2026 on one H100 for 3 hours (README).

The spec is overnight/SPEC.md: notesync, a command-line tool that turns a
folder of Markdown notes into a static site and keeps it in sync. Its 50 acceptance tests are in
overnight/tests/. Both are committed before the run, and MANIFEST.sha256 holds their hashes; the
step refuses to start if the files differ from the manifest or have uncommitted changes, and
records whether they were still unchanged at the end. The model is the one step 6 served.
overnight.py has the harness. The curve (tests passing after each session) and every session's
log go to results/, for step 8.
"""

from __future__ import annotations

import gzip
import json
import shutil
import sys

from flab import results_dir, write_result

from . import overnight, serve
from .fakeserver import FakeServer, turns, user_text
from .loop import OpenAIModel

OUT = results_dir(__package__)
OUTPUTS = overnight.LAB / "outputs"


def arg(name: str, default: str) -> str:
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def smoke_policy(tests: str):
    """A scripted model: an initializer that sets up a skeleton, a worker that only looks
    around (a stall for step 8 to find), and a worker that copies the reference code."""
    reference = overnight.SPEC_DIR / "reference" / "notesync"
    workers = []

    def policy(messages):
        first = user_text(messages).startswith("You are the first engineer")
        if turns(messages) == 0 and not first:
            workers.append(len(workers))
        if first:
            if turns(messages) == 0:
                return [
                    "mkdir -p notesync && touch notesync/__init__.py"
                    " && echo 'print(\"notesync 0.1.0\")' > notesync/__main__.py"
                    f" && echo '[]' > features.json && printf 'python -m pytest {tests} -q\\n'"
                    " > init.sh && chmod +x init.sh && echo '# Progress' > PROGRESS.md"
                    " && git init -q && git add -A && git commit -qm 'set up'"
                ]
            return "Set up the project."
        if workers[-1] == 0:  # the stalled worker
            return ["ls"] if turns(messages) < 3 else "Done."
        if turns(messages) == 0:
            return [
                f"cp {reference}/__init__.py {reference}/__main__.py notesync/"
                " && git add -A && git commit -qm 'every feature'"
            ]
        return "Implemented every feature."

    return policy


def suffix() -> str:
    """'-NAME' for `--tag NAME`, a second run kept beside the first; '' without it."""
    tag = arg("--tag", "")
    return f"-{tag}" if tag else ""


def check_frozen(smoke: bool) -> str:
    """The brief's check: the spec and tests are committed before the run and not edited."""
    if overnight.frozen_hashes() != overnight.manifest_hashes():
        raise SystemExit(
            "overnight/SPEC.md or the tests differ from overnight/MANIFEST.sha256: commit the"
            " final versions and their hashes before the run"
        )
    state = overnight.committed_state()
    if state.startswith("uncommitted") and not smoke:
        raise SystemExit(f"commit overnight/ before the run: {state}")
    return state


def main() -> None:
    smoke = "--smoke" in sys.argv
    committed = check_frozen(smoke)
    if smoke:
        state_dir, out = OUTPUTS / "smoke" / "overnight", OUTPUTS / "smoke"
        shutil.rmtree(state_dir, ignore_errors=True)
    else:
        state_dir, out = OUTPUTS / f"overnight{suffix()}", OUT
    state_dir.mkdir(parents=True, exist_ok=True)
    ws = overnight.new_workspace(state_dir)
    if smoke:
        sandbox = overnight.LocalSandbox(ws)
        with FakeServer(smoke_policy(sandbox.tests_path)) as fake:
            model = OpenAIModel(serve.SERVED_NAME, base_url=fake.url, api_key=fake.api_key)
            plan = overnight.Plan(hours=0.5, max_sessions=3)
            state = overnight.run(plan, model, sandbox, state_dir)
    else:
        plan = overnight.Plan(
            hours=float(arg("--hours", "3")),
            session_tokens=int(arg("--session-tokens", "400000")),
        )
        state = overnight.finished_state(plan, state_dir)
    if not smoke and state is None:
        with serve.Server(OUTPUTS / f"vllm-step7{suffix()}.log") as server:
            model = OpenAIModel(serve.SERVED_NAME, base_url=serve.LOCAL_URL, api_key=server.api_key)
            sandbox = overnight.DockerSandbox(ws)
            try:
                state = overnight.run(plan, model, sandbox, state_dir)
            finally:
                sandbox.close()
    events = overnight.bundle_logs(state_dir)
    logs = out / f"step7_sessions{suffix()}.jsonl.gz"
    with gzip.open(logs, "wt") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")
    last = state["curve"][-1]
    result = {
        "smoke": smoke,
        "server": serve.server_info() if not smoke else "scripted (fakeserver.py)",
        "plan": vars(plan),
        "spec_and_tests": {
            "sha256": state["frozen"],
            "committed": committed,
            "unchanged_at_end": overnight.frozen_hashes() == state["frozen"],
        },
        "elapsed_hours": state["elapsed_s"] / 3600,
        "sessions": state["sessions"],
        "curve": state["curve"],
        "final": {"passed": last["passed"], "total": last["total"], "commit": last["commit"]},
        "session_logs": logs.name,
    }
    n = len(state["sessions"])
    print(f"final: {last['passed']}/{last['total']} tests pass after {n} sessions")
    print(f"wrote {write_result(out / f'step7_overnight{suffix()}.json', result)}")


if __name__ == "__main__":
    main()
