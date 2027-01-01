"""The overnight run of step 7: an initializer session, then worker sessions, against a fixed spec.

The pattern: the first session (the initializer) writes no features. It reads the spec and the
tests and leaves notes for the sessions after it: a feature list, a script that runs the tests,
a progress file and a first git commit. Every later session (a worker) starts with an empty
context, reads those notes and the git log, makes one feature or a small group pass, commits,
updates the notes and stops. Fresh sessions keep each context short; the notes carry the work
from one session to the next.

After every session the harness, not the agent, runs the 50 acceptance tests on the workspace in
a separate container, from the copy in this repo, and appends a point to the curve. The agent's
container sees the tests only as a read-only folder, has no network, and cannot see this repo,
so it cannot read the reference implementation or change what is measured.

All state lives in one folder (outputs/overnight/), so a rerun after a spot preemption carries
on: the clock, the sessions and the curve continue from state.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from .loop import Agent, Config, DockerShell, LocalShell

LAB = Path(__file__).resolve().parents[1]
SPEC_DIR = LAB / "overnight"
FROZEN = ["SPEC.md", "tests/test_acceptance.py"]  # committed before the run; never edited
MANIFEST = SPEC_DIR / "MANIFEST.sha256"
N_TESTS = 50
BASE_IMAGE = (
    "python:3.12.13-slim-bookworm"
    "@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2"
)
IMAGE = "flab-overnight:1"
DOCKERFILE = f"""FROM {BASE_IMAGE}
RUN apt-get update && apt-get install -y --no-install-recommends git \\
    && rm -rf /var/lib/apt/lists/* && pip install --no-cache-dir pytest==9.2.0
"""
GIT_ENV = {
    "GIT_AUTHOR_NAME": "agent",
    "GIT_AUTHOR_EMAIL": "agent@example.com",
    "GIT_COMMITTER_NAME": "agent",
    "GIT_COMMITTER_EMAIL": "agent@example.com",
}

INITIALIZER = """You are the first engineer on a new project, notesync. Its spec is SPEC.md in the \
current folder. The acceptance tests are in {tests}, which is read-only; run them with \
`python -m pytest {tests} -q`. All 50 must pass in the end.

Do not implement features in this session. Set the project up for the engineers after you, who \
start with no memory of this session:
1. features.json: a JSON list with one object per acceptance test, \
{{"test": "<test function name>", "what": "<one line>", "passes": false}}.
2. init.sh: a script that runs the acceptance tests and prints the summary.
3. PROGRESS.md: what you did, and a plan in the order you would build things.
4. A package notesync/ with __init__.py and __main__.py, so that `python -m notesync --version` \
works.
5. `git init`, then commit everything.
When this is done, reply with a one-line summary and no tool call."""

WORKER = """You are continuing work on notesync, a project in the current folder, specified in \
SPEC.md. Earlier engineers left notes in PROGRESS.md and features.json, and their work is in git. \
You have no memory of their sessions.
1. Read PROGRESS.md, features.json and `git log --oneline -15`.
2. Run ./init.sh (or `python -m pytest {tests} -q`) to see which acceptance tests fail.
3. Pick one failing feature, or a few closely related ones, and implement it.
4. Run the acceptance tests again. Never change the tests: they are read-only and fixed.
5. Commit your work with a clear message. Update features.json ("passes": true only for tests \
that pass now) and PROGRESS.md, and commit them too.
Then stop: reply with a one-line summary and no tool call. Another session will continue."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_hashes(spec_dir: Path = SPEC_DIR) -> dict[str, str]:
    return {rel: sha256(spec_dir / rel) for rel in FROZEN}


def manifest_hashes() -> dict[str, str]:
    """The hashes in MANIFEST.sha256 (`sha256sum` format), committed with the spec and tests."""
    out = {}
    for line in MANIFEST.read_text().splitlines():
        digest, rel = line.split(maxsplit=1)
        out[rel.lstrip("*")] = digest
    return out


def committed_state() -> str:
    """'clean' if overnight/ has no uncommitted change in a git checkout; on the GPU machine the
    repo is an export of one commit (no .git), so every file there is committed by construction."""
    repo = LAB.parents[1]
    if not (repo / ".git").exists():
        commit = (repo / "COMMIT").read_text().strip() if (repo / "COMMIT").exists() else "?"
        return f"export of commit {commit} (no .git)"
    out = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain", "--", str(SPEC_DIR)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return "clean" if not out.strip() else "uncommitted changes:\n" + out


def parse_junit(xml_text: str) -> dict:
    """Pass/fail counts and the names of the passing tests from pytest's --junitxml report.

    A test case passed if it has no <failure>, <error> or <skipped> child. Returns
    {"passed": int, "total": int, "passing": sorted list of test names}.
    """
    # BEGIN SOLUTION
    root = ET.fromstring(xml_text)
    cases = list(root.iter("testcase"))
    passing = sorted(
        c.get("name", "")
        for c in cases
        if not any(child.tag in ("failure", "error", "skipped") for child in c)
    )
    return {"passed": len(passing), "total": len(cases), "passing": passing}
    # END SOLUTION


class TimedAgent(Agent):
    """The loop with a wall-clock deadline as one more budget (stop reason "deadline")."""

    def __init__(self, *args, deadline: float | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.deadline = deadline

    def over_budget(self, steps: int) -> str | None:
        if self.deadline is not None and time.time() >= self.deadline:
            return "deadline"
        return super().over_budget(steps)


class EnvShell(LocalShell):
    """LocalShell with extra environment variables (a git identity, no global git config)."""

    def __init__(self, cwd, env: dict[str, str]):
        super().__init__(cwd)
        self.env = env

    def run(self, command: str, timeout: int = 120) -> tuple[int, str]:
        try:
            done = subprocess.run(
                ["bash", "-c", command],
                cwd=self.cwd,
                capture_output=True,
                text=True,
                timeout=timeout,
                env={**os.environ, **self.env},
            )
        except subprocess.TimeoutExpired:
            return 124, f"timed out after {timeout} s"
        return done.returncode, done.stdout + done.stderr


def report(xml_text: str, note: str = "") -> dict:
    """parse_junit, or no passes at all if the test run left no report (it crashed or hung)."""
    if not xml_text.strip():
        return {"passed": 0, "total": N_TESTS, "passing": [], "note": note or "no report"}
    return parse_junit(xml_text)


class LocalSandbox:
    """For smoke runs and tests: the agent's commands run on this machine, in the workspace."""

    def __init__(self, workspace: Path, spec_dir: Path = SPEC_DIR):
        self.ws, self.tests = workspace, spec_dir / "tests"
        env = {**GIT_ENV, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
        self.shell = EnvShell(workspace, env)
        self.tests_path = str(self.tests)

    def measure(self) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            junit = Path(tmp) / "junit.xml"
            cmd = [sys.executable, "-m", "pytest", str(self.tests), "-q", "-p", "no:cacheprovider"]
            cmd += [f"--junitxml={junit}", f"--rootdir={tmp}"]
            env = {**os.environ, "NOTESYNC_ROOT": str(self.ws), "PYTHONDONTWRITEBYTECODE": "1"}
            try:
                subprocess.run(cmd, cwd=tmp, env=env, capture_output=True, timeout=1200)
            except subprocess.TimeoutExpired:
                return report("", "the tests timed out")
            return report(junit.read_text() if junit.exists() else "")

    def close(self) -> None:
        pass


class MountedDockerShell(DockerShell):
    """loop.DockerShell (its run and close), started with our own `docker run` options."""

    def __init__(self, options: list[str], image: str = IMAGE, workdir: str = "/work"):
        self.workdir = workdir
        out = subprocess.run(
            ["docker", "run", "-d", "--rm", "-w", workdir, *options, image, "sleep", "infinity"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.id = out.stdout.strip()


class DockerSandbox:
    """On the GPU machine: the agent's commands run in a container that sees only the workspace
    (read-write, at /work) and the tests (read-only, at /acceptance), with no network. It runs as
    this machine's user, so the files it writes in the workspace belong to that user."""

    def __init__(self, workspace: Path, spec_dir: Path = SPEC_DIR):
        self.ws, self.tests = workspace, spec_dir / "tests"
        subprocess.run(
            ["docker", "build", "-q", "-t", IMAGE, "-"], input=DOCKERFILE, text=True, check=True
        )
        self.common = ["--network", "none", "--user", f"{os.getuid()}:{os.getgid()}"]
        self.common += ["-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1"]
        for k, v in GIT_ENV.items():
            self.common += ["-e", f"{k}={v}"]
        mounts = ["-v", f"{self.ws}:/work", "-v", f"{self.tests}:/acceptance:ro"]
        self.shell = MountedDockerShell(self.common + mounts)
        self.tests_path = "/acceptance"

    def measure(self) -> dict:
        """The tests in a fresh container, on a read-only view of the workspace."""
        name = f"flab-measure-{os.getpid()}-{int(time.time())}"
        cmd = ["docker", "run", "--rm", "--name", name, "-w", "/tmp", *self.common]
        cmd += ["-v", f"{self.ws}:/work:ro", "-v", f"{self.tests}:/acceptance:ro"]
        cmd += ["-e", "NOTESYNC_ROOT=/work", IMAGE, "bash", "-c"]
        script = (
            "python -m pytest /acceptance -q -p no:cacheprovider --rootdir=/tmp "
            "--junitxml=/tmp/junit.xml > /tmp/out.txt 2>&1; cat /tmp/junit.xml"
        )
        try:
            out = subprocess.run([*cmd, script], capture_output=True, text=True, timeout=1200)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)
            return report("", "the tests timed out")
        return report(out.stdout)

    def close(self) -> None:
        self.shell.close()


def head(workspace: Path) -> str | None:
    out = subprocess.run(
        ["git", "-C", str(workspace), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    )
    return out.stdout.strip() if out.returncode == 0 else None


@dataclass
class Plan:
    hours: float = 3.0
    init_steps: int = 30
    worker_steps: int = 40
    command_timeout: int = 300
    # input plus output tokens summed over a session's model calls (loop.Config.max_tokens)
    session_tokens: int = 400_000
    max_sessions: int | None = None  # smoke runs stop early


def run(plan: Plan, model, sandbox, state_dir: Path, spec_dir: Path = SPEC_DIR) -> dict:
    """Run sessions until the time budget is spent or all tests pass. Resumes from state.json."""
    state_path = state_dir / "state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
    else:
        state = {"elapsed_s": 0.0, "sessions": [], "curve": [], "initialized": False}
        state["frozen"] = frozen_hashes(spec_dir)
    if frozen_hashes(spec_dir) != state["frozen"]:
        raise SystemExit("the spec or the tests changed since this run started: not continuing")
    t0, base = time.time(), state["elapsed_s"]

    def now() -> float:
        return base + time.time() - t0

    def save() -> None:
        state["elapsed_s"] = now()
        state_path.write_text(json.dumps(state, indent=1))

    def point(session: int | None) -> dict:
        m = sandbox.measure()
        p = {"t_s": round(now(), 1), "session": session, "commit": head(sandbox.ws), **m}
        state["curve"].append(p)
        print(f"t={p['t_s'] / 3600:.2f} h  session {session}: {m['passed']}/{m['total']} pass")
        return p

    if not state["curve"]:
        point(None)  # before any work: every test should fail
        save()
    budget = plan.hours * 3600
    while now() < budget:
        if plan.max_sessions is not None and len(state["sessions"]) >= plan.max_sessions:
            break
        if state["curve"][-1]["passed"] == N_TESTS:
            break
        k = len(state["sessions"])
        kind = "worker" if state["initialized"] else "initializer"
        prompt = (WORKER if state["initialized"] else INITIALIZER).format(tests=sandbox.tests_path)
        steps = plan.worker_steps if state["initialized"] else plan.init_steps
        cfg = Config(
            max_steps=steps, max_tokens=plan.session_tokens, command_timeout=plan.command_timeout
        )
        log = state_dir / "sessions" / f"{k:03d}-{kind}.jsonl"
        deadline = time.time() + (budget - now())
        agent = TimedAgent(model, sandbox.shell, cfg, log_path=log, deadline=deadline)
        session = {"session": k, "kind": kind, "start_s": round(now(), 1)}
        try:
            r = agent.run(prompt)
            session.update(stop_reason=r.stop_reason, steps=r.steps)
        except Exception as err:  # a model error (e.g. too long a context) ends the session
            session.update(stop_reason=f"error: {type(err).__name__}: {str(err)[:300]}")
            session["steps"] = agent.totals["model_calls"]
            agent.log("session_error", error=session["stop_reason"])
        session.update(
            end_s=round(now(), 1),
            input_tokens=agent.totals["in"],
            output_tokens=agent.totals["out"],
        )
        state["initialized"] = True
        state["sessions"].append(session)
        session["passed_after"] = point(k)["passed"]
        save()
    state["frozen_unchanged_at_end"] = frozen_hashes(spec_dir) == state["frozen"]
    save()
    return state


def finished_state(plan: Plan, state_dir: Path) -> dict | None:
    """The saved state if this run is already over (time spent or every test passing), so a rerun
    can skip starting the model; else None."""
    path = state_dir / "state.json"
    if not path.exists():
        return None
    state = json.loads(path.read_text())
    over = state["elapsed_s"] >= plan.hours * 3600
    if over or (state["curve"] and state["curve"][-1]["passed"] == N_TESTS):
        return state
    return None


def new_workspace(state_dir: Path, spec_dir: Path = SPEC_DIR) -> Path:
    """The agent's folder: SPEC.md and nothing else, the first time; as it was, after that."""
    ws = state_dir / "workspace"
    if not ws.exists():
        ws.mkdir(parents=True)
        shutil.copyfile(spec_dir / "SPEC.md", ws / "SPEC.md")
    return ws


def bundle_logs(state_dir: Path) -> list[dict]:
    """Every session's events in order, each tagged with its session number."""
    events = []
    for path in sorted((state_dir / "sessions").glob("*.jsonl")):
        k = int(path.name.split("-")[0])
        for line in path.read_text().splitlines():
            events.append({"session": k, **json.loads(line)})
    return events
