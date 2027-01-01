# Same as solution/step9.py: nothing to write in this file.
"""Step 9: a ratchet loop: Karpathy's autoresearch on the same GPU, with this lab's loop as agent.

Run with ./run.sh step9               on the GPU machine (3 hours of experiments by default)
         ./run.sh step9 --hours 8     the brief's full night
         ./run.sh step9 --smoke       on a laptop: a fake autoresearch and a scripted server

Status: ran on 31 December 2026 on one H100 for 3 hours (README).

In order, as the brief's check says:
1. checks that there is an NVIDIA GPU, and uses only the first (CUDA_VISIBLE_DEVICES=0);
2. clones autoresearch at a pinned commit and runs `uv sync` and `uv run prepare.py` once;
3. runs `uv run train.py` by hand, before any agent, for the baseline, and stops if it prints no
   val_bpb;
4. makes the branch autoresearch/flab, writes results.tsv with that baseline, starts vLLM with
   sleep mode, and gives the agent program.md in sessions of 40 steps until the time is up.
The agent runs on the GPU machine itself, not in a container (it needs the GPU), so the loop's
denylist is on. At the end it counts kept, reverted and crashed experiments from its own record
of each training run, sorts each kept change into hyperparameter or structural (ratchet.py), and
puts the agent's results.tsv next to that. A rerun after a preemption skips the finished parts
and continues the sessions.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from flab import results_dir, write_result

from . import ratchet, serve
from .fakeserver import FakeServer, turns
from .loop import Config, OpenAIModel
from .overnight import TimedAgent

OUT = results_dir(__package__)
LAB = Path(__file__).resolve().parents[1]
SESSION_STEPS = 40

PREFACE = """The setup steps in program.md (below) are done: the run tag is `flab`, you are on \
the branch {branch}, the data and tokenizer are in ~/.cache/autoresearch/, and results.tsv holds \
the header and the baseline that was run before you started (val_bpb {bpb:.6f}). Skip the setup \
and go straight to the experiment loop. Nobody will answer questions. The harness stops a \
training run after 11 minutes and frees the GPU, so never kill processes: kill, pkill and \
killall are refused. This session ends after \
{steps} of your replies; the next one starts fresh with this message, the current results.tsv \
and the git log, so keep results.tsv up to date.

Current results.tsv:
{tsv}
git log --oneline -10:
{log}

program.md:
{program}"""


def arg(name: str, default: str) -> str:
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def one_gpu() -> list[str]:
    """The brief's check: autoresearch needs a single NVIDIA GPU."""
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as err:
        raise SystemExit(f"autoresearch needs an NVIDIA GPU and nvidia-smi: {err}") from err
    gpus = [line for line in out.stdout.splitlines() if line.startswith("GPU ")]
    if not gpus:
        raise SystemExit("nvidia-smi lists no GPU")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # one GPU, as autoresearch expects
    return gpus


def clone(repo: Path, source: str, commit: str) -> None:
    if not (repo / ".git").exists():
        subprocess.run(["git", "clone", "-q", source, str(repo)], check=True)
        ratchet.git(repo, "checkout", "-q", commit)
    for key, value in ratchet.AGENT_GIT.items():
        ratchet.git(repo, "config", key, value)


def dataset_revision() -> str | None:
    """The dataset commit prepare.py downloaded from (it reads the main branch, unpinned)."""
    url = f"https://huggingface.co/api/datasets/{ratchet.DATASET}"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return json.loads(r.read()).get("sha")
    except OSError:
        return None


def clean_env() -> dict[str, str]:
    """This process's environment without the lab's VIRTUAL_ENV, so that `uv` in autoresearch's
    folder uses autoresearch's own environment without a warning."""
    return {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}


def run_logged(cmd: list[str], cwd: Path, log: Path, timeout: int) -> str:
    with log.open("w") as f:
        subprocess.run(
            cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, env=clean_env()
        )
    return log.read_text(errors="replace")


def prepare_and_baseline(repo: Path, work: Path, state: dict, runner: list[str], uv: bool) -> None:
    """Steps 2 and 3 of the docstring, each done once."""
    if not state.get("prepared"):
        if uv:
            subprocess.run(["uv", "sync"], cwd=repo, check=True, env=clean_env())
        text = run_logged([*runner, "prepare.py"], repo, work / "prepare.log", 3600)
        state.update(prepared=True, prepare_log_tail=text[-2000:])
        state["dataset_revision"] = dataset_revision() if uv else "smoke"
    if "baseline" not in state:
        text = run_logged([*runner, "train.py"], repo, work / "baseline.log", 1200)
        summary = ratchet.parse_summary(text)
        if "val_bpb" not in summary:
            raise SystemExit(f"the manual baseline printed no val_bpb: see {work}/baseline.log")
        state["baseline"] = summary


def start_branch(repo: Path, base: str, bpb: float, memory_mb: float) -> None:
    if ratchet.git(repo, "branch", "--list", ratchet.BRANCH):
        ratchet.git(repo, "checkout", "-q", ratchet.BRANCH)
        return
    ratchet.git(repo, "checkout", "-q", "-b", ratchet.BRANCH, base)
    row = f"{base[:7]}\t{bpb:.6f}\t{memory_mb / 1024:.1f}\tkeep\tbaseline (run before the agent)\n"
    (repo / "results.tsv").write_text(ratchet.TSV_HEADER + row)


def make_fake_autoresearch(path: Path) -> str:
    """A tiny stand-in for autoresearch, for the smoke run: train.py prints a val_bpb that depends
    on LR and on one line of code, in a fraction of a second."""
    path.mkdir(parents=True)
    (path / "prepare.py").write_text("open('prepared.txt', 'w').write('ok')\n")
    (path / "program.md").write_text("Lower val_bpb by changing train.py. Commit, train, keep.\n")
    (path / "train.py").write_text(
        "LR = 0.04\nDEPTH = 8\n"
        "penalty = 0 if DEPTH == 8 else 0.01\n"
        "val = 1.0 + abs(LR - 0.02) * 10 + penalty\n"
        "print('---')\nprint(f'val_bpb:          {val:.6f}')\n"
        "print('peak_vram_mb:     100.0')\nprint('training_seconds: 0.1')\n"
    )
    subprocess.run(["git", "-C", str(path), "init", "-q"], check=True)
    for key, value in ratchet.AGENT_GIT.items():
        ratchet.git(path, "config", key, value)
    ratchet.git(path, "add", "-A")
    ratchet.git(path, "commit", "-q", "-m", "fake autoresearch")
    return ratchet.git(path, "rev-parse", "HEAD")


def smoke_policy():
    """Session 1 lowers LR (better: kept). Session 2 changes a line of code (worse: reverted)."""
    sessions = []

    def edit(old: str, new: str) -> str:
        code = f"p.write_text(p.read_text().replace({old!r}, {new!r}))"
        return f"python3 -c \"import pathlib; p = pathlib.Path('train.py'); {code}\""

    def policy(messages):
        if turns(messages) == 0:
            sessions.append(len(sessions))
        k, t = sessions[-1], turns(messages)
        if k == 0:
            script = [
                edit("LR = 0.04", "LR = 0.03") + " && git commit -qam 'lower LR to 0.03'",
                "python3 train.py > run.log 2>&1",
                "grep '^val_bpb' run.log",
                "printf '%s\\t0.900000\\t0.1\\tkeep\\tlower LR\\n' $(git rev-parse --short HEAD)"
                " >> results.tsv",
            ]
            return [script[t]] if t < len(script) else "Kept: LR 0.03 is better."
        script = [
            edit("0 if DEPTH == 8 else 0.01", "0.05") + " && git commit -qam 'add penalty'",
            "python3 train.py > run.log 2>&1",
            "git reset -q --hard HEAD~1",
        ]
        return [script[t]] if t < len(script) else "Reverted: worse."

    return policy


def run_sessions(server, repo: Path, work: Path, state: dict, hours: float, max_sessions: int):
    """Agent sessions of up to SESSION_STEPS model replies each, until `hours` have been spent."""
    state_path, base = work / "state.json", state["baseline"]
    t0, before = time.time(), state["elapsed_s"]

    def now() -> float:
        return before + time.time() - t0

    model = OpenAIModel(serve.SERVED_NAME, base_url=server.url, api_key=server.api_key)
    state["tries"] = state.get("tries", 0) + 1
    state_path.write_text(json.dumps(state, indent=1))
    shell = ratchet.GpuShareShell(repo, server, work / "runs.jsonl", now, attempt=state["tries"])
    while now() < hours * 3600 and len(state["sessions"]) < max_sessions:
        k = len(state["sessions"])
        prompt = PREFACE.format(
            branch=ratchet.BRANCH,
            bpb=base["val_bpb"],
            steps=SESSION_STEPS,
            tsv=(repo / "results.tsv").read_text(),
            log=ratchet.git(repo, "log", "--oneline", "-10"),
            program=(repo / "program.md").read_text(),
        )
        cfg = Config(max_steps=SESSION_STEPS, denylist=True, command_timeout=300)
        deadline = time.time() + hours * 3600 - now()
        log = work / "sessions" / f"{k:03d}.jsonl"
        if log.exists():  # a session that was cut off (preemption or crash): keep its log
            kept = log.with_name(f"{k:03d}-interrupted-{int(time.time())}.jsonl")
            log.rename(kept)
            state.setdefault("interrupted_sessions", []).append(kept.name)
        agent = TimedAgent(model, shell, cfg, log_path=log, deadline=deadline)
        session = {"session": k, "start_s": round(now(), 1)}
        try:
            r = agent.run(prompt)
            session.update(stop_reason=r.stop_reason, steps=r.steps)
        except Exception as err:  # a failed model call ends the session, not the run
            session["stop_reason"] = f"error: {type(err).__name__}: {str(err)[:300]}"
        session.update(end_s=round(now(), 1), tokens=agent.totals["in"] + agent.totals["out"])
        state["sessions"].append(session)
        state["elapsed_s"] = now()
        state_path.write_text(json.dumps(state, indent=1))


def main() -> None:
    smoke = "--smoke" in sys.argv
    work = LAB / "outputs" / ("smoke/autoresearch" if smoke else "autoresearch")
    if smoke:
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        source = str(work / "upstream")
        commit = make_fake_autoresearch(Path(source))
        runner, gpus, hours, out = [sys.executable], ["smoke: no GPU"], 0.2, LAB / "outputs/smoke"
    else:
        work.mkdir(parents=True, exist_ok=True)
        source, commit, runner, out = ratchet.REPO_URL, ratchet.COMMIT, ["uv", "run"], OUT
        gpus, hours = one_gpu(), float(arg("--hours", "3"))
    repo, state_path = work / "repo", work / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"elapsed_s": 0.0}
    state.setdefault("sessions", [])
    clone(repo, source, commit)
    prepare_and_baseline(repo, work, state, runner, uv=not smoke)
    state_path.write_text(json.dumps(state, indent=1))
    base = state["baseline"]
    start_branch(repo, commit, base["val_bpb"], base.get("peak_vram_mb", 0.0))
    events: list[str] = []
    if smoke:
        with FakeServer(smoke_policy()) as server:
            run_sessions(server, repo, work, state, hours, max_sessions=2)
            events = server.events
    elif state["elapsed_s"] < hours * 3600:
        with serve.Server(LAB / "outputs" / "vllm-step9.log", sleep_mode=True) as server:
            run_sessions(server, repo, work, state, hours, max_sessions=10_000)
    records = work / "runs.jsonl"
    lines = records.read_text().splitlines() if records.exists() else []
    summary = ratchet.summarise(repo, [json.loads(line) for line in lines], commit, base["val_bpb"])
    result = {
        "smoke": smoke,
        "gpus": gpus,
        "autoresearch": {"repo": source, "commit": commit},
        "dataset": {"id": ratchet.DATASET, "revision": state.get("dataset_revision")},
        "server": serve.server_info() if not smoke else "scripted (fakeserver.py)",
        "hours_planned": hours,
        "elapsed_hours": state["elapsed_s"] / 3600,
        "manual_baseline": base,
        "sessions": state["sessions"],
        "classified_by": "the rule in ratchet.classify_change, not read by a person yet",
        **summary,
    }
    if smoke:
        result["server_events"] = events
    counts = summary["status_counts"]
    print(f"kept {counts.get('kept', 0)}, reverted {counts.get('reverted', 0)}, all {counts}")
    print(f"wrote {write_result(out / 'step9_ratchet.json', result)}")


if __name__ == "__main__":
    main()
