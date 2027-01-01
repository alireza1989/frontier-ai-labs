"""Step 9's ratchet loop: Karpathy's autoresearch, driven by this lab's loop on the open model.

autoresearch (https://github.com/karpathy/autoresearch, pinned below) gives an agent one file to
change, train.py, a fixed five-minute training budget and one number, val_bpb (lower is better).
Its program.md tells the agent to commit each idea, train, keep the commit if val_bpb improved
and `git reset` back if it did not, and to log every run in results.tsv.

The model and the training share one GPU. While a command trains, vLLM sleeps (its weights move
to CPU memory, its KV cache is dropped), and it wakes when training ends; the agent waits for
the command's output either way. The shell also records every training run itself (the commit,
whether train.py had uncommitted changes, val_bpb), so the count of kept and reverted
experiments does not depend on the agent keeping results.tsv honestly.

The agent's commands run on the GPU machine itself, next to the harness. Two things keep them
from stopping it. Each command starts in a session of its own, so a `kill 0` or a signal to the
command's process group reaches only that command. And commands that kill processes by name or
number (`kill`, `pkill`, `killall`) are refused: `pkill -f "uv run"` or `pkill python` would
match the harness, which runs as `uv run python -m solution.step9`. The agent does not need
them, because the shell stops a training run that outlives its time limit, with everything that
run started.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from .loop import LocalShell

REPO_URL = "https://github.com/karpathy/autoresearch"
COMMIT = "228791fb499afffb54b46200aca536f79142f117"  # master on 25 Mar 2026, checked 31 Dec 2026
BRANCH = "autoresearch/flab"
DATASET = "karpathy/climbmix-400b-shuffle"  # prepare.py downloads it from the main branch
TRAIN_RUN = re.compile(r"(\buv\s+run\s+(python3?\s+)?|\bpython3?\s+)(\./)?train\.py\b")
KILL = re.compile(r"\b(kill|pkill|killall|fuser\s+-k)\b")
REFUSED_KILL = (
    "refused: this shell does not run kill, pkill or killall. The harness stops a training run "
    "that takes longer than its time limit, so you never need to kill a process yourself."
)
TSV_HEADER = "commit\tval_bpb\tmemory_gb\tstatus\tdescription\n"
AGENT_GIT = {"user.name": "agent", "user.email": "agent@example.com", "commit.gpgsign": "false"}


def git(repo: Path, *args: str, check: bool = True) -> str:
    out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if check and out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {out.stderr.strip()}")
    return out.stdout.strip()


def parse_summary(text: str) -> dict:
    """The `key: value` lines train.py prints after its last `---` line, as numbers."""
    if "\n---" not in "\n" + text:
        return {}
    tail = ("\n" + text).rsplit("\n---", 1)[1]
    out = {}
    for m in re.finditer(r"^(\w+):\s+([-+0-9.eE]+)\s*$", tail, re.M):
        try:
            out[m.group(1)] = float(m.group(2))
        except ValueError:
            pass
    return out


class GpuShareShell(LocalShell):
    """Runs the agent's commands in the autoresearch folder. A command that trains (it runs
    train.py with uv or python) gets up to `train_timeout` seconds, with vLLM asleep, and is
    recorded in `record` (one JSON line per run)."""

    def __init__(
        self,
        repo: Path,
        server,
        record: Path,
        clock: Callable[[], float],
        train_timeout: int = 660,
        attempt: int = 1,
    ):
        super().__init__(repo)
        self.repo, self.server, self.record, self.clock = repo, server, record, clock
        # Which start of step 9 this is: after a crash or preemption the clock starts again from
        # the last saved session, so `t_s` alone can't tell two starts' runs apart.
        self.attempt = attempt
        self.train_timeout = train_timeout
        # The harness runs inside the lab's uv environment; train.py needs autoresearch's own.
        self.env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}

    def _run(self, command: str, timeout: int) -> tuple[int, str]:
        """Run `command` in a new session; on time-out, kill its whole process group."""
        proc = subprocess.Popen(
            ["bash", "-c", command],
            cwd=self.repo,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=self.env,
            start_new_session=True,
        )
        self.last_group = proc.pid  # the command's process group (and session)
        try:
            out, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            return 124, f"timed out after {timeout} s"
        return proc.returncode, out

    def run(self, command: str, timeout: int = 120) -> tuple[int, str]:
        if KILL.search(command):
            return 126, REFUSED_KILL
        if not TRAIN_RUN.search(command):
            return self._run(command, timeout)
        commit = git(self.repo, "rev-parse", "HEAD")
        dirty = bool(git(self.repo, "status", "--porcelain", "--", "train.py"))
        self.server.sleep()
        t0 = time.time()
        try:
            code, out = self._run(command, self.train_timeout)
            self.wait_for_training(t0)
        finally:
            self.server.wake()
        text = out
        log = self.repo / "run.log"
        if log.exists() and log.stat().st_mtime >= t0:
            text += "\n" + log.read_text(errors="replace")
        row = {"t_s": round(self.clock(), 1), "try": self.attempt, "commit": commit, "dirty": dirty}
        row["exit_code"] = code
        row["seconds"] = round(time.time() - t0, 1)
        row.update(parse_summary(text))
        with self.record.open("a") as f:
            f.write(json.dumps(row) + "\n")
        return code, out

    def wait_for_training(self, t0: float) -> None:
        """If the agent started training in the background, wait until it ends, or kill what
        the command started once the time limit has passed."""
        pattern = r"train\.py"
        busy = ["pgrep", "-u", str(os.getuid()), "-f", pattern]
        while subprocess.run(busy, stdout=subprocess.DEVNULL).returncode == 0:
            if time.time() - t0 >= self.train_timeout:
                try:
                    os.killpg(self.last_group, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                return
            time.sleep(5)


def classify_change(diff: str) -> str:
    """How a kept experiment changed train.py, from `git diff parent commit -- train.py`.

    'hyperparameter' if every changed line (added or removed, ignoring blank and comment-only
    lines) assigns a module-level constant such as `DEPTH = 8` or `MATRIX_LR = 0.04`;
    'structural' if any other line changed; 'none' if nothing did.
    """
    # BEGIN SOLUTION
    changed = [
        line[1:]
        for line in diff.splitlines()
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
    ]
    changed = [c for c in changed if c.strip() and not c.strip().startswith("#")]
    if not changed:
        return "none"
    constant = re.compile(r"^[A-Z][A-Z0-9_]*\s*=(?!=)")
    return "hyperparameter" if all(constant.match(c) for c in changed) else "structural"
    # END SOLUTION


def tally(records: list[dict], history: set[str], base: str) -> list[dict]:
    """Each training run with a status, from the shell's records.

    `history` holds the commits in the branch's history at the end (`git rev-list HEAD`) and
    `base` the commit the agent started from. A run is 'uncommitted' if train.py had changes
    that were not committed, 'crash' if it printed no val_bpb, 'baseline' if it trained `base`,
    'kept' if its commit is in `history` and 'reverted' if not. Every run is listed, so a commit
    trained twice gives two runs with the same status.
    """
    # BEGIN SOLUTION
    out = []
    for r in records:
        if r["dirty"]:
            status = "uncommitted"
        elif "val_bpb" not in r:
            status = "crash"
        elif r["commit"] == base:
            status = "baseline"
        elif r["commit"] in history:
            status = "kept"
        else:
            status = "reverted"
        out.append({**r, "status": status})
    return out
    # END SOLUTION


def agent_tsv(path: Path) -> dict:
    """What the agent's own results.tsv says: rows and how many of each status."""
    if not path.exists():
        return {"rows": 0, "status_counts": {}}
    rows = [line.split("\t") for line in path.read_text().splitlines()[1:] if line.strip()]
    counts: dict[str, int] = {}
    for row in rows:
        status = row[3].strip() if len(row) > 3 else "?"
        counts[status] = counts.get(status, 0) + 1
    return {"rows": len(rows), "status_counts": counts}


def summarise(repo: Path, records: list[dict], base: str, baseline_bpb: float) -> dict:
    history = set(git(repo, "rev-list", "HEAD").split())
    runs = tally(records, history, base)
    counts: dict[str, int] = {}
    for r in runs:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    kept, seen = [], set()
    for r in runs:  # one entry per kept commit, in the order the runs were recorded
        if r["status"] != "kept" or r["commit"] in seen:
            continue
        seen.add(r["commit"])
        parent = git(repo, "rev-parse", f"{r['commit']}^")
        diff = git(repo, "diff", parent, r["commit"], "--", "train.py")
        kept.append(
            {
                "commit": r["commit"][:7],
                "message": git(repo, "log", "-1", "--format=%s", r["commit"]),
                "val_bpb": r["val_bpb"],
                "kind": classify_change(diff),
                "diff": diff[:4000],
            }
        )
    kinds: dict[str, int] = {}
    for k in kept:
        kinds[k["kind"]] = kinds.get(k["kind"], 0) + 1
    best = min((k["val_bpb"] for k in kept), default=None)
    return {
        "runs": runs,
        "status_counts": counts,
        "note": "status_counts counts runs; `kept` and `kept_kinds` count kept commits. Kept "
        "means still in the branch's history at the end, which includes commits that undo "
        "an earlier change.",
        "kept": kept,
        "kept_kinds": kinds,
        "baseline_val_bpb": baseline_bpb,
        "best_kept_val_bpb": best,
        "improvement": baseline_bpb - best if best is not None else None,
        "agent_results_tsv": agent_tsv(repo / "results.tsv"),
    }
