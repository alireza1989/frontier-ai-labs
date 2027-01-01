"""Step 11: 30 OSWorld-Verified tasks in OSWorld's own desktops, with the open and the API model,
at two step limits.

Status: ran on 31 December 2026 (UTC-5): the open model on one A100 40 GB, claude-haiku-5-5 from
my Mac through the tunnel (results/step11/ and results/step11_osworld.json). Needs a Linux
machine with KVM (on Google Cloud, a VM created with nested
virtualization), Docker, and for the open model one NVIDIA GPU with 40 GB. The API model's runs
are made from a laptop, through an ssh tunnel to the same desktops.

    ./run.sh step11 setup        on the GPU machine: checks KVM and Docker, clones OSWorld at the
                                 pinned commit and installs its environment, downloads and checks
                                 the Ubuntu guest disk (12.3 GB), pulls the pinned QEMU image
    ./run.sh step11 serve --lanes 2 --port 8300
                                 on the GPU machine: desktops for another client (the laptop)
    ./run.sh step11 run --model gui-owl --start-envs --lanes 2
                                 on the GPU machine: the open model, with its own desktops
    ./run.sh step11 run --model MODEL --env-port 8300 --lanes 2 [--yes]
                                 on a laptop, with the tunnel open: an API model through LiteLLM
                                 (prints a cost bound and stops without --yes)
    ./run.sh step11 report       the table, from results/step11/ (no GPU)

Every task runs once at each step limit (15 and 50), from a fresh guest. A run ends when the
agent says it is done or gives up, or at the limit; then OSWorld's checker for the task scores
the desktop (0 to 1). Each run is saved to results/step11/<model>/limit<N>/ with its step limit,
and a rerun skips the runs that were scored. A run that could not be scored because the
environment failed (a guest that did not boot, a task setup that failed, a server error) is saved
with `scored: false` and its error, left out of the scores, and tried again by the next run.

Neither agent is told the step limit. The open model uses its own prompt format (owl.py) and the
API model function tools (open_agent.ToolPolicy), the same two designs as step 10 and step 3.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from flab import results_dir, write_result

from . import open_agent, owl, serve, tier1
from .screens import OSWorldScreen

OUT = results_dir(__package__)
UNITS = OUT / "step11"
OPEN = "gui-owl"
LOGS = Path("outputs") / "tier1_logs"
# Per step of the API model, for the cost bound. In the run of 31 December 2026, claude-haiku-5-5
# read 5,585 input tokens a step (5,155 at the 15-step limit, 5,892 at 50) and wrote 294.
TOKENS_PER_STEP_IN = 6000
TOKENS_PER_STEP_OUT = 300


# ---- setup (GPU machine) ------------------------------------------------------------------


def sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, **kw)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def extract_durably(archive: Path, target: Path, size: int) -> None:
    """Unzip the member named like `target` to `target`, so that `target` exists only when every
    byte is written and flushed to the disk.

    It is written under a temporary name, checked for size, fsynced, then renamed. zipfile
    checks the member's CRC-32 as it reads. A machine that stops halfway leaves only the
    temporary file, which the next run overwrites.
    """
    # BEGIN SOLUTION
    partial = target.with_name(target.name + ".partial")
    with zipfile.ZipFile(archive) as z, z.open(target.name) as src, open(partial, "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 24)
        dst.flush()
        os.fsync(dst.fileno())
    if partial.stat().st_size != size:
        partial.unlink()
        raise RuntimeError(f"{target.name} unzipped to the wrong size; expected {size} bytes")
    os.replace(partial, target)
    fd = os.open(target.parent, os.O_RDONLY)  # make the rename itself durable
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    # END SOLUTION


def setup() -> None:
    if not Path("/dev/kvm").exists():
        raise SystemExit(
            "No /dev/kvm here. OSWorld's desktops need KVM; on Google Cloud, create the VM with "
            "`gcloud compute instances create ... --enable-nested-virtualization` (an Intel "
            "machine such as a2-highgpu-1g; see the README)."
        )
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        raise SystemExit("Docker is not running or not usable: run `gpu/gcp.sh docker NAME`.")
    d = tier1.OSWORLD_DIR
    if not (d / ".git").exists():
        sh(["git", "clone", "--filter=blob:none", tier1.OSWORLD_REPO, str(d)])
    head = subprocess.run(
        ["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    if head.stdout.strip() != tier1.OSWORLD_COMMIT:
        sh(["git", "-C", str(d), "fetch", "origin", tier1.OSWORLD_COMMIT])
        sh(["git", "-C", str(d), "checkout", "--detach", tier1.OSWORLD_COMMIT])
    # OSWorld's own pins, from its uv.lock at that commit; Python 3.12 like the lab. agp-client
    # is a git submodule with an ssh URL, used only by one of OSWorld's agents; it is not cloned,
    # so it is not installed.
    sh(
        ["uv", "sync", "--frozen", "--no-install-package", "agp-client", "--project", str(d)]
        + ["--python", "3.12"]
    )
    disk = tier1.GUEST_DISK
    if disk.exists() and disk.stat().st_size != tier1.GUEST_DISK_UNZIPPED_BYTES:
        print(
            f"{disk} is {disk.stat().st_size} bytes, not {tier1.GUEST_DISK_UNZIPPED_BYTES}: "
            "unzipping it again",
            flush=True,
        )
        disk.unlink()
    if not disk.exists():
        archive = disk.with_name(disk.name + ".zip")
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists() or archive.stat().st_size != tier1.GUEST_DISK_BYTES:
            sh(["curl", "-L", "--fail", "-C", "-", "-o", str(archive), tier1.GUEST_DISK_URL])
        print("checking the guest disk's SHA-256 ...", flush=True)
        if sha256(archive) != tier1.GUEST_DISK_SHA256:
            raise SystemExit(f"{archive} does not match the pinned SHA-256; delete it and rerun")
        print("unzipping the guest disk ...", flush=True)
        extract_durably(archive, disk, tier1.GUEST_DISK_UNZIPPED_BYTES)
        archive.unlink()  # 12 GB the run does not need, safe to drop once the disk is on disk
    # The unzipped disk is written back to the VM's disk in the background for minutes; wait for
    # that here, so the first container is not created while the disk is busy.
    sh(["sync"])
    sh(["docker", "pull", tier1.DOCKER_IMAGE])
    # One container made and removed, with the guest disk mounted as OSWorld mounts it, timed:
    # the first create on a machine can be slow (it took more than 60 s on the first smoke run).
    t0 = time.time()
    made = subprocess.run(
        ["docker", "create", "-v", f"{disk.absolute()}:/System.qcow2:ro", tier1.DOCKER_IMAGE],
        capture_output=True,
        text=True,
        check=True,
    )
    sh(["docker", "rm", made.stdout.strip()], capture_output=True)
    print(f"a test container was created and removed in {time.time() - t0:.0f} s")
    for domain, task_id in tier1.OSWORLD_TASKS:
        path = d / "evaluation_examples" / "examples" / domain / f"{task_id}.json"
        func = json.loads(path.read_text())["evaluator"]["func"]
        if "infeasible" in (func if isinstance(func, list) else [func]):
            raise SystemExit(f"{path} is an infeasible task; the task list is wrong")
    print(f"OSWorld ready: {len(tier1.OSWORLD_TASKS)} task files at {tier1.OSWORLD_COMMIT[:7]}")


def env_server_command(lanes: int, port: int) -> list[str]:
    """The command that starts the environment server in OSWorld's environment."""
    py = str((tier1.OSWORLD_DIR / ".venv" / "bin" / "python").absolute())
    return [py, "-m", "solution.osworld_server", "--lanes", str(lanes), "--port", str(port)]


def env_server_env() -> dict:
    lab = Path.cwd()
    return os.environ | {"PYTHONPATH": f"{lab}:{(lab / tier1.OSWORLD_DIR).absolute()}"}


def serve_envs(lanes: int, port: int) -> None:
    """`./run.sh step11 serve`: the environment server in the foreground, until stopped."""
    os.execve(env_server_command(lanes, port)[0], env_server_command(lanes, port), env_server_env())


class EnvServers:
    """`with EnvServers(lanes, port):` starts the desktops, waits until every lane answers, and
    stops them (and their containers) after."""

    def __init__(self, lanes: int, port: int):
        self.lanes, self.port = lanes, port
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> EnvServers:
        LOGS.mkdir(parents=True, exist_ok=True)
        self._log = open(LOGS / f"osworld-env-{self.port}.log", "w")
        cmd = env_server_command(self.lanes, self.port)
        self.proc = subprocess.Popen(
            cmd, stdout=self._log, stderr=subprocess.STDOUT, env=env_server_env()
        )
        screens = [OSWorldScreen(f"http://127.0.0.1:{self.port + i}") for i in range(self.lanes)]
        deadline = time.time() + 1800  # the first boot of each guest
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"the environment server exited; see {self._log.name}")
            if all(s.ready() for s in screens):
                return self
            time.sleep(10)
        self.__exit__()
        raise TimeoutError(f"the desktops did not start within 30 minutes; see {self._log.name}")

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=300)  # each lane removes its container
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self._log.close()


# ---- runs ---------------------------------------------------------------------------------


def unit_base(model: str, limit: int, domain: str, task_id: str) -> Path:
    return UNITS / tier1.slug(model) / f"limit{limit}" / f"{domain}__{task_id}"


def needs_run(base: Path) -> bool:
    """True unless the run is saved and was scored."""
    path = tier1.unit_path(base)
    return not path.exists() or not tier1.read_unit(path)["result"].get("scored")


def run_one(port: int, make_policy, model: str, limit: int, domain: str, task_id: str) -> dict:
    """One task at one step limit on one lane. Returns the saved row."""
    screen = OSWorldScreen(f"http://127.0.0.1:{port}")
    agent = open_agent.ScreenAgent(make_policy(), limit)
    row = {
        "model": model,
        "max_steps": limit,
        "domain": domain,
        "task": task_id,
        "osworld_commit": tier1.OSWORLD_COMMIT,
        "guest_disk_sha256": tier1.GUEST_DISK_SHA256,
        "docker_image": tier1.DOCKER_IMAGE,
    }
    if model == OPEN:
        row |= {"revision": tier1.MODEL_REVISION, "sampling": tier1.SAMPLING}
    t0 = time.time()
    try:
        instruction = screen.reset(domain, task_id)
        run = agent.loop(screen, task_id, instruction)
        if run.finished:
            screen.finish(agent.stop_status)
        row |= {"score": screen.evaluate(), "scored": True, "error": ""}
    except Exception as err:  # the environment or a model server failed, not the agent
        run = agent.current
        row |= {"score": None, "scored": False, "error": f"{type(err).__name__}: {err}"[:300]}
    row["seconds_total"] = round(time.time() - t0, 1)  # with the reset, waits and the checker
    if run is not None:
        row |= {
            "steps": run.steps,
            "finished": run.finished,
            "stop_status": agent.stop_status if run.finished else "",
            "hit_limit": not run.finished and run.steps >= limit,
            "input_tokens": run.input_tokens,
            "output_tokens": run.output_tokens,
            "cost_usd": run.cost_usd,
            "seconds_agent": round(run.seconds, 1),
            "trajectory": run.actions,
        }
    tier1.write_unit(unit_base(model, limit, domain, task_id), row)
    return row


def saved_cost(model: str) -> float:
    """The API cost recorded in this model's saved run files (0 for the open model)."""
    folder = UNITS / tier1.slug(model)
    if not folder.exists():
        return 0.0
    return sum(r.get("cost_usd") or 0.0 for r in tier1.load_units(folder))


def estimate(todo: list[tuple[int, str, str]]) -> float:
    """An upper bound on the API cost: every run uses its whole step limit."""
    if "FLAB_PRICE_IN" not in os.environ or "FLAB_PRICE_OUT" not in os.environ:
        sys.exit("set FLAB_PRICE_IN and FLAB_PRICE_OUT (dollars per million tokens) first")
    pin, pout = float(os.environ["FLAB_PRICE_IN"]), float(os.environ["FLAB_PRICE_OUT"])
    steps = sum(limit for limit, _, _ in todo)
    return steps * (TOKENS_PER_STEP_IN * pin + TOKENS_PER_STEP_OUT * pout) / 1e6


def run(a) -> None:
    task_list = tier1.OSWORLD_SMALL_TASKS if tier1.SMALL else tier1.OSWORLD_TASKS
    limits = tier1.STEP_LIMITS
    todo = [
        (limit, d, t)
        for d, t in task_list
        for limit in limits
        if needs_run(unit_base(a.model, limit, d, t))
    ]
    print(f"{len(todo)} runs to do for {a.model}", flush=True)
    if not todo:
        return
    # The cap counts what this model's saved runs already cost, so a rerun cannot spend it again.
    saved = saved_cost(a.model)
    spent, cap, lock = [saved], float(os.environ.get("FLAB_MAX_COST", "5")), threading.Lock()
    if saved:
        print(f"saved runs of {a.model} already cost ${saved:.3f}; that counts toward the cap")
    if a.model != OPEN:
        est = estimate(todo)
        print(
            f"cost bound: ${est:.2f} if every run used its whole step limit (token counts per "
            f"step are my estimate); cap ${cap}"
        )
        if not a.yes:
            sys.exit("add --yes to run it")
    lanes = queue.Queue()
    for i in range(a.lanes):
        lanes.put(a.env_port + i)

    def work(make_policy, item):
        limit, d, t = item
        with lock:
            if spent[0] > cap:
                return None
        port = lanes.get()
        try:
            row = run_one(port, make_policy, a.model, limit, d, t)
        finally:
            lanes.put(port)
        with lock:
            spent[0] += row.get("cost_usd") or 0.0
        print(
            a.model,
            f"limit {limit}",
            d,
            t[:8],
            row.get("score"),
            row.get("steps"),
            row["error"][:80],
            f"${spent[0]:.3f}",
            flush=True,
        )
        return row

    def go(make_policy):
        with ThreadPoolExecutor(a.lanes) as pool:
            list(pool.map(lambda item: work(make_policy, item), todo))

    def with_envs(make_policy):
        if a.start_envs:
            with EnvServers(a.lanes, a.env_port):
                go(make_policy)
            return
        ports = [a.env_port + i for i in range(a.lanes)]
        if not all(OSWorldScreen(f"http://127.0.0.1:{p}").ready() for p in ports):
            sys.exit(
                f"no environment server answers on ports {ports}: start one with "
                "`./run.sh step11 serve` (and the ssh tunnel), or pass --start-envs"
            )
        go(make_policy)

    if a.model == OPEN:
        if a.server_url:
            client = serve.Client(a.server_url)
            with_envs(lambda: owl.OwlPolicy(client))
        else:
            with serve.Server() as s:
                client = serve.Client(s.base_url)
                with_envs(lambda: owl.OwlPolicy(client))
    else:
        from .agents import LiteLLMModel

        model = LiteLLMModel(a.model)
        with_envs(lambda: open_agent.ToolPolicy(model))
    if spent[0] > cap:
        print(f"cost cap of ${cap} reached; the remaining runs were not started")


# ---- report -------------------------------------------------------------------------------


def summarise(rows: list[dict]) -> dict:
    """Per model and step limit: the mean score over scored runs, how many runs scored 1, how
    many the agent ended and how many hit the limit, steps, seconds, cost and the score per
    domain."""
    # BEGIN SOLUTION
    groups = defaultdict(list)
    for r in rows:
        if r.get("scored"):
            groups[(r["model"], r["max_steps"])].append(r)
    out = {}
    for (model, limit), rs in sorted(groups.items()):
        n = len(rs)
        domains = defaultdict(list)
        for r in rs:
            domains[r["domain"]].append(r["score"])
        costs = [r.get("cost_usd") for r in rs]
        out[f"{model} @ {limit}"] = {
            "model": model,
            "max_steps": limit,
            "runs": n,
            "mean_score": sum(r["score"] for r in rs) / n,
            "runs_scoring_1": sum(r["score"] >= 1 for r in rs),
            "runs_ended_by_agent": sum(bool(r.get("finished")) for r in rs),
            "runs_at_step_limit": sum(bool(r.get("hit_limit")) for r in rs),
            "mean_steps": sum(r["steps"] for r in rs) / n,
            "mean_seconds_agent": sum(r["seconds_agent"] for r in rs) / n,
            "total_cost_usd": None if None in costs else sum(costs),
            "mean_score_by_domain": {d: sum(v) / len(v) for d, v in sorted(domains.items())},
        }
    return out
    # END SOLUTION


def limit_effect(rows: list[dict]) -> dict:
    """Per model, task by task: did the score go up, down or stay from the lowest step limit to
    the highest? Only tasks scored at both."""
    by = defaultdict(dict)
    for r in rows:
        if r.get("scored"):
            by[r["model"]].setdefault(r["task"], {})[r["max_steps"]] = r["score"]
    out = {}
    for model, tasks in sorted(by.items()):
        limits = sorted({lim for s in tasks.values() for lim in s})
        if len(limits) < 2:
            continue
        lo, hi = limits[0], limits[-1]
        both = {t: s for t, s in tasks.items() if lo in s and hi in s}
        out[model] = {
            "from": lo,
            "to": hi,
            "tasks": len(both),
            "up": sorted(t for t, s in both.items() if s[hi] > s[lo]),
            "down": sorted(t for t, s in both.items() if s[hi] < s[lo]),
            "same": sum(s[hi] == s[lo] for s in both.values()),
        }
    return out


def gaps(rows: list[dict]) -> dict:
    """At each step limit, the API model's mean score minus the open model's, on the tasks both
    were scored on."""
    scores = defaultdict(dict)
    for r in rows:
        if r.get("scored"):
            scores[(r["model"], r["max_steps"])][r["task"]] = r["score"]
    out = {}
    for (model, limit), s in sorted(scores.items()):
        if model == OPEN or (OPEN, limit) not in scores:
            continue
        o = scores[(OPEN, limit)]
        common = sorted(set(s) & set(o))
        if common:
            out[f"{model} - {OPEN} @ {limit}"] = {
                "tasks": len(common),
                "api_mean": sum(s[t] for t in common) / len(common),
                "open_mean": sum(o[t] for t in common) / len(common),
                "gap": sum(s[t] - o[t] for t in common) / len(common),
            }
    return out


def report() -> dict:
    rows = tier1.load_units(UNITS)
    if not rows:
        raise SystemExit(f"no runs in {UNITS}; run step 11 first")
    out = {
        "osworld_commit": tier1.OSWORLD_COMMIT,
        "tasks": len(tier1.OSWORLD_SMALL_TASKS if tier1.SMALL else tier1.OSWORLD_TASKS),
        "step_limits": list(tier1.STEP_LIMITS),
        "summary": summarise(rows),
        "step_limit_effect": limit_effect(rows),
        "gap": gaps(rows),
        "not_scored": [
            f"{r['model']} @ {r['max_steps']} {r['domain']} {r['task']}: {r['error']}"
            for r in rows
            if not r.get("scored")
        ],
    }
    write_result(OUT / "step11_osworld.json", out)
    print(f"{'model @ step limit':44} {'runs':>4} {'mean score':>10} {'ended':>5} {'at limit':>8}")
    for key, s in out["summary"].items():
        print(
            f"{key:44} {s['runs']:4d} {s['mean_score']:10.3f} {s['runs_ended_by_agent']:5d} "
            f"{s['runs_at_step_limit']:8d}"
        )
    for key, g in out["gap"].items():
        print(f"{key}: {g['gap']:+.3f} over {g['tasks']} tasks")
    if out["not_scored"]:
        print(f"{len(out['not_scored'])} runs not scored (environment errors); rerun to retry")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup")
    s = sub.add_parser("serve")
    s.add_argument("--lanes", type=int, default=2)
    s.add_argument("--port", type=int, default=tier1.ENV_PORT)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True, help=f"'{OPEN}' or a LiteLLM model id")
    r.add_argument("--lanes", type=int, default=1 if tier1.SMALL else 2)
    r.add_argument("--env-port", type=int, default=tier1.ENV_PORT)
    r.add_argument("--start-envs", action="store_true", help="start the desktops here")
    r.add_argument("--server-url", default=None, help="a running vLLM server's /v1 URL")
    r.add_argument("--yes", action="store_true", help="make the API calls")
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "setup":
        setup()
    elif a.cmd == "serve":
        serve_envs(a.lanes, a.port)
    elif a.cmd == "run":
        run(a)
        report()
    else:
        report()


if __name__ == "__main__":
    main()
