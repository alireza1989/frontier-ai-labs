# Same as solution/osworld_server.py: nothing to write in this file.
"""Step 11's environment server: OSWorld desktops behind a small HTTP API.

This runs on the GPU machine, in OSWorld's own environment (its uv.lock at the pinned commit,
installed by `./run.sh step11 setup` into outputs/osworld/.venv), because OSWorld pins packages
the lab's environment does not have. It uses only the standard library and OSWorld's
`DesktopEnv`, so the agent can run anywhere that reaches the port: on the same machine for the
open model, and on a laptop through an ssh tunnel for the API model, whose calls must not be made
from the rented machine.

    python -m solution.osworld_server --lanes 2 --port 8200   lanes on ports 8200 and 8201

Each lane is its own process with one desktop (one QEMU guest in Docker), and serves one request
at a time:

    GET  /health                          {"lane": i}
    POST /reset    {"domain", "task_id"}  restore the guest, run the task's setup, wait 60 s
                                          -> {"instruction", "screenshot"}
    POST /step     {"code"} or {"special": "DONE" | "FAIL"}
                                          run pyautogui code in the guest, wait 2 s
                                          -> {"screenshot", "done"}
    POST /evaluate                        wait 20 s, run the task's checker -> {"score"}

The waits are those of OSWorld's own runner (lib_run_single.py) and DesktopEnv.step's default
pause. Screenshots are base64 PNGs. DesktopEnv's arguments are read in desktop_env/desktop_env.py
at the pinned commit (https://github.com/xlang-ai/OSWorld/blob/d8fa07996d58e6d0b88932502716d91b6feb3f6a/desktop_env/desktop_env.py).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import signal
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from . import tier1

LAB = Path(__file__).resolve().parents[1]
OSWORLD = (LAB / tier1.OSWORLD_DIR).resolve()


def task_config(domain: str, task_id: str) -> dict:
    path = OSWORLD / "evaluation_examples" / "examples" / domain / f"{task_id}.json"
    return json.loads(path.read_text())


def image_id() -> str:
    """The local id of the pinned QEMU container image (setup pulled it), so OSWorld uses that
    image and never pulls whatever `happysixd/osworld-docker` points to that day."""
    out = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", tier1.DOCKER_IMAGE],
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


def longer_docker_timeout(seconds: int = tier1.DOCKER_TIMEOUT) -> None:
    """Make OSWorld's Docker client wait `seconds` for the daemon instead of docker-py's 60.

    OSWorld's DockerProvider makes its client with a bare `docker.from_env()`
    (desktop_env/providers/docker/provider.py, line 78, at the pinned commit:
    https://github.com/xlang-ai/OSWorld/blob/d8fa07996d58e6d0b88932502716d91b6feb3f6a/desktop_env/providers/docker/provider.py#L78),
    and docker-py reads no timeout from the environment; `from_env(timeout=...)` is its
    supported argument (docker/client.py, docker 7.1.0:
    https://github.com/docker/docker-py/blob/7.1.0/docker/client.py). The provider looks
    `docker.from_env` up when it makes the client, so replacing it here, before DesktopEnv is
    created, changes OSWorld's client without editing OSWorld's files.
    """
    import docker  # OSWorld's environment only

    if getattr(docker.from_env, "flab_timeout", None) == seconds:
        return

    def from_env(**kwargs):
        kwargs.setdefault("timeout", seconds)
        return docker.DockerClient.from_env(**kwargs)

    from_env.flab_timeout = seconds
    docker.from_env = from_env


def make_env(lane: int):
    from desktop_env.desktop_env import DesktopEnv  # OSWorld's environment only

    longer_docker_timeout()

    return DesktopEnv(
        provider_name="docker",
        path_to_vm=str((LAB / tier1.GUEST_DISK).resolve()),
        action_space="pyautogui",
        screen_size=tier1.SCREEN,
        headless=True,
        os_type="Ubuntu",
        require_a11y_tree=False,
        cache_dir=f"cache/lane{lane}",  # task files; one folder per lane, so lanes never share
    )


def exit_now(*_) -> None:
    """On SIGTERM: leave serve_forever, so the `finally` below removes the container."""
    raise SystemExit(0)


def make_handler(env, lane: int, load_task=None):
    """The request handler for one lane's desktop `env` (a DesktopEnv, or a stand-in in the
    tests). `load_task(domain, task_id)` reads a task's JSON; task_config by default."""
    load_task = load_task or task_config

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, {"lane": lane})
            else:
                self.reply(404, {"error": "not found"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
            try:
                self.reply(200, self.route(body))
            except Exception as err:  # the client records it as an environment error
                self.reply(500, {"error": f"{type(err).__name__}: {err}"[:500]})

        def route(self, body: dict) -> dict:
            if self.path == "/reset":
                cfg = load_task(body["domain"], body["task_id"])
                env.reset(task_config=cfg)
                time.sleep(tier1.SETTLE_AFTER_RESET)
                obs = env._get_obs()
                shot = base64.b64encode(obs["screenshot"]).decode()
                return {"instruction": cfg["instruction"], "screenshot": shot}
            if self.path == "/step":
                action = body.get("special") or body["code"]
                obs, _, done, _ = env.step(action, tier1.PAUSE_AFTER_ACTION)
                return {"screenshot": base64.b64encode(obs["screenshot"]).decode(), "done": done}
            if self.path == "/evaluate":
                time.sleep(tier1.SETTLE_BEFORE_EVAL)
                return {"score": float(env.evaluate())}
            raise ValueError(f"unknown path {self.path}")

        def log_message(self, fmt, *args):  # one short line per request
            print(f"lane {lane}: {fmt % args}", flush=True)

    return Handler


def serve_lane(lane: int, port: int) -> None:
    os.chdir(OSWORLD)  # OSWorld finds its task files and cache relative to here
    sys.path.insert(0, str(OSWORLD))
    os.environ.setdefault("OSWORLD_DOCKER_LOCAL_IMAGE", image_id())
    os.environ.setdefault("OSWORLD_DOCKER_READY_TIMEOUT", str(tier1.GUEST_READY_TIMEOUT))
    t0 = time.time()
    env = make_env(lane)
    print(f"lane {lane}: first guest ready after {time.time() - t0:.0f} s", flush=True)
    server = HTTPServer(("127.0.0.1", port), make_handler(env, lane))
    signal.signal(signal.SIGTERM, exit_now)
    print(f"lane {lane} serving on 127.0.0.1:{port}", flush=True)
    try:
        server.serve_forever()
    finally:
        env.close()  # removes the lane's container


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=1)
    ap.add_argument("--port", type=int, default=tier1.ENV_PORT)
    ap.add_argument("--lane", type=int, default=None, help="serve this one lane (internal)")
    a = ap.parse_args()
    if a.lane is not None:
        serve_lane(a.lane, a.port + a.lane)
        return
    children = [
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "solution.osworld_server",
                "--lane",
                str(i),
                "--port",
                str(a.port),
            ]
        )
        for i in range(a.lanes)
    ]

    def stop(*_):
        for c in children:
            c.terminate()
        for c in children:
            c.wait()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    for c in children:
        c.wait()


if __name__ == "__main__":
    main()
