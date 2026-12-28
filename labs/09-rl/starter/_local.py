# Same as solution/_local.py: nothing to write in this file.
"""Start `mlx_lm server` for Qwen3-1.7B 4-bit (same pinned model as lab 06)."""

from __future__ import annotations

import contextlib
import subprocess
import sys
import time
import urllib.request

REPO = "mlx-community/Qwen3-1.7B-4bit"
REVISION = "3b1b1768f8f8cf8351c712464f906e86c2b8269e"
PORT = 8089


@contextlib.contextmanager
def _serve():
    from huggingface_hub import snapshot_download

    path = snapshot_download(REPO, revision=REVISION)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "mlx_lm",
            "server",
            "--model",
            path,
            "--port",
            str(PORT),
            "--chat-template-args",
            '{"enable_thinking": false}',
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2)
                break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("the local server did not start")
        yield path
    finally:
        proc.terminate()
        proc.wait(timeout=20)


def server():
    return _serve()
