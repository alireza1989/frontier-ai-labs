"""Step 8's helpers: run DreamerV3 on Crafter, and read the imagined rollouts it reports.

These run in the `tier1-dreamer/` environment (JAX). DreamerV3 is not a pip package:
`fetch_code` downloads danijar/dreamerv3 at a pinned commit into vendor/ (which git
ignores), and `dreamer_train.py` starts its own training script, dreamerv3/main.py.

What DreamerV3 already does, and this step reads: every `run.report_every` seconds (300 by
default) its training loop calls `Agent.report` (dreamerv3/agent.py), which takes 6 replay
sequences of `report_length` frames (32), lets the world model watch the first half,
then imagines the second half from the real actions alone, decodes both halves, and logs
one video, "report/openloop/image": for each of the 6 sequences a column with the real
frames on top, the decoded frames in the middle and the error below (a 2-pixel border:
green while watching, red while imagining), plus 10 black frames at the end. DreamerV3
writes it as an H.264 MP4 under scope/, which loses detail. `NpzVideoOutput` is an extra
logger output that saves the same array losslessly as .npz, so the errors below are
measured on the exact pixels.

Everything except `run_training` and `fetch_code` needs only numpy, so the CPU tests can
check the parsing and the error measures on a grid built the same way.
"""

from __future__ import annotations

import json
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
DREAMER_COMMIT = "e01491fad6434b2245a3b8ca201dd7faedcc458c"  # main on 3 October 2026
DREAMER_URL = f"https://github.com/danijar/dreamerv3/archive/{DREAMER_COMMIT}.tar.gz"
DREAMER_DIR = LAB / "vendor" / f"dreamerv3-{DREAMER_COMMIT}"
# The DreamerV3 README's Crafter command, without its --logdir (see train_command).
README_FLAGS = ["--configs", "crafter", "--run.train_ratio", "32"]
OPENLOOP_KEY = "report/openloop/image"
PAD, BLANK = 2, 10  # border pixels around each panel; black frames at the end


def fetch_code() -> Path:
    """DreamerV3's code at DREAMER_COMMIT, downloaded once into vendor/."""
    if (DREAMER_DIR / "dreamerv3" / "main.py").exists():
        return DREAMER_DIR
    print(f"Downloading DreamerV3 {DREAMER_COMMIT[:7]} into {DREAMER_DIR.relative_to(LAB)}")
    DREAMER_DIR.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "dreamerv3.tar.gz"
        urllib.request.urlretrieve(DREAMER_URL, archive)
        with tarfile.open(archive) as tar:
            tar.extractall(DREAMER_DIR.parent, filter="data")  # unpacks dreamerv3-<commit>/
    return DREAMER_DIR


def make_openloop_grid(true: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """The video Agent.report logs, built with numpy from true and predicted frames.

    `true` and `pred` are (B, T, H, W, C) uint8; the first T // 2 frames of `pred` are
    reconstructions, the rest imagined. This repeats the layout code in Agent.report
    (agent.py at DREAMER_COMMIT) so the tests can check `split_openloop` against it.
    """
    b, t = true.shape[:2]
    error = ((pred.astype(np.int32) - true.astype(np.int32) + 255) / 2).astype(np.uint8)
    video = np.concatenate([true, pred, error], axis=2)
    video = np.pad(video, [(0, 0), (0, 0), (PAD, PAD), (PAD, PAD), (0, 0)])
    mask = np.zeros(video.shape, bool)
    mask[:, :, PAD:-PAD, PAD:-PAD, :] = True
    border = np.full((t, 3), [0, 255, 0], np.uint8)
    border[t // 2 :] = [255, 0, 0]
    video = np.where(mask, video, border[None, :, None, None, :])
    video = np.concatenate([video, 0 * video[:, :BLANK]], axis=1)
    _, tt, h, w, c = video.shape
    return video.transpose(1, 2, 0, 3, 4).reshape(tt, h, b * w, c)


def split_openloop(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The real and the decoded frames, each (B, T, H, W, 3), from one report video.

    The video is (T + 10, 3 H + 4, B (W + 4), 3): B columns, each holding the real, the
    decoded and the error panel stacked, inside a 2-pixel border, and 10 black frames at
    the end (only T of them if T is shorter than 10, since report() takes them as the
    first 10 frames of the video). The frames are square (H = W), which is how DreamerV3
    sizes Crafter (64 x 64).
    """
    # BEGIN SOLUTION
    total = grid.shape[0]
    t = total - BLANK if total >= 2 * BLANK else total // 2
    frames = grid[:t]
    t, height, width = frames.shape[:3]
    h = (height - 2 * PAD) // 3
    w = h
    b = width // (w + 2 * PAD)
    cols = frames.reshape(t, height, b, w + 2 * PAD, -1).transpose(2, 0, 1, 3, 4)
    inner = cols[:, :, PAD : PAD + 3 * h, PAD : PAD + w]
    return inner[:, :, :h], inner[:, :, h : 2 * h]
    # END SOLUTION


def horizon_errors(true: np.ndarray, pred: np.ndarray) -> dict:
    """Mean squared error per frame position, pixel values scaled to 0..1.

    `true` and `pred` are (B, T, H, W, C). The model watched the first T // 2 frames
    (its frames there are reconstructions) and imagined the rest. Returns:

    - watched: the error of each watched frame (T // 2 values),
    - imagined: the error h frames into the imagined part, h = 1 .. T - T // 2,
    - copy_last: the same for a guess that ignores the actions and the world: the last
      watched real frame, repeated. An imagination that is no better than this has learned
      nothing about what happens next.
    """
    # BEGIN SOLUTION
    t = true.shape[1]
    ctx = t // 2
    x, y = true.astype(np.float64) / 255.0, pred.astype(np.float64) / 255.0
    per_frame = ((x - y) ** 2).mean(axis=(0, 2, 3, 4))
    copy = ((x[:, ctx:] - x[:, ctx - 1 : ctx]) ** 2).mean(axis=(0, 2, 3, 4))
    return {
        "watched": per_frame[:ctx].tolist(),
        "imagined": per_frame[ctx:].tolist(),
        "copy_last": copy.tolist(),
    }
    # END SOLUTION


class NpzVideoOutput:
    """A DreamerV3 logger output that saves each open-loop report video as an .npz file
    in <logdir>/openloop/, named by the environment step it was logged at."""

    def __init__(self, logdir):
        self.folder = Path(str(logdir)) / "openloop"
        self.folder.mkdir(parents=True, exist_ok=True)

    def __call__(self, summaries) -> None:
        for step, name, value in summaries:
            if name == OPENLOOP_KEY:
                np.savez_compressed(self.folder / f"{int(step):012d}.npz", video=np.asarray(value))


def load_reports(logdir: Path) -> list[tuple[int, np.ndarray]]:
    """Every saved report video as (environment step, video), oldest first."""
    files = sorted((Path(logdir) / "openloop").glob("*.npz"))
    return [(int(f.stem), np.load(f)["video"]) for f in files]


def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


class Budget:
    """Training time used so far, kept in a JSON file so that a restart continues it."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.used = json.loads(self.path.read_text())["seconds"] if self.path.exists() else 0.0

    def add(self, seconds: float) -> None:
        self.used += seconds
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"seconds": self.used}))

    def remaining(self, total: float) -> float:
        return max(0.0, total - self.used)


def train_command(logdir: Path, flags: list[str]) -> list[str]:
    """DreamerV3's training command with a fixed logdir (so a rerun resumes from its
    checkpoint) instead of a new timestamped one, run through dreamer_train.py."""
    module = f"{__package__}.dreamer_train"
    return [sys.executable, "-m", module, "--logdir", str(logdir), *flags]


def run_training(logdir: Path, hours: float, flags: list[str], poll: float = 30.0) -> dict:
    """Train until `hours` of training time have been used in all runs together.

    DreamerV3 saves a checkpoint every 15 minutes (run.save_every) and loads the latest
    one when started again with the same logdir, so a run stopped by the time limit, by
    Ctrl-C or by a spot machine being taken back loses at most 15 minutes. At the limit,
    the training process gets SIGINT, then SIGTERM after 2 minutes, then SIGKILL.
    """
    budget = Budget(Path(logdir) / "flab_time.json")
    left = budget.remaining(hours * 3600)
    if left <= 0:
        return {"seconds_this_run": 0.0, "seconds_total": budget.used, "stopped_by": "budget"}
    cmd = train_command(logdir, flags)
    print("Running:", " ".join(cmd))
    proc = subprocess.Popen(cmd, cwd=LAB)
    start = last = time.monotonic()
    stopped_by = "exit"
    try:
        while proc.poll() is None:
            time.sleep(min(poll, max(1.0, left - (time.monotonic() - start))))
            now = time.monotonic()
            budget.add(now - last)
            last = now
            if budget.remaining(hours * 3600) <= 0 and proc.poll() is None:
                stopped_by = "time limit"
                for sig, wait in ((signal.SIGINT, 120), (signal.SIGTERM, 30)):
                    proc.send_signal(sig)
                    try:
                        proc.wait(wait)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                else:
                    proc.kill()
                    proc.wait()
    finally:
        budget.add(time.monotonic() - last)
    if stopped_by == "exit" and proc.returncode != 0:
        raise SystemExit(f"DreamerV3 stopped with exit code {proc.returncode}")
    return {
        "seconds_this_run": time.monotonic() - start,
        "seconds_total": budget.used,
        "stopped_by": stopped_by,
    }
