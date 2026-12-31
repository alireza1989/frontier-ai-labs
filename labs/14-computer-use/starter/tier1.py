# Same as solution/tier1.py: nothing to write in this file.
"""What Tier 1 (steps 10 and 11) shares: the pinned model, OSWorld and its guest disk, the step
limits, and the per-run result files.

The open model is GUI-Owl-1.5-8B-Instruct, one of the two the brief names (GUI-Owl-1.5), in its
8B size. Its bf16 weights are 17.5 GB, so it fits one A100 40 GB with room for long multi-image
prompts. The brief's other choice, OpenCUA-32B, has 67 GB of weights and needs an 80 GB GPU
(see NOTES.md for why I did not pick it).

Every run is one small file under results/step10/ or results/step11/, written as soon as the run
ends, and a rerun skips the runs whose file is there, so a spot machine that Google took back
loses at most the runs in progress. The files are gzipped JSON (`gzip -n`, no name or time in
the header), since each holds the model's reply at every step.
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

SMALL = os.environ.get("FLAB_SMALL") == "1"  # the short smoke run before the real one

# The open model, pinned to a commit of its Hugging Face repo. Public, not gated (checked with
# the Hub API on 31 December 2026: "gated": false).
MODEL_REPO = "mPLUG/GUI-Owl-1.5-8B-Instruct"
MODEL_REVISION = "06d5faecff74840bab2be2425e9c42667a5d04fc"
SERVED_NAME = "gui-owl"
# Sampling: the values in the model's generation_config.json at that commit. vLLM is started
# with --generation-config vllm, so only what each request sends applies.
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 40}
MAX_TOKENS = 1024  # one step's reply: a one-line "Action:" and a tool call
# The model card's vLLM command allows up to 3,072,000 pixels and 5 images a prompt; a full HD
# OSWorld screenshot (2,073,600 pixels) is then not shrunk.
MAX_MODEL_LEN = 16384 if SMALL else 32768
IMAGES_PER_PROMPT = 5
MAX_PIXELS = 3_072_000
HISTORY_IMAGES = 4  # the cookbook's history_n: the last 4 screenshots and replies are resent

# Step 10: the same 15 tasks and step limit as the API pixel agent in step 3.
STEP10_REPEATS = 1 if SMALL else 3
# agents._Loop's default, which step 3 used. The smoke run keeps it: with 4 steps (the first
# smoke run on 31 December 2026) no task can pass, so the smoke run said nothing about the model.
STEP10_MAX_STEPS = 20
STEP10_SMALL_TASKS = 2

# Step 11: OSWorld-Verified, pinned to a commit of its repo, its Ubuntu guest disk and the QEMU
# container that runs it.
OSWORLD_REPO = "https://github.com/xlang-ai/OSWorld"
OSWORLD_COMMIT = "d8fa07996d58e6d0b88932502716d91b6feb3f6a"  # main on 27 December 2026
OSWORLD_DIR = Path("outputs") / "osworld"  # the clone; run.sh changes into the lab folder first
GUEST_DISK_URL = (
    "https://huggingface.co/datasets/xlangai/ubuntu_osworld/resolve/"
    "a5d9c3eaae98eebf6e3a0beb84e7e47cf72ae133/Ubuntu.qcow2.zip"
)
GUEST_DISK_SHA256 = "b795b6cd4c69b252c1b4f10150a347795555032501b60fd031751ed09b896712"
GUEST_DISK_BYTES = 12_273_896_463
GUEST_DISK = OSWORLD_DIR / "docker_vm_data" / "Ubuntu.qcow2"  # unzipped once by step 11's setup
# The unzipped disk's size, from the zip's central directory (its ZIP64 extra field). Setup checks
# it every time: on 31 December 2026 the VM was stopped while the freshly unzipped disk was still
# being written back, and it came back 2.9 GB short, so the guest's kernel panicked at boot.
GUEST_DISK_UNZIPPED_BYTES = 24_460_197_888
DOCKER_IMAGE = (
    "happysixd/osworld-docker@sha256:"
    "0e6497a9295647cf05bf2b2af522fdd79bdeba2737595259cab310a3bcf6baa9"
)
SCREEN = (1920, 1080)  # OSWorld's default screen
STEP_LIMITS = (10,) if SMALL else (15, 50)  # OSWorld's leaderboard reports 15, 50 and 100
SETTLE_AFTER_RESET = 60  # seconds, as OSWorld's lib_run_single.py waits after a reset
SETTLE_BEFORE_EVAL = 20  # seconds, the same file's wait before env.evaluate()
PAUSE_AFTER_ACTION = 2.0  # seconds, DesktopEnv.step's default pause
# docker-py's default timeout for a call to the Docker daemon is 60 s (DEFAULT_TIMEOUT_SECONDS in
# docker/constants.py, docker 7.1.0, the version OSWorld's uv.lock pins). The first container
# create on the A100 VM took longer than that and killed the environment server, so the server
# gives OSWorld's Docker client 10 minutes (osworld_server.longer_docker_timeout).
DOCKER_TIMEOUT = 600
# OSWorld waits this long for a new guest to return a screenshot (OSWORLD_DOCKER_READY_TIMEOUT,
# 300 s by default in desktop_env/providers/docker/provider.py).
GUEST_READY_TIMEOUT = 900
ENV_PORT = 8200  # the first lane's environment server; lane i listens on ENV_PORT + i
API_SCREEN = (1280, 720)  # what the API model sees (see open_agent.ToolPolicy)


def unit_path(path: Path) -> Path:
    """A run's result file is gzipped JSON."""
    return path.with_name(path.name + ".json.gz")


def write_unit(path: Path, row: dict) -> Path:
    """Save one run with the environment it ran in. `path` has no suffix."""
    from flab.results import env_info  # here, so osworld_server.py can import this file

    out = unit_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"result": row, "environment": env_info()}, indent=1, default=str)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(gzip.compress(text.encode(), mtime=0))
    tmp.replace(out)  # a run stopped mid-write leaves no half file behind
    return out


def read_unit(path: Path) -> dict:
    return json.loads(gzip.decompress(path.read_bytes()))


def load_units(folder: Path) -> list[dict]:
    """The `result` of every run file under `folder`, in file name order."""
    return [read_unit(p)["result"] for p in sorted(folder.rglob("*.json.gz"))]


def slug(model: str) -> str:
    """A model id as a folder name: anthropic/claude-x -> anthropic-claude-x."""
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in model)


# Step 11's 30 OSWorld-Verified tasks: 3 from each of its 10 Ubuntu domains. I picked them once,
# at OSWORLD_COMMIT, from evaluation_examples/test_nogdrive.json (the tasks that need no Google
# Drive account), leaving out the tasks in test_infeasible.json and any whose evaluator is
# "infeasible" (those want the agent to say the task cannot be done), with
# random.Random(14).sample(sorted(ids), 3) for each domain in alphabetical order. The selection
# code is not kept, since its inputs are not in this repo; `./run.sh step11 setup` checks that
# each file exists at the pinned commit and is not an infeasible task.
OSWORLD_TASKS = [
    ("chrome", "2888b4e6-5b47-4b57-8bf5-c73827890774"),
    ("chrome", "f5d96daf-83a8-4c86-9686-bada31fc66ab"),
    ("chrome", "fc6d8143-9452-4171-9459-7f515143419a"),
    ("gimp", "734d6579-c07d-47a8-9ae2-13339795476b"),
    ("gimp", "7a4deb26-d57d-4ea9-9a73-630f66a7b568"),
    ("gimp", "f723c744-e62c-4ae6-98d1-750d3cd7d79d"),
    ("libreoffice_calc", "0a2e43bf-b26c-4631-a966-af9dfa12c9e5"),
    ("libreoffice_calc", "26a8440e-c166-4c50-aef4-bfb77314b46b"),
    ("libreoffice_calc", "347ef137-7eeb-4c80-a3bb-0951f26a8aff"),
    ("libreoffice_impress", "5d901039-a89c-4bfb-967b-bf66f4df075e"),
    ("libreoffice_impress", "9ec204e4-f0a3-42f8-8458-b772a6797cab"),
    ("libreoffice_impress", "e4ef0baf-4b52-4590-a47e-d4d464cca2d7"),
    ("libreoffice_writer", "8472fece-c7dd-4241-8d65-9b3cd1a0b568"),
    ("libreoffice_writer", "936321ce-5236-426a-9a20-e0e3c5dc536f"),
    ("libreoffice_writer", "f178a4a9-d090-4b56-bc4c-4b72a61a035d"),
    ("multi_apps", "2fe4b718-3bd7-46ec-bdce-b184f5653624"),
    ("multi_apps", "5990457f-2adb-467b-a4af-5c857c92d762"),
    ("multi_apps", "873cafdd-a581-47f6-8b33-b9696ddb7b05"),
    ("os", "5812b315-e7bd-4265-b51f-863c02174c28"),
    ("os", "5ea617a3-0e86-4ba6-aab2-dac9aa2e8d57"),
    ("os", "6f56bf42-85b8-4fbb-8e06-6c44960184ba"),
    ("thunderbird", "3f49d2cc-f400-4e7d-90cc-9b18e401cc31"),
    ("thunderbird", "5203d847-2572-4150-912a-03f062254390"),
    ("thunderbird", "dd84e895-72fd-4023-a336-97689ded257c"),
    ("vlc", "bba3381f-b5eb-4439-bd9e-80c22218d5a7"),
    ("vlc", "efcf0d81-0835-4880-b2fd-d866e8bc2294"),
    ("vlc", "f3977615-2b45-4ac5-8bba-80c17dbe2a37"),
    ("vs_code", "53ad5833-3455-407b-bbc6-45b4c79ab8fb"),
    ("vs_code", "57242fad-77ca-454f-b71b-f187181a9f23"),
    ("vs_code", "ea98c5d7-3cf9-4f9b-8ad3-366b58e0fcae"),
]
# The smoke run uses one short file task that needs no network.
OSWORLD_SMALL_TASKS = [("os", "6f56bf42-85b8-4fbb-8e06-6c44960184ba")]
