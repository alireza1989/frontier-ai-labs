# Same as solution/step2.py: nothing to write in this file.
"""Step 2: run picotron on the CPU under DP, TP and PP, and record where each communicates.

Run with ./run.sh step2. It:

1. downloads picotron at a pinned commit into vendor/ (it is not on PyPI, and its own
   requirements can't be installed on a Mac; see NOTES.md),
2. downloads the SmolLM-360M-Instruct files picotron reads (config, tokenizer and the
   checkpoint it takes tensor shapes from) at a pinned revision,
3. builds one config per layout with picotron's create_config.py --use_cpu, as
   picotron's README does, and trains a few steps with torchrun and the gloo backend,
4. records every torch.distributed call each rank makes (solution/picotron_launch.py)
   and prints, for one training step, which collective runs where in picotron's code.

picotron loads the checkpoint and then initialises every weight again at random
(init_model_with_materialized_weights in picotron/checkpoint.py), so these runs train
from scratch.
Writes step2_communication.json. The annotated reading notes are in picotron_notes.md.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from flab import results_dir, write_result

from . import data

# results/ for a full run of the solution, outputs/ (gitignored) otherwise.
OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"

LAB = Path(__file__).resolve().parents[1]
PICOTRON_COMMIT = "59714b1bf25541dbeb6f5a721ed15f6d0768e786"
PICOTRON_URL = f"https://github.com/huggingface/picotron/archive/{PICOTRON_COMMIT}.tar.gz"
PICOTRON_DIR = LAB / "vendor" / f"picotron-{PICOTRON_COMMIT}"
MODEL = "HuggingFaceTB/SmolLM-360M-Instruct"  # the default in picotron's config template
MODEL_REVISION = "f208704b329bb362d3df06b0da251075b17ab7b0"
MODEL_FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
]
RUNS_DIR = LAB / "outputs" / ("step2-runs-small" if SMALL else "step2-runs")

# The model shape picotron's README uses on the CPU, made smaller to fit 8 processes in
# 16 GB: 4 layers instead of 5, and the 360M model instead of the 1.7B one. 16 query
# and 4 key-value heads (picotron's template values) split evenly over TP=2.
SHAPE = {
    "num_hidden_layers": 2 if SMALL else 4,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "grad_acc_steps": 2,
    "mbs": 2 if SMALL else 4,
    "seq_len": 64 if SMALL else 128,
}
STEPS = 2 if SMALL else 3  # training steps per run
TRACED_STEP = 2  # step 1 also does one-off work, so step 2 shows the steady state
NUM_SAMPLES = 200 if SMALL else 1000  # stories picotron tokenizes
TIMEOUT_S = 30 * 60  # per layout; the 8-process run is the slowest
ATTEMPTS = 2  # a layout is run again only if gloo's transport aborts (GLOO_UV_ERROR)
GLOO_UV_ERROR = "Unexpected opcode"
LAYOUTS = {
    "DP=2": {"dp": 2},
    "TP=2": {"tp": 2},
    "PP=2": {"pp": 2},
    "DP=2 TP=2 PP=2": {"dp": 2, "tp": 2, "pp": 2},
}
if SMALL:
    del LAYOUTS["DP=2 TP=2 PP=2"]  # 8 processes; the full run does it


def fetch_picotron() -> Path:
    """picotron's source at PICOTRON_COMMIT, downloaded once into vendor/."""
    if (PICOTRON_DIR / "train.py").exists():
        return PICOTRON_DIR
    print(f"Downloading picotron {PICOTRON_COMMIT[:7]} into {PICOTRON_DIR.relative_to(LAB)}")
    PICOTRON_DIR.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "picotron.tar.gz"
        urllib.request.urlretrieve(PICOTRON_URL, archive)
        with tarfile.open(archive) as tar:
            tar.extractall(PICOTRON_DIR.parent, filter="data")  # unpacks picotron-<commit>/
    return PICOTRON_DIR


def fetch_model() -> Path:
    """The model files, in the Hugging Face cache. Returns the folder that holds them."""
    return Path(snapshot_download(MODEL, revision=MODEL_REVISION, allow_patterns=MODEL_FILES))


def fetch_dataset() -> Path:
    """A folder picotron's load_dataset() reads as a dataset with one "train" split.

    It holds a link to TinyStories' validation file (10 MB, about 22,000 stories), the
    smallest file, named train.parquet. picotron only tokenizes NUM_SAMPLES stories.
    """
    src = hf_hub_download(data.REPO, data.VAL_FILE, repo_type="dataset", revision=data.REVISION)
    folder = RUNS_DIR / "tinystories"
    folder.mkdir(parents=True, exist_ok=True)
    link = folder / "train.parquet"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(src)
    return folder


def make_config(name: str, layout: dict, model_dir: Path, dataset_dir: Path) -> Path:
    """Run picotron's create_config.py --use_cpu, then shorten the run."""
    exp = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()
    cmd = [
        sys.executable,
        "create_config.py",
        "--out_dir",
        str(RUNS_DIR),
        "--exp_name",
        exp,
        "--model_name",
        str(model_dir),
        "--use_cpu",
        "--pp_engine",
        "1f1b",
    ]
    for key, value in {**SHAPE, **layout}.items():
        cmd += [f"--{key}", str(value)]
    subprocess.run(cmd, cwd=PICOTRON_DIR, check=True, capture_output=True, text=True, env=hf_env())
    path = RUNS_DIR / exp / "config.json"
    config = json.loads(path.read_text())
    config["training"]["total_train_steps"] = STEPS
    config["training"]["num_samples"] = NUM_SAMPLES
    config["dataset"]["name"] = str(dataset_dir)
    config["dataset"]["split"] = "train"
    path.write_text(json.dumps(config, indent=4))
    return path


def hf_env() -> dict:
    """Run picotron offline: everything it reads is downloaded beforehand.

    picotron's train.py refuses to start without HF_TOKEN set, even for public models.
    With the Hub offline no request is made, so a placeholder satisfies the check and
    no token is needed.
    """
    env = dict(os.environ)
    env.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    env.setdefault("HF_TOKEN", "not-used-offline")
    return env


def run_layout(name: str, layout: dict, config: Path, model_dir: Path) -> dict:
    run_dir = config.parent
    # picotron loads the checkpoint from ./hf_model_safetensors/model.safetensors.
    link = run_dir / "hf_model_safetensors"
    if not link.exists():
        link.symlink_to(model_dir)
    trace_dir = run_dir / "trace"
    procs = layout.get("dp", 1) * layout.get("tp", 1) * layout.get("pp", 1)
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={procs}",
        # Every process is on this machine. Without this, torchrun reaches its own
        # rendezvous store through the machine's hostname, which on my Mac doesn't
        # resolve, so it retried until I stopped it.
        "--local-addr=127.0.0.1",
        "-m",
        f"{__package__}.picotron_launch",
        "--picotron",
        str(PICOTRON_DIR),
        "--config",
        str(config),
        "--trace",
        str(trace_dir),
    ]
    env = hf_env()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(LAB), env.get("PYTHONPATH")]))
    # All processes are on this machine, so gloo talks over the loopback interface.
    # Without this it looks up the machine's hostname to choose one, which on my Mac
    # fails, sometimes only after a long wait.
    env.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    print(f"\n== {name}: {procs} processes")
    failed_attempts = []
    for attempt in range(1, ATTEMPTS + 1):
        shutil.rmtree(trace_dir, ignore_errors=True)  # no records left from a failed attempt
        start = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd, cwd=run_dir, env=env, capture_output=True, text=True, timeout=TIMEOUT_S
            )
        except subprocess.TimeoutExpired as e:
            (run_dir / "log.txt").write_text(f"{e.stdout or ''}{e.stderr or ''}")
            raise RuntimeError(f"{name} took over {TIMEOUT_S} s; see {run_dir}/log.txt") from e
        seconds = time.perf_counter() - start
        log = proc.stdout + proc.stderr
        (run_dir / "log.txt").write_text(log)
        if proc.returncode == 0:
            break
        errors = sorted({line.strip() for line in log.splitlines() if GLOO_UV_ERROR in line})
        if errors and attempt < ATTEMPTS:
            # gloo's libuv transport, the only one torch has on macOS, now and then
            # reads a message it can't parse and aborts. Nothing in picotron changes
            # between attempts, so the run is tried again; the result file says so.
            print(f"   attempt {attempt} failed inside gloo ({errors[0]}); trying again")
            (run_dir / f"log_attempt{attempt}.txt").write_text(log)
            failed_attempts.append({"attempt": attempt, "errors": errors})
            continue
        print(log[-3000:])
        raise RuntimeError(f"{name} failed with exit code {proc.returncode}; see {run_dir}/log.txt")
    losses = [float(x) for x in re.findall(r"Step: \s*\d+\s*\| Loss: ([0-9.]+)", log)]
    ranks = [json.loads(p.read_text()) for p in sorted(trace_dir.glob("rank*.json"))]
    return {
        "processes": procs,
        "seconds": seconds,
        "losses": losses,
        "ranks": ranks,
        "failed_attempts": failed_attempts,
    }


def summarize(rank: dict, step: int) -> list[dict]:
    """One row per distinct call in `step`: phase, op, where it's called, shapes and count.

    Rows are grouped by phase (forward, backward, between, optimizer) and, within a
    phase, kept in the order their first call happened.
    """
    rows = Counter()  # keeps keys in the order they first appear
    sizes = {}
    for r in rank["records"]:
        if r["step"] != step or r["op"] in ("barrier", "broadcast_object_list"):
            continue
        if r["op"] == "batch_isend_irecv":
            parts = [f"{o['op']} {tuple(o['shape'])} peer {o['peer']}" for o in r["ops"]]
            what, size = "; ".join(parts), sum(o["bytes"] for o in r["ops"])
        else:
            what, size = f"{tuple(r['shape'])} group of {r['group_size']}", r["bytes"]
        key = (r["phase"], r["op"], r["site"], " < ".join(r.get("via", [])), what)
        rows[key] += 1
        sizes[key] = size
    order = {"forward": 0, "backward": 1, "between": 2, "optimizer": 3}  # sorted() is stable
    return [
        {
            "phase": k[0],
            "op": k[1],
            "site": k[2],
            "via": k[3],
            "what": k[4],
            "count": n,
            "bytes_each": sizes[k],
        }
        for k, n in sorted(rows.items(), key=lambda kv: order.get(kv[0][0], 4))
    ]


def ranks_to_show(ranks: list[dict]) -> list[dict]:
    """Rank 0, plus the first rank of the last pipeline stage when there is one."""
    shown = [r for r in ranks if r["rank"] == 0]
    last_pp = max(r["coords"]["pp"] for r in ranks)
    if last_pp > 0:
        shown += [min((r for r in ranks if r["coords"]["pp"] == last_pp), key=lambda r: r["rank"])]
    return shown


def main() -> int:
    started = time.perf_counter()
    fetch_picotron()
    model_dir = fetch_model()
    dataset_dir = fetch_dataset()
    results = {}
    for name, layout in LAYOUTS.items():
        config = make_config(name, layout, model_dir, dataset_dir)
        run = run_layout(name, layout, config, model_dir)
        tables = {}
        for rank in ranks_to_show(run["ranks"]):
            label = (
                f"rank {rank['rank']} (dp {rank['coords']['dp']}, tp {rank['coords']['tp']}, "
                f"pp {rank['coords']['pp']})"
            )
            tables[label] = summarize(rank, TRACED_STEP)
        losses = ", ".join(f"{x:.3f}" for x in run["losses"])
        print(f"   {run['seconds']:.0f} s; loss per step: {losses}")
        for label, rows in tables.items():
            print(f"   Communication in training step {TRACED_STEP}, {label}:")
            for row in rows:
                pad = " " * 34
                print(f"      {row['phase']:9} {row['op']:18} x{row['count']:<3} {row['site']}")
                if row["via"]:
                    print(f"{pad}  via {row['via']}")
                print(f"{pad}  {row['what']}, {row['bytes_each']:,} bytes each")
        results[name] = {
            "layout": layout,
            "processes": run["processes"],
            "seconds": run["seconds"],
            "losses": run["losses"],
            "failed_attempts": run["failed_attempts"],
            "traced_step": TRACED_STEP,
            "communication": tables,
            "all_records": {str(r["rank"]): r for r in run["ranks"]},
        }

    # Sanity check: training starts from random weights, so the first loss should be
    # close to ln(vocabulary size), and every run should finish its steps.
    vocab = json.loads((model_dir / "config.json").read_text())["vocab_size"]
    expected = math.log(vocab)
    finished = all(len(r["losses"]) == STEPS for r in results.values())
    near_uniform = all(
        abs(r["losses"][0] - expected) < 1.0 for r in results.values() if r["losses"]
    )
    ok = finished and near_uniform
    print(
        f"\nCheck {'passed' if ok else 'FAILED'}: every layout trained {STEPS} steps, and each "
        f"first loss is within 1 nat of ln({vocab:,}) = {expected:.2f}, as expected from "
        "random weights."
    )
    path = write_result(
        OUT / "step2_communication.json",
        {
            "step": "step2",
            "picotron_commit": PICOTRON_COMMIT,
            "model": MODEL,
            "model_revision": MODEL_REVISION,
            "shape": SHAPE,
            "steps": STEPS,
            "num_samples": NUM_SAMPLES,
            "backend": "gloo (CPU)",
            "layouts": results,
            "check_first_loss_near_ln_vocab": ok,
            "elapsed_minutes": (time.perf_counter() - started) / 60,
        },
    )
    print(f"Wrote {path}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
