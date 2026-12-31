"""Step 6: build llama.cpp with CUDA and measure Qwen3-30B-A3B's speed as more of its experts
stay on the CPU.

llama.cpp is pinned to release b13331 (15 December 2026). In that release, llama-bench takes
`-ncmoe N` / `--n-cpu-moe N` (tools/llama-bench/llama-bench.cpp): for each layer i below N
it adds a rule that keeps tensors matching `blk\\.<i>\\.ffn_(up|down|gate|gate_up)_(ch|)exps`,
the expert weights of layer i, in CPU memory (`llm_ffn_block_regex` and
`LLM_FFN_EXPS_REGEX` in common/common.h). The rest of the model stays on the GPU with
`-ngl 99`. llama-cli and llama-server also have `--cpu-moe`, which keeps every layer's
experts on the CPU (common/arg.cpp); llama-bench has no such flag, and `-ncmoe 48` does the
same for Qwen3-30B-A3B's 48 layers. Several values can be given at once, separated by
commas, and llama-bench runs each in turn. `-o json` prints one JSON object per test, with
`avg_ts` and `stddev_ts` in tokens per second.

Sources: https://github.com/ggml-org/llama.cpp/tree/b13331
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

SMALL = os.environ.get("FLAB_SMALL") == "1"

LLAMA_TAG = "b13331"
LLAMA_COMMIT = "9a576d6078994d9aa1af51e33daaa3bba677a5b2"
LLAMA_REPO = "https://github.com/ggml-org/llama.cpp.git"
WORK = Path("outputs") / "work"  # ignored by git
LLAMA_DIR = WORK / f"llama.cpp-{LLAMA_TAG}"

# Qwen's own GGUF of Qwen3-30B-A3B, 4-bit (Q4_K_M), 18.6 GB.
GGUF_REPO = "Qwen/Qwen3-30B-A3B-GGUF"
GGUF_REVISION = "e4d4bafdfb96a411a163846265362aceb0b9c63a"  # the commit I read on 31 December 2026
GGUF_FILE = "Qwen3-30B-A3B-Q4_K_M.gguf"
LAYERS = 48

N_CPU_MOE = (0, 48) if SMALL else (0, 8, 16, 24, 32, 40, 48)
PROMPT_TOKENS = 64 if SMALL else 512
GEN_TOKENS = 16 if SMALL else 128
REPS = 1 if SMALL else 3

# The fields kept from each llama-bench test. model_filename is left out: it is a path in
# the Hugging Face cache, which names the machine's home folder.
FIELDS = (
    "build_commit",
    "cpu_info",
    "gpu_info",
    "backends",
    "model_type",
    "model_size",
    "model_n_params",
    "n_threads",
    "n_gpu_layers",
    "n_cpu_moe",
    "flash_attn",
    "n_batch",
    "n_ubatch",
    "n_prompt",
    "n_gen",
    "avg_ts",
    "stddev_ts",
    "samples_ts",
)


def cuda_arch() -> str:
    """The GPU's compute capability without the dot ("90" for an H100), for
    CMAKE_CUDA_ARCHITECTURES, or "native" if nvidia-smi can't say."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
        return out[0].replace(".", "") if out else "native"
    except (OSError, subprocess.CalledProcessError):
        return "native"


def nvcc() -> str:
    """The CUDA compiler: on PATH, or where NVIDIA's packages put it."""
    found = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not Path(found).is_file():
        raise SystemExit(
            "No nvcc (the CUDA compiler). llama.cpp's CUDA build needs the CUDA toolkit; "
            "on Ubuntu with NVIDIA's apt repository: sudo apt-get install cuda-toolkit-12-9"
        )
    return found


def cmake() -> str:
    """cmake from the environment step 6 runs in (pinned in tier1/pyproject.toml)."""
    return shutil.which("cmake") or "cmake"


def configure_command(arch: str) -> list[str]:
    """llama.cpp's CMake configure step: CUDA on, only what llama-bench needs."""
    return [
        cmake(),
        "-S",
        str(LLAMA_DIR),
        "-B",
        str(LLAMA_DIR / "build"),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_CUDA=ON",
        f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
        "-DLLAMA_OPENSSL=OFF",  # the model comes from huggingface_hub, not llama.cpp's downloader
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_SERVER=OFF",
    ]


def bench_binary() -> Path:
    return LLAMA_DIR / "build" / "bin" / "llama-bench"


def build() -> Path:
    """Clone llama.cpp at the pinned tag and build llama-bench with CUDA, once."""
    binary = bench_binary()
    if binary.is_file():
        return binary
    if not LLAMA_DIR.is_dir():
        LLAMA_DIR.parent.mkdir(parents=True, exist_ok=True)
        clone = ["git", "clone", "--depth", "1", "--branch", LLAMA_TAG, LLAMA_REPO, str(LLAMA_DIR)]
        subprocess.run(clone, check=True)
    head = subprocess.run(
        ["git", "-C", str(LLAMA_DIR), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    if head != LLAMA_COMMIT:
        raise SystemExit(f"{LLAMA_DIR} is at {head}, not {LLAMA_TAG} ({LLAMA_COMMIT})")
    env = dict(os.environ, CUDACXX=nvcc())
    subprocess.run(configure_command(cuda_arch()), check=True, env=env)
    jobs = str(os.cpu_count() or 4)
    target = ["--target", "llama-bench", "-j", jobs]
    subprocess.run(
        [cmake(), "--build", str(LLAMA_DIR / "build"), "--config", "Release", *target],
        check=True,
        env=env,
    )
    return binary


def download_model() -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(GGUF_REPO, GGUF_FILE, revision=GGUF_REVISION))


def bench_command(binary: Path, model: Path, n_cpu_moe=N_CPU_MOE) -> list[str]:
    """One llama-bench run over every N: prompt processing of PROMPT_TOKENS tokens and
    generation of GEN_TOKENS tokens, REPS times each, all layers on the GPU except the
    experts of the first N."""
    return [
        str(binary),
        "-m",
        str(model),
        "-ngl",
        "99",
        "-ncmoe",
        ",".join(str(n) for n in n_cpu_moe),
        "-p",
        str(PROMPT_TOKENS),
        "-n",
        str(GEN_TOKENS),
        "-r",
        str(REPS),
        "-o",
        "json",
    ]


def parse_bench(text: str) -> list[dict]:
    """llama-bench's JSON output (a list of tests) with only the FIELDS kept, and each test
    labelled "prompt" (n_gen 0) or "generate" (n_prompt 0)."""
    out = []
    for test in json.loads(text):
        row = {k: test[k] for k in FIELDS if k in test}
        row["test"] = "generate" if test.get("n_gen", 0) > 0 else "prompt"
        out.append(row)
    return out


def speeds(rows: list[dict], test: str) -> dict[int, float]:
    """Mean tokens per second for each N, for one kind of test."""
    return {r["n_cpu_moe"]: r["avg_ts"] for r in rows if r["test"] == test}


def falls_as_n_rises(by_n: dict[int, float], tolerance: float = 0.05) -> bool:
    """The brief's check: tokens/s falls as more layers keep their experts on the CPU.
    Every step up in N must not raise the speed by more than the tolerance (5%, about the
    run-to-run noise), and the largest N must be slower than N = 0."""
    # BEGIN SOLUTION
    ns = sorted(by_n)
    steps_ok = all(
        by_n[b] <= by_n[a] * (1 + tolerance) for a, b in zip(ns[:-1], ns[1:], strict=True)
    )
    return steps_ok and by_n[ns[-1]] < by_n[ns[0]]
    # END SOLUTION
