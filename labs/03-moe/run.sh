#!/usr/bin/env bash
# Lab 03 · Mixture of experts
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
#
# Tier 1 (steps 4 to 7) runs on a Linux machine with an NVIDIA GPU, in its own environment
# (tier1/: the CUDA build of torch, vLLM, cmake for llama.cpp):
#   ./run.sh tier1         steps 4, 5, 6 and 7 one after the other
#   FLAB_SMALL=1 ./run.sh tier1
#                          the same at small sizes, writing to outputs/, as a dry run
# These run on a laptop, in the main environment:
#   ./run.sh step4 --plan, step5 --plan, step6 --plan   print what would run
#   ./run.sh step5 --reclassify   sort step 5's saved kernels into categories again
#   ./run.sh step7 --smoke        step 7 on a tiny random OLMoE, on the CPU
#   ./run.sh step7 --device mps   step 7 on a Mac with enough memory for OLMoE (not tried)
#
# Tier 2 runs on a Linux machine with 8 NVIDIA GPUs of 80 GB, in the tier1 environment:
#   ./run.sh tier2 --download   download MiniMax-M2.7 (230 GB) and time it
#   ./run.sh tier2              the three layouts, traced with Nsight Systems
#   FLAB_SMALL=1 ./run.sh tier2 the same with OLMoE on 2 small GPUs, as a dry run
#   ./run.sh tier2 --plan       what it would run; works on a laptop
#   ./run.sh tier2 --reanalyze  split the saved traces again; works on a laptop
set -euo pipefail
cd "$(dirname "$0")"
LAB="03-moe"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|Mac with Apple silicon (MPS) or CPU, and network|Build it"
    "step2|0|Mac with Apple silicon (MLX), 16 GB, and network|Log real routing"
    "step3|0|Mac with Apple silicon (MLX), after step 2|Probe specialization"
    "step4|1|one NVIDIA GPU with 80 GB (an H100), Linux|Fewer FLOPs ≠ cheaper"
    "step5|1|one NVIDIA GPU with 80 GB (an H100), Linux|Profile"
    "step6|1|one NVIDIA GPU with 24 GB or more and the CUDA toolkit, Linux|Offloading"
    "step7|1|one NVIDIA GPU with 24 GB or more, Linux (or --device mps on a large Mac)|Is routing predictable?"
    "tier2|2|one 8×H100 node (Linux) and Nsight Systems; 2 small GPUs for a FLAB_SMALL=1 dry run|Serve a large MoE with tensor and expert parallelism"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# vLLM starts its engine in another process. If the parent has used CUDA already, a forked
# child can't, so vLLM must spawn its processes instead.
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# FlashInfer's FP8 block-scale GEMM, which vLLM uses for the FP8 models of steps 4 and 5 on an
# H100, compiles kernels with nvcc at run time and looks for it only through CUDA_HOME or PATH
# (solution/serving.py, find_nvcc). Google's Deep Learning VM image has the CUDA toolkit in
# /usr/local/cuda but not on PATH, so the first Tier 1 run failed there. Point both at it.
if [ -z "${CUDA_HOME:-}" ] && [ -x /usr/local/cuda/bin/nvcc ]; then
    export CUDA_HOME=/usr/local/cuda
    export PATH="$CUDA_HOME/bin:$PATH"
fi

# A Tier 1 step runs in the tier1 environment on a Linux machine with an NVIDIA GPU. With
# --plan, --reclassify or --smoke it needs no GPU and runs in the main environment, as does
# step 7 on a machine without an NVIDIA GPU (a Mac, with --device mps).
run_tier1() {
    local pkg arg
    for arg in "${@:2}"; do
        case "$arg" in
            --plan | --reclassify | --smoke)
                run_step "$@"
                return
                ;;
        esac
    done
    if [ "$1" = step7 ] && ! { [ "$(uname)" = Linux ] && command -v nvidia-smi > /dev/null; }; then
        run_step "$@"
        return
    fi
    pkg=$(code_package)
    echo "== $LAB $1 ($pkg, tier1 environment)"
    uv run --project tier1 python -m "$pkg.$1" "${@:2}"
}

# Tier 2 needs the 230 GB model in the Hugging Face cache. A machine with much more RAM than
# that (an a3-highgpu-8g has 1,872 GB) keeps the cache's files in /dev/shm: no disk limits the
# download or the loading, and they are gone with the machine. (The token file stays where
# huggingface_hub looks for it.) Elsewhere the usual cache is used. On the dry-run machine
# (2 L4s), downloads into /dev/shm ran at about 1.4 GB/s and into its boot disk at 0.19 GB/s.
run_tier2() {
    local pkg arg free
    for arg in "$@"; do
        case "$arg" in
            --plan | --reanalyze)
                run_step tier2 "$@"
                return
                ;;
        esac
    done
    if [ -z "${HF_HUB_CACHE:-}" ] && [ -d /dev/shm ]; then
        free=$(df -BG --output=avail /dev/shm 2> /dev/null | tail -1 | tr -dc 0-9)
        if [ "${free:-0}" -ge 400 ]; then
            export HF_HUB_CACHE=/dev/shm/hf/hub HF_XET_CACHE=/dev/shm/hf/xet
        fi
    fi
    export HF_XET_HIGH_PERFORMANCE=1
    echo "Hugging Face cache: ${HF_HUB_CACHE:-the default}"
    case " $* " in
        *" --no-nsys "* | *" --download "*) ;;
        *) bash ../01-gpu/tier1/install_nsys.sh ;;
    esac
    pkg=$(code_package)
    echo "== $LAB tier2 ($pkg, tier1 environment)"
    uv run --project tier1 python -m "$pkg.tier2" "$@"
}

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3) run_step "$1" "${@:2}" ;;
    step4 | step5 | step6 | step7) run_tier1 "$1" "${@:2}" ;;
    tier1)
        for step in step4 step5 step6 step7; do
            run_tier1 "$step" "${@:2}"
        done
        ;;
    tier2) run_tier2 "${@:2}" ;;
    *) not_written "$1" ;;
esac
