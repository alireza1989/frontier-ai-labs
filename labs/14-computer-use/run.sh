#!/usr/bin/env bash
# Lab 14 · Computer use and documents
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
#
# Tier 1 (steps 10 and 11) runs on a Linux machine with an NVIDIA GPU (an A100 40 GB), KVM and
# Docker; see README.md:
#   ./run.sh tier1-setup   installs vLLM's environment and Playwright's Chromium with its system
#                          libraries, then OSWorld (./run.sh step11 setup)
#   ./run.sh tier1-smoke   a short run of steps 10 and 11 on the GPU, into outputs/, to check
#                          everything works before the long run
#   ./run.sh tier1         steps 10 and 11 with the open model, then both reports
# Step 11's API-model runs are made from a laptop (./run.sh step11 run --model MODEL ...).
set -euo pipefail
cd "$(dirname "$0")"
LAB="14-computer-use"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop with Docker and lots of free disk|Use sites you are allowed to attack"
    "step2|0|laptop with Docker and an API key|Build three agents"
    "step3|0|laptop with Docker and an API key|Measure"
    "step4|0|laptop with Docker|Wrap it for Harbor"
    "step5|0|laptop with Docker and an API key|Attack it"
    "step6|0|laptop with Docker and an API key|Defend it"
    "step7|0|laptop|Collect 30 messy pages"
    "step8|0|laptop|Label the fields"
    "step9|0|laptop and an API key|Compare parsers"
    "step10|1|one NVIDIA GPU with 40 GB (an A100 40 GB), Linux|Go open"
    "step11|1|the same GPU machine with KVM and Docker; the API model's runs from a laptop|Run a public slice"
    "step12|2|not stated|Train grounding"
    "step13|2|not stated|Train the agent"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# vLLM starts its engine in a subprocess; spawn it rather than fork, since a forked child cannot
# use CUDA once its parent has. vLLM may compile kernels with nvcc: Google's image has CUDA 12.9
# in /usr/local/cuda but not on PATH.
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [ -d "$CUDA_HOME/bin" ]; then export PATH="$CUDA_HOME/bin:$PATH"; fi

run_step_group() {
    local pkg
    pkg=$(code_package)
    echo "== $LAB $1 ($pkg, group $UV_RUN_GROUP)"
    PYTHONPATH="." uv run --group "$UV_RUN_GROUP" python -m "$pkg.$1" "${@:2}"
}

# Idempotent: each part skips what is already installed or downloaded. Step 10 needs the first
# part only; OSWorld's part fails without KVM, so tier1 runs it after step 10.
setup_step10() {
    uv sync --locked --project tier1-vllm
    uv run --group web playwright install --with-deps chromium # needs sudo for the libraries
}
setup_step11() { UV_RUN_GROUP=web run_step_group step11 setup; }

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3 | step4 | step5 | step6) UV_RUN_GROUP=web run_step_group "$1" "${@:2}" ;;
    step7 | step8 | step9) UV_RUN_GROUP=documents run_step_group "$1" "${@:2}" ;;
    step10 | step11) UV_RUN_GROUP=web run_step_group "$1" "${@:2}" ;;
    tier1-setup) setup_step10 && setup_step11 ;;
    tier1-smoke)
        setup_step10
        FLAB_SMALL=1 UV_RUN_GROUP=web run_step_group step10
        setup_step11
        FLAB_SMALL=1 UV_RUN_GROUP=web run_step_group step11 run --model gui-owl --start-envs --lanes 1
        ;;
    tier1)
        setup_step10
        UV_RUN_GROUP=web run_step_group step10
        setup_step11
        UV_RUN_GROUP=web run_step_group step11 run --model gui-owl --start-envs --lanes "${FLAB_LANES:-2}"
        ;;
    *) not_written "$1" ;;
esac
