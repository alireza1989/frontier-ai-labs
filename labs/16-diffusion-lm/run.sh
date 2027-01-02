#!/usr/bin/env bash
# Lab 16 · Diffusion language models
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
#   ./run.sh smoke    check the Tier 1 dLLM code on a CPU with small random models
#   ./run.sh tier1    run steps 5 to 8 one after another (on the GPU machine)
#   ./run.sh step10 train|eval|report, ./run.sh step11 data|train|eval|report   Tier 2, in stages
#
# Tier 1 steps 5 to 7 run every model and then the step's report. Name models to run only those,
# and pass flags with "=", for example: ./run.sh step6 dream --batch1-n=200
# ./run.sh step6 report (or step7, step8) only rebuilds the summary and plot from results/.
set -euo pipefail
cd "$(dirname "$0")"
LAB="16-diffusion-lm"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|Mac with Apple silicon or a CUDA GPU|Train two twins"
    "step2|0|Mac with Apple silicon or a CUDA GPU|Turn the step dial"
    "step3|0|Mac with Apple silicon or a CUDA GPU|Test infilling"
    "step4|0|Mac with Apple silicon or a CUDA GPU|Probe reversal"
    "step5|1|one NVIDIA GPU with 40 GB (an A100 40 GB)|Run open dLLMs fast"
    "step6|1|one NVIDIA GPU with 40 GB (an A100 40 GB)|Map the frontier"
    "step7|1|one NVIDIA GPU with 40 GB (an A100 40 GB)|Find the crossover"
    "step8|1|one NVIDIA GPU with 40 GB (an A100 40 GB)|Draft with diffusion"
    "step9|1|an API key for Mercury 2 (a few dollars)|Try the commercial edge"
    "step10|2|4 NVIDIA GPUs with 40 GB each (4 A100 40 GB)|RL a dLLM"
    "step11|2|one NVIDIA GPU with 40 GB (an A100 40 GB)|Convert an AR model"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# Tier 1 runs in two environments of its own, on Linux with an NVIDIA GPU: tier1/ has Fast-dLLM's
# transformers 4.49.0 for LLaDA and Dream, tier1-vllm/ has vLLM 0.36.0 for the Qwen models. The
# lab's main environment keeps the CPU build of torch.
run_tier1() {
    local pkg
    pkg=$(code_package)
    echo "== $LAB $1 ($pkg, tier1 environment)"
    uv run --project tier1 python -m "$pkg.$1" "${@:2}"
}

run_vllm() {
    local pkg
    pkg=$(code_package)
    echo "== $LAB $1 ($pkg, tier1-vllm environment)"
    uv run --project tier1-vllm python -m "$pkg.$1" "${@:2}"
}

# Run step $1 for each model named after it (default: llada dream qwen), each in its own
# environment, then the step's report. Arguments that start with -- go to every model's run.
# "report" alone runs only the report, from the result files (no GPU needed).
run_models() {
    local step=$1 arg m
    shift
    if [ "${1:-}" = report ]; then
        run_tier1 "$step" --report
        return
    fi
    local models=() flags=()
    for arg in "$@"; do
        case "$arg" in
            --*) flags+=("$arg") ;;
            *) models+=("$arg") ;;
        esac
    done
    [ ${#models[@]} -eq 0 ] && models=(llada dream qwen)
    for m in "${models[@]}"; do
        case "$m" in
            llada | dream) run_tier1 "$step" --model "$m" ${flags[@]+"${flags[@]}"} ;;
            qwen) run_vllm "$step" --model "$m" ${flags[@]+"${flags[@]}"} ;;
            *)
                echo "Unknown model '$m': use llada, dream or qwen." >&2
                exit 2
                ;;
        esac
    done
    if [ "$step" != step5 ]; then
        run_tier1 "$step" --report
    fi
}

# Tier 2 runs in two more environments: tier2-d1/ (d1's pinned versions, step 10) and tier2-fdv2/
# (Fast-dLLM v2's transformers 4.53.1, step 11). Their reports need no GPU and run in the main
# environment, so they also work on a Mac.
run_tier2() {
    local step=$1 project=$2 pkg
    pkg=$(code_package)
    shift 2
    if [ "${1:-}" = report ]; then
        run_step "$step" report
        return
    fi
    echo "== $LAB $step ($pkg, $project environment)"
    uv run --project "$project" python -m "$pkg.$step" "$@"
}

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3 | step4) run_step "$1" "${@:2}" ;;
    step5 | step6 | step7) run_models "$1" "${@:2}" ;;
    step8)
        if [ "${2:-}" = report ]; then
            run_tier1 step8 --report # the report needs no vLLM, so it also runs on a Mac
        else
            run_vllm step8 "${@:2}" && run_vllm step8 --report
        fi
        ;;
    step10) run_tier2 step10 tier2-d1 "${@:2}" ;;
    step11) run_tier2 step11 tier2-fdv2 "${@:2}" ;;
    smoke) FLAB_SMALL=1 run_tier1 smoke "${@:2}" ;;
    tier1)
        for step in step5 step6 step7; do run_models "$step"; done
        run_vllm step8 && run_vllm step8 --report
        ;;
    *) not_written "$1" ;;
esac
