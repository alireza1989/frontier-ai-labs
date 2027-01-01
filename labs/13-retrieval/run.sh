#!/usr/bin/env bash
# Lab 13 · Retrieval and memory
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="13-retrieval"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop CPU|Pick a corpus"
    "step2|0|laptop CPU|Keyword baseline"
    "step3|0|laptop CPU|Add embeddings"
    "step4|0|laptop CPU|Add a re-ranker"
    "step5|0|laptop and an API key|Answer with citations"
    "step6|1|laptop and an API key|Give an agent tools"
    "step7|1|laptop and an API key|Compare"
    "step8|1|laptop and an API key|Try multi-hop questions"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3 | step4 | step5 | step6 | step7 | step8) run_step "$1" "${@:2}" ;;
    *) not_written "$1" ;;
esac
