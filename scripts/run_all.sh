#!/usr/bin/env bash
# Run every lab step that works on a laptop CPU, at small sizes, then every CPU test.
# On an Apple silicon Mac, also run the steps that need MLX or MPS, and the tests marked
# `mac`.
#
#   scripts/run_all.sh
#
# Steps read FLAB_SMALL=1 and shrink their sizes so the whole script stays quick. Some
# steps download small files (model configs), so this needs a network connection.
# The output of each step is printed as it runs; the script stops at the first failure.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export FLAB_SMALL=1

# One "<lab folder> <step> [arguments]" line per step. A step goes on a list once it is
# written and has a committed result from a real run. With FLAB_SMALL=1, steps write to
# the lab's outputs/ folder, never to results/.
#
# STEPS work on any laptop CPU. (01-gpu step2 needs Linux for Triton, so CI runs it, not this
# script.)
STEPS=(
    "09-rl step1"
    "09-rl step4"
    "14-computer-use step8"
    "14-computer-use step9 --check"
    "01-gpu step1"
    "08-thinking step2"
    "02-attention step1"
    "02-attention step2"
    "02-attention step3"
    "03-moe step1 --device cpu"
    "05-training step1"
    "05-training step2"
    "05-training step3 --device cpu"
    "07-posttraining step2 --device cpu"
    "07-posttraining step3 --device cpu"
    "15-images step1"
    "17-world-models step1 --device cpu"
    "17-world-models step2 --device cpu --env empty"
    "04-pretraining step1"
    "04-pretraining step2 --workers 2"
    "04-pretraining step3"
    "04-pretraining step5"
    "16-diffusion-lm step1 --device cpu"
    "16-diffusion-lm step2 --device cpu"
    "16-diffusion-lm step3 --device cpu"
    "16-diffusion-lm step4 --device cpu"
    "06-serving step1"
    "06-serving step2"
    "13-retrieval step1"
    "13-retrieval step2"
    "13-retrieval step3"
    "13-retrieval step4"
    "11-harness step5"
    "11-harness step6"
    "12-evaluation step5"
    "12-evaluation step6"
    "20-interpretability step3"
    "15-images step2 --device cpu"
    "15-images step3 --device cpu"
    "15-images step4 --device cpu"
)
# MAC_STEPS need an Apple silicon Mac (MLX or MPS). Anywhere else they are skipped.
MAC_STEPS=(
    "01-gpu step3"
    "08-thinking step1"
    "08-thinking step6"
    "01-gpu step4"
    "02-attention step3 --device mps"
    "03-moe step1 --device mps"
    "03-moe step2"
    "03-moe step3"
    "05-training step3 --device mps"
    "07-posttraining step1"
    "07-posttraining step2 --device mps"
    "15-images step2 --device mps"
    "17-world-models step1 --device mps"
    "17-world-models step2 --device mps --env doorkey"
    "04-pretraining step4"
    "06-serving step3"
    "06-serving step4"
    "19-continual step1"
    "19-continual step2"
    "19-continual step3"
    "19-continual step4"
    "19-continual step5"
    "18-robots step1"
    "18-robots step2"
    "18-robots step3"
    "18-robots step4"
    "15-images step3 --device mps"
    "15-images step4 --device mps"
    "20-interpretability step4"
    "20-interpretability step5"
)

is_apple_silicon() {
    [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]
}

# Run one "<lab folder> <step> [arguments]" entry.
run_entry() {
    local lab step args
    read -r lab step args <<< "$1"
    # $args is unquoted on purpose: it holds zero or more separate arguments.
    # shellcheck disable=SC2086
    (cd "$ROOT/labs/$lab" && ./run.sh "$step" $args)
}

echo "== flab tests (common/)"
(cd "$ROOT/common" && uv run pytest -q)

for entry in ${STEPS[@]+"${STEPS[@]}"}; do
    run_entry "$entry"
done

if is_apple_silicon; then
    for entry in ${MAC_STEPS[@]+"${MAC_STEPS[@]}"}; do
        run_entry "$entry"
    done
else
    for entry in ${MAC_STEPS[@]+"${MAC_STEPS[@]}"}; do
        echo "== Skipped, needs an Apple silicon Mac: $entry"
    done
fi

for dir in "$ROOT"/labs/*/; do
    if compgen -G "${dir}tests/test_*.py" > /dev/null; then
        echo "== CPU tests in $(basename "$dir")"
        (cd "$dir" && ./run.sh test -q)
        # Tests marked mac (MLX or MPS) run only on an Apple silicon Mac.
        if is_apple_silicon && grep -q "pytest.mark.mac" "$dir"tests/test_*.py; then
            echo "== Mac tests in $(basename "$dir")"
            (cd "$dir" && uv run pytest -m mac -q)
        fi
    fi
done
echo "== All done."
