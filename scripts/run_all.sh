#!/usr/bin/env bash
# Run every lab step that works on a laptop CPU, at small sizes, then every CPU test.
#
#   scripts/run_all.sh
#
# Steps read FLAB_SMALL=1 and shrink their sizes so the whole script stays quick. Some
# steps download small files (model configs), so this needs a network connection.
# The output of each step is printed as it runs; the script stops at the first failure.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export FLAB_SMALL=1

# One "<lab folder> <step>" line per step. A step goes on this list once it is
# written, works on a laptop CPU and has a committed result from a real run.
# With FLAB_SMALL=1, steps write to the lab's outputs/ folder, never to results/.
STEPS=(
    "02-attention step1"
    "02-attention step2"
    "02-attention step3"
)

echo "== flab tests (common/)"
(cd "$ROOT/common" && uv run pytest -q)

if [ ${#STEPS[@]} -eq 0 ]; then
    echo "== No lab steps are written yet."
fi
for entry in ${STEPS[@]+"${STEPS[@]}"}; do
    read -r lab step <<< "$entry"
    (cd "$ROOT/labs/$lab" && ./run.sh "$step")
done

for dir in "$ROOT"/labs/*/; do
    if compgen -G "${dir}tests/test_*.py" > /dev/null; then
        echo "== CPU tests in $(basename "$dir")"
        (cd "$dir" && ./run.sh test -q)
    fi
done
echo "== All done."
