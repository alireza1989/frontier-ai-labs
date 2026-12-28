---
name: run-evals
description: Run this project's test suite and summarize the failures. Use when asked to run the evals or tests and report what failed.
---

# Run the evals and summarize the failures

1. Find the test command: look for a Makefile target `test`, a `pytest.ini`, or a `tests/` folder.
2. Run it with the output saved: `<command> 2>&1 | tee /tmp/eval_output.txt`.
3. Count passes and failures from the last lines of the output.
4. For each failure, read the assertion message and the line it points to.
5. Report: the totals, then one line per failure with the test name and the reason.

Do not edit any test or source file while doing this. If the suite cannot run, say why instead of guessing.
