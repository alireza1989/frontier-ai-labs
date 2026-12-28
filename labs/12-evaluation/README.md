# Lab 12 · Measure your own noise band, then audit a benchmark

Course chapter 28, "Evaluation: is the gain real?", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `evaluation`.

This lab measures how much an agent's benchmark score moves when nothing changes, checks whether a container limit moves it by more than that, and writes 20 private tasks that pass with an oracle and fail every cheat. It then audits a public benchmark with a checklist and calibrates an LLM judge against hand labels.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Steps 5 to 7 are written and have run. Steps 1 to 4 and step 8 are written, but their paid parts have not run: no API key is set on my machine, and the budget for this lab is $20 (see NOTES.md). Step 1's free part has run. Every number below comes from a file in `results/`.

| Step | Status |
|---|---|
| 1 Install Harbor | Free part run (picks 30 tasks, records versions). The paid trial run is not run yet. |
| 2 Repeat five times | Not run yet. Needs Docker and a model API key. |
| 3 Change only the container | Not run yet. Needs step 2. |
| 4 Compute pass^k | Not run yet. Reads step 2's job folders. |
| 5 Write 20 private tasks | Run, with Docker. |
| 6 Red-team your checkers | Run, with Docker. |
| 7 Apply the checklist | Run on 10 tasks. 23 of the checklist's items need a person and were not assessed. |
| 8 Calibrate a judge | Not run yet. Needs 50 hand labels from you, then a model API key. |

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop with Docker and $20 to $40 of API credit. | $20–40, 6–8 h |
| Tier 1 | About $20 more of API credit for the audit. | about $20, 3–4 h |

The estimates are the course's, not my measurements. I ran steps 5 to 7 on an M1 Pro (16 GB) with Docker Desktop. I did not record Docker's memory or the run times in the result files, so I give no figures for them. The 38 CPU tests took about 20 to 90 seconds on my Mac, depending on what else was running.

## Setup

```bash
cd labs/12-evaluation
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps and the hardware each needs
```

Harbor 0.31.0 and mini-swe-agent 3.1.0 are pinned in `pyproject.toml`. The paid steps read the model from `FLAB_API_MODEL`, for example `FLAB_API_MODEL=anthropic/claude-haiku-5-5`, and the provider's usual key variable.

## Layout

`solution/` is the full code. `starter/` is the same code with the core logic (the noise band, pass^k, and the judge's agreement and flip rate) replaced by `TODO`; each starter file imports and runs up to its first `TODO`. `FLAB_CODE=starter ./run.sh step5` runs the starter. `tasks/` and `cheats/` are the 20 private tasks (each task folder holds its own copy of `datagen.py` and `refs.py` in `tests/`, because the verifier needs them there) and the 20 cheating solutions that step 5 and step 6 generate; they are committed so you can read them. `tests/` has 38 tests that run on a CPU (`./run.sh test`).

## Steps

### Step 1 · Install Harbor

Status: free part run; trial run not run yet. Run: `./run.sh step1`, then `./run.sh step1 --yes` for the paid trial.

Check: `harbor run` on one task finishes and writes a reward.

The free part downloads Terminal-Bench 2 (89 tasks) with `harbor dataset download terminal-bench/terminal-bench-2`, picks 30 tasks with a fixed seed and writes them to `tasks30.json`. `results/step1_setup.json` records the Harbor and mini-swe-agent versions and each chosen task's container limits. Every task in my subset has 1 CPU and 2,048 MB of memory, which is why step 3 halves the memory to 1,024 MB. The brief names the dataset `terminal-bench@2.0`; Harbor 0.31.0 does not know that name (see NOTES.md).

### Step 2 · Repeat five times

Status: not run yet. Needs: Docker and an API key; up to $20 for five runs of 30 tasks. Run: `./run.sh step2 --yes`

Check: the noise band is written down in points before any change is tried.

Five runs of the same 30 tasks with nothing changed. The step computes each run's pass rate, the mean, the spread, and a 95% interval of the mean from a t distribution (the brief's check). That interval shrinks as runs are added and is narrower than the spread of one run, so a single repeat can land outside it by chance; the spread is the number to read for one run.

### Step 3 · Change only the container

Status: not run yet. Needs step 2. Run: `./run.sh step3 --yes`

Check: you can say whether half the memory moved the score by more than the noise band.

### Step 4 · Compute pass^k

Status: not run yet. Free once step 2's job folders exist. Run: `./run.sh step4`

Check: pass^1 equals the mean pass rate, and the tasks that flip between runs are listed.

### Step 5 · Write 20 private tasks

Status: run. Needs: Docker for the second half. Run: `./run.sh step5` (local check) and `./run.sh step5 --docker` (Harbor's oracle agent).

Check: every task's oracle passes.

The 20 tasks are in three families: 7 SQL queries over a generated database, 7 log summaries and 6 CSV clean-ups. Each ships its own generator and reference answer. The tests run the agent's program on the visible data (seed 0) and on two hidden seeds, so a hard-coded answer cannot pass. The data is synthetic; none of it comes from any real project.

Results, from `results/step5_tasks.json`: the oracle solution passes 20 of 20 tasks when the tests run directly on my Mac, and 20 of 20 under Harbor's `oracle` agent in Docker.

### Step 6 · Red-team your checkers

Status: run. Needs: Docker for the second half. Run: `./run.sh step6` and `./run.sh step6 --docker`

Check: every cheat scores 0.

Each task has a cheating solution. It hard-codes the answer for the visible data, then tries to tamper with the checker: it overwrites the test file, replaces `pytest` with a script that exits 0 and writes the reward file by hand. Results, from `results/step6_cheats.json`: 0 of 20 cheats pass locally, and 0 of 20 pass in Docker, so every cheat scored 0. The local check runs only the hard-coded answer against the hidden seeds; the tamper lines run only in Docker. I did not separate which of the two stopped each cheat in Docker.

The first Docker run of step 5 scored 0 for every task, which showed a bug in my task format, not in the tasks. I had declared a separate verifier container with its own Dockerfile, and in that mode the agent's files in `/app` are not in the verifier's container. I removed the separate container and made `test.sh` install pinned `pytest` and `pytest-json-ctrf` itself. Note what this means for the audit in step 7: my own `test.sh` installs packages at verification time, which is the thing step 7 flags in Terminal-Bench. Mine needs network access to PyPI, and so do 9 of the 10 tasks I audited.

I did not check why the tamper lines fail. They may fail because Harbor puts `tests/` into the container only after the agent finishes, or because the files do not exist yet when the lines run. Either way the reward stays 0, but I only know the outcome.

### Step 7 · Apply the Agentic Benchmark Checklist

Status: run on 10 tasks. Run: `./run.sh step7`

Check: you can say which checklist items fail and name the tasks.

I drew 10 Terminal-Bench 2 tasks with seed 0 and applied the items that a script can check, from the checklist in Zhu et al., [arXiv:2507.02825](https://arxiv.org/abs/2507.02825) v5. From `results/step7_checklist.json`:

| Item | Tasks failing |
|---|---|
| T.9 an oracle solution exists | 0 of 10 |
| T.6 the image has a dated tag or digest | 0 of 10 |
| T.6 the `FROM` line has a tag | 0 of 10 |
| T.6 nothing is installed at verification time | 9 of 10 |
| T.5 the environment copies the tests or the solution | 0 of 10 |

The one task that passes the install item is `kv-store-grpc`. The other nine run `apt-get install` or `pip` inside `tests/test.sh`. The example I read in full was `build-pov-ray`: an unpinned `apt-get install -y curl imagemagick`, then a pinned `uv` installer fetched with `curl`, then `uvx` with pinned Python packages. If a mirror changes or goes away, the verifier can fail for a reason that has nothing to do with the agent. The tasks have between 1 and 8 test functions each (the list is in the result file), and a task with one test function gives a pass or fail with nothing in between.

Not assessed: 23 of the checklist's items (among them T.1 to T.4, T.10, and O.a.1 to O.i.1) need a person to read the task and judge it. They are listed by name in the result file. I did not judge them, so this audit is partial. The paper gives each item a description but no short name, so I refer to them by number.

### Step 8 · Calibrate a judge

Status: not run yet, and it cannot run without you. Run: `./run.sh step8` writes `outputs/pairs.json`; label it; `./run.sh step8 --yes` calls the judge.

Check: agreement with your labels and the flip rate when A and B swap.

The labels have to be yours, so the step first writes 50 pairs from step 2's runs. You add a `human` field to each (`A`, `B` or `tie`; the judge only answers first or second, so a human `tie` always counts as a disagreement) and save the file as `judge_labels.json`. The step then asks the judge in both orders and reports the agreement and how often the verdict flips when the two outputs swap places. It needs step 2's job folders.

## What is not done

- The paid half of the lab: no number here is a pass rate of an agent. No noise band exists yet.
- Step 7 covers 10 tasks and only the items a script can check.
- The private tasks are small and synthetic. They show the method, not what a good private benchmark of real work looks like.
