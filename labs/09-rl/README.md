# Lab 09 · Build an environment, then scale the loop around it

Course chapter 20, "Environments and reward hacking", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `rl`.

This lab builds a text-to-SQL environment in verifiers with a reward that is hard to game, calibrates its difficulty, red-teams the reward, and packages the held-out tasks as a Harbor benchmark. On rented H100s it trains on the environment with prime-rl and measures where each step of the RL loop spends its time.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Not started. No step has been written or run yet, so this lab has no results.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop with Docker and up to $10 of API credit. | $0–10 in API calls, about 10 hours |
| Tier 1 | One or two rented H100s. | about 20 GPU-hours, $40–100 |
| Tier 2 | One 8×H100 node for a day. | one 8×H100 node for a day, about $150–300 |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

## Setup

Status: not tested yet. `uv lock` resolves the pinned packages below for macOS and Linux, but I have not installed them or run any step.

```bash
cd labs/09-rl
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: litellm 1.115.0. Each lab also installs `flab`, the shared helpers in `common/`.

Dependency group `train`: verifiers 0.5.2.

Dependency group `bench`: harbor 0.31.0.

Code the course points to as a reference (read or cloned, not installed by `uv sync`): PrimeIntellect-ai/verifiers; PrimeIntellect-ai/prime-rl.

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1: prime-rl (installed from git), vllm 0.35.0; Tier 2: slime, verl or prime-rl's expert-parallel path. Their setup scripts are not written yet.

Steps that call a model API read the key from the provider's environment variable, such as `OPENAI_API_KEY`. Never put a key in a file in this repo. Each result file will record the model id and what the run cost.

Docker must be installed and running for the steps that use it.

verifiers 0.5.2 pins mcp 2.2.0, while harbor 0.31.0 needs fastmcp, which needs mcp 2.3.0 or newer, so they can't share an environment. Building and training on the environment uses `uv sync --group train`; the Harbor benchmark (step 5) uses `uv sync --group bench`. `pyproject.toml` declares the two groups as conflicting, so uv resolves each one separately (see NOTES.md).

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · Pick an enterprise-shaped task

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step1`

Check: Run every reference query and make sure it returns a non-empty result. A task whose reference answer is empty can be passed by doing nothing.

#### Step 2 · Build it in verifiers

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step2`

Check: `vf-validate` should score a gold solution 1.0 and an untouched workspace 0.0 before any model is involved.

#### Step 3 · Calibrate difficulty

Status: not run yet. Needs: laptop, an API key and Qwen3-1.7B running locally. Run: `./run.sh step3`

Check: Run several samples per task; a pass rate needs repeats, and one sample per task cannot tell 30% from 70%.

#### Step 4 · Red-team the reward

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step4`

Check: Open the database read-only (in SQLite, `mode=ro` in the connection URI) and put a timeout on every query, then confirm each cheat scores zero.

#### Step 5 · Make it a benchmark

Status: not run yet. Needs: laptop with Docker. Run: `./run.sh step5`

Check: The same task folder should run under both your trainer and Harbor and give the same score for the same answer.

### Tier 1 · One or two rented H100s

#### Step 6 · Train

Status: not run yet. Needs: one or two H100s. Run: `./run.sh step6`

Check: Mean reward on training tasks should rise within the first few dozen steps. If it is flat, recheck the 20–80% band from the calibration step.

#### Step 7 · Profile the loop

Status: not run yet. Needs: one or two H100s. Run: `./run.sh step7`

Check: The four parts should add up to the measured step time. Generation usually dominates for long multi-turn tasks.

#### Step 8 · Compare synchronous and asynchronous

Status: not run yet. Needs: one or two H100s. Run: `./run.sh step8`

Check: Plot against both wall-clock time and steps. Async often looks better per hour and the same or worse per step.

#### Step 9 · Watch the mismatch

Status: not run yet. Needs: one or two H100s. Run: `./run.sh step9`

Check: The KL should stay small and steady. Spikes that line up with reward collapses point to the mismatch, not to the task.

#### Step 10 · Predict the ending

Status: not run yet. Needs: one or two H100s. Run: `./run.sh step10`

Check: Write down the predicted plateau, with the date, before you look at the rest of the curve.

#### Step 11 · Score it in Harbor

Status: not run yet. Needs: one or two H100s. Run: `./run.sh step11`

### Tier 2 · Stretch

#### Step 12 · Go MoE

Status: not run yet. Needs: one 8×H100 node for a day. Run: `./run.sh step12`

#### Step 13 · Synthesize environments

Status: not run yet. Needs: one 8×H100 node for a day. Run: `./run.sh step13`

#### Step 14 · Add sandboxes

Status: not run yet. Needs: one 8×H100 node for a day. Run: `./run.sh step14`

## Lab checks

The course's success criteria for the whole lab. None is met yet.

- [ ] An environment whose base-model pass rate sits between 20% and 80%, with a passing red-team suite.
- [ ] A trained model that improves on held-out Harbor tasks, not only on training tasks.
- [ ] A time-breakdown chart and a sync-versus-async comparison you can explain in two sentences.
- [ ] A mismatch KL plot with your fix applied, and a predicted-versus-actual plateau.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are none yet.

## Results

None yet. Result files from real runs will go in `results/`, each with the date, hardware, OS, Python version and package versions.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 20
- vLLM: https://github.com/vllm-project/vllm
- Harbor: https://github.com/laude-institute/harbor
- Qwen3-30B-A3B: https://huggingface.co/Qwen/Qwen3-30B-A3B
- Qwen3-1.7B: https://huggingface.co/Qwen/Qwen3-1.7B
- verifiers: https://github.com/PrimeIntellect-ai/verifiers
- OpenEnv: https://github.com/meta-pytorch/OpenEnv
- prime-rl: https://github.com/PrimeIntellect-ai/prime-rl
- slime: https://github.com/THUDM/slime
- verl: https://github.com/verl-project/verl
