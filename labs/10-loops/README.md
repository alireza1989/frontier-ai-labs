# Lab 10 · One loop, two agents, one overnight run

Course chapter 21, "The agent loop", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `loops`.

This lab writes a minimal agent loop, scores it against mini-SWE-agent on Terminal-Bench tasks in Harbor, and measures what each autonomy feature (a done check, a progress file, an evaluator, compaction, guardrails) adds per dollar. It then reuses the loop as a research agent, and on a rented GPU runs it on an open model and overnight on a real spec.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Not started. No step has been written or run yet, so this lab has no results.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop with Docker and $20 to $50 of API credit. | $20–50 in API calls, about 14 hours |
| Tier 1 | One rented H100 for about 15 hours. | about 15 GPU-hours, $30–60 |
| Tier 2 | Not stated in the course. | not given |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

## Setup

Status: not tested yet. `uv lock` resolves the pinned packages below for macOS and Linux, but I have not installed them or run any step.

```bash
cd labs/10-loops
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: openai 3.76.1, harbor 0.31.0, mini-swe-agent 3.1.0, litellm 1.115.0. Each lab also installs `flab`, the shared helpers in `common/`.

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1: vllm 0.35.0; karpathy/autoresearch (needs one NVIDIA GPU and uv). Their setup scripts are not written yet.

Steps that call a model API read the key from the provider's environment variable, such as `OPENAI_API_KEY`. Never put a key in a file in this repo. Each result file will record the model id and what the run cost.

Docker must be installed and running for the steps that use it.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · Write the loop

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step1`

Check: Run one trivial task by hand ("create hello.txt") and read the JSONL log. Every model call, tool call and result should be there in order.

#### Step 2 · Get a baseline

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step2`

Check: `-l 20` caps the run at 20 tasks. Use the same 20 tasks and the same model for both agents so the gap is the loop, not the sample.

#### Step 3 · Add the ingredients one at a time

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step3`

Check: Rerun the baseline once before adding anything, so you know how much the score moves with no change at all.

#### Step 4 · Build the ablation table

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step4`

Check: Divide by solved tasks, not attempted ones, when you compare cost.

#### Step 5 · Turn it into a research agent

Status: not run yet. Needs: laptop and an API key (web search). Run: `./run.sh step5`

Check: Grade blind: hide which system wrote each answer from the judge and from yourself.

### Tier 1 · One rented H100

#### Step 6 · Run on your own model

Status: not run yet. Needs: one H100. Run: `./run.sh step6`

Check: Point the loop's base URL at `http://localhost:8000/v1` and keep everything else identical to the Tier 0 run.

#### Step 7 · Run overnight

Status: not run yet. Needs: one H100. Run: `./run.sh step7`

Check: Commit the spec and the 50 tests before the run starts, and don't edit them during it, or the curve measures your edits.

#### Step 8 · Keep a failure log

Status: not run yet. Needs: one H100. Run: `./run.sh step8`

#### Step 9 · Run a ratchet loop

Status: not run yet. Needs: one H100. Run: `./run.sh step9`

Check: Autoresearch needs a single NVIDIA GPU and `uv`; its README says to run `uv run prepare.py` once, then `uv run train.py` for a manual baseline before you start the agent.

### Tier 2 · Stretch

#### Step 10 · Scale out

Status: not run yet. Needs: not stated. Run: `./run.sh step10`

#### Step 11 · Close the loop with training

Status: not run yet. Needs: not stated. Run: `./run.sh step11`

## Lab checks

The course's success criteria for the whole lab. None is met yet.

- [ ] A loop under 200 lines that scores within 10 points of mini-SWE-agent on the same model and tasks.
- [ ] An ablation table that names the most cost-effective autonomy ingredient, with numbers.
- [ ] A single-versus-multi-agent research comparison with quality scores and token counts.
- [ ] An overnight log with a tests-passing curve and a classified list of failures and fixes.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are none yet.

## Results

None yet. Result files from real runs will go in `results/`, each with the date, hardware, OS, Python version and package versions.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 21
- vLLM: https://github.com/vllm-project/vllm
- Harbor: https://github.com/laude-institute/harbor
- Terminal-Bench 2.0: https://github.com/laude-institute/terminal-bench
- mini-SWE-agent: https://github.com/SWE-agent/mini-swe-agent
- Qwen3-Coder-30B-A3B: https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct
- autoresearch: https://github.com/karpathy/autoresearch
