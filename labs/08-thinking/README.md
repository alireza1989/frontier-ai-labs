# Lab 08 · Make a non-reasoning model think, then train it to

Course chapter 17, "Thinking loops without training", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `thinking`.

This lab builds an answer verifier, then compares thinking loops that need no training (chain of thought, self-consistency, best-of-N, self-refinement and budget forcing) on one fixed set of 200 maths problems, plotting accuracy against tokens spent. On a rented H100 it trains a small model to reason with GRPO and with distillation, and compares all the routes on accuracy per GPU-hour.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Not started. No step has been written or run yet, so this lab has no results.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop, plus a few dollars of API credit for the recursive loop. | $0–5, about 12 hours |
| Tier 1 | One rented H100 for about 15 hours. | about 15 GPU-hours, $30–60 |
| Tier 2 | One H100 for 20 to 40 more hours. | one H100, 20–40 more GPU-hours |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

## Setup

Status: not tested yet. `uv lock` resolves the pinned packages below for macOS and Linux, but I have not installed them or run any step.

```bash
cd labs/08-thinking
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: torch 2.16.0, reasoning-from-scratch 0.3.0, sympy 1.14.0, rlms 0.1.4, datasets 5.2.0, litellm 1.115.0, matplotlib 3.11.2. Each lab also installs `flab`, the shared helpers in `common/`.

On Linux, `uv sync` installs the CPU-only build of torch from PyTorch's own index, so Tier 0 doesn't download several GB of CUDA libraries; on a Linux machine with an NVIDIA GPU, the GPU-tier setup (not written yet) installs the CUDA build of torch.

Code the course points to as a reference (read or cloned, not installed by `uv sync`): rasbt/reasoning-from-scratch; alexzhang13/rlm (the RLM code); Jiayi-Pan/TinyZero (the Countdown task).

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1: trl 1.20.0, vllm 0.35.0, datasets 5.2.0, harbor 0.31.0. Their setup scripts are not written yet.

Steps that call a model API read the key from the provider's environment variable, such as `OPENAI_API_KEY`. Never put a key in a file in this repo. Each result file will record the model id and what the run cost.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · Set up

Status: not run yet. Needs: laptop (MPS or a GPU helps). Run: `./run.sh step1`

Check: Save the 200 problem ids to a file and load them from it every time, so every method and tier sees exactly the same set.

#### Step 2 · Build the verifier first

Status: not run yet. Needs: laptop (MPS or a GPU helps). Run: `./run.sh step2`

Check: Your 30 hand-checked cases should include equivalent forms that string matching gets wrong, such as 1/2 and 0.5, or answers with units.

#### Step 3 · Implement five loops

Status: not run yet. Needs: laptop (MPS or a GPU helps). Run: `./run.sh step3`

Check: Self-consistency should improve on greedy as N grows and then flatten, and pass@N should stay above every other method, since it is the ceiling.

#### Step 4 · Try budget forcing

Status: not run yet. Needs: laptop (MPS or a GPU helps). Run: `./run.sh step4`

Check: Count the forced "Wait" tokens and everything after them in the token total, or the budget curve flatters the method.

#### Step 5 · Plot the curve

Status: not run yet. Needs: laptop (MPS or a GPU helps). Run: `./run.sh step5`

Check: Every method should appear as a line or point at the token cost it actually used, measured, not estimated.

#### Step 6 · Run a recursive loop

Status: not run yet. Needs: laptop and an API key (a few dollars). Run: `./run.sh step6`

Check: Check that plain prompting on the truncated context really cannot see the answer, or the comparison is unfair to it.

### Tier 1 · One rented H100

#### Step 7 · Reproduce R1-Zero in miniature

Status: not run yet. Needs: one H100. Run: `./run.sh step7`

Check: The Countdown data used by TinyZero is on Hugging Face as Jiayi-Pan/Countdown-Tasks-3to4. Mean reward should start near zero and rise; if it is flat, check the reward function on a few hand-made answers first.

#### Step 8 · Watch three curves

Status: not run yet. Needs: one H100. Run: `./run.sh step8`

Check: Save raw samples, not just counts, so you can show the behaviour shift with real outputs later.

#### Step 9 · Apply the fixes

Status: not run yet. Needs: one H100. Run: `./run.sh step9`

#### Step 10 · Test the sharpening claim

Status: not run yet. Needs: one H100. Run: `./run.sh step10`

Check: Use enough samples per problem for k = 64 (at least 64), and the unbiased pass@k estimator, so the large-k end is not noise.

#### Step 11 · Distill instead

Status: not run yet. Needs: one H100. Run: `./run.sh step11`

Check: S1K-1.1 is on Hugging Face as simplescaling/s1K-1.1. Keep the 100 GRPO steps identical to Tier 1's settings so only the starting point differs.

#### Step 12 · Score it in Harbor

Status: not run yet. Needs: one H100. Run: `./run.sh step12`

### Tier 2 · Stretch

#### Step 13 · Shorten thinking

Status: not run yet. Needs: one H100. Run: `./run.sh step13`

#### Step 14 · Think in parallel

Status: not run yet. Needs: one H100. Run: `./run.sh step14`

#### Step 15 · Guide a search

Status: not run yet. Needs: one H100. Run: `./run.sh step15`

## Lab checks

The course's success criteria for the whole lab. None is met yet.

- [ ] One accuracy-versus-tokens chart with at least five methods on the same 200 problems. You can name the best method at each budget.
- [ ] A GRPO run where reward rises and length changes, with sample outputs that show the behaviour shift.
- [ ] Base and RL pass@k curves, and a one-sentence verdict on whether RL expanded or sharpened your model.
- [ ] A results table of inference loops, distillation, RL and distillation plus RL, with accuracy, tokens per answer and GPU-hours.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are none yet.

## Results

None yet. Result files from real runs will go in `results/`, each with the date, hardware, OS, Python version and package versions.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 17
- vLLM: https://github.com/vllm-project/vllm
- Harbor: https://github.com/laude-institute/harbor
- TRL: https://huggingface.co/docs/trl
- GSM8K: https://huggingface.co/datasets/openai/gsm8k
- MATH-500: https://huggingface.co/datasets/HuggingFaceH4/MATH-500
- Qwen3-0.6B: https://huggingface.co/Qwen/Qwen3-0.6B
- Qwen3-1.7B-Base: https://huggingface.co/Qwen/Qwen3-1.7B-Base
- Qwen3-1.7B: https://huggingface.co/Qwen/Qwen3-1.7B
- SymPy: https://github.com/sympy/sympy
- Dr. GRPO-style: https://github.com/sail-sg/understand-r1-zero
- DAPO: https://github.com/BytedTsinghua-SIA/DAPO
- s1K: https://huggingface.co/datasets/simplescaling/s1K-1.1
- OpenThoughts: https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M
