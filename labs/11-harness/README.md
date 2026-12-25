# Lab 11 · Tune a harness, then prove the gains are real

Course chapter 23, "Context engineering: what the model sees", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `harness`.

This lab measures the noise floor of an agent benchmark first, then applies context and tool changes to the agent from lab 10 one at a time and keeps only those that beat the noise. An agent then searches for a better harness, and a sealed split of tasks decides which gains were real.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Not started. No step has been written or run yet, so this lab has no results.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop with Docker and $30 to $80 of API credit. | $30–80 in API calls, about 14 hours |
| Tier 1 | $50 to $150 more of API credit for the automated search. | $50–150 in API calls |
| Tier 2 | One GPU. | one GPU |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

## Setup

Status: not tested yet. `uv lock` resolves the pinned packages below for macOS and Linux, but I have not installed them or run any step.

```bash
cd labs/11-harness
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: harbor 0.31.0, openai 3.76.1, litellm 1.115.0. Each lab also installs `flab`, the shared helpers in `common/`.

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 2: the Context Language Models code (facebookresearch on GitHub). Their setup scripts are not written yet.

Steps that call a model API read the key from the provider's environment variable, such as `OPENAI_API_KEY`. Never put a key in a file in this repo. Each result file will record the model id and what the run cost.

Docker must be installed and running for the steps that use it.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · Split the tasks before touching anything

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step1`

Check: Write the 30 sealed task names to a file now and don't run them until you open the sealed split.

#### Step 2 · Measure the noise floor

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step2`

Check: The noise band is the spread across the three runs at each setting. Write it down as a number in points before you change anything.

#### Step 3 · Instrument everything

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step3`

Check: Cache hit rate = cache-read tokens ÷ all input tokens, from the usage fields on every response.

#### Step 4 · Apply context changes one at a time

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step4`

Check: A change only counts if its gain is larger than your noise band on the dev split.

#### Step 5 · Apply tool changes

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step5`

Check: Compare tokens spent on tool definitions per task, not just pass rate. Loading every definition up front costs tokens on every call.

#### Step 6 · Package one skill

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step6`

Check: Ask for something unrelated and confirm the skill does not load, then ask for the procedure and confirm it does.

### Tier 1 · Automated search

#### Step 7 · Run a small Meta-Harness

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step7`

Check: Keep every version's code, traces and scores in the folder, including the failures; the search learns from them.

#### Step 8 · Open the sealed split

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step8`

Check: A dev-to-test drop larger than your noise band means the search overfit the dev split.

#### Step 9 · Swap the model

Status: not run yet. Needs: the vLLM server from lab 10 (one H100). Run: `./run.sh step9`

### Tier 2 · Stretch

#### Step 10 · Let the model manage context

Status: not run yet. Needs: one GPU. Run: `./run.sh step10`

#### Step 11 · Distill the harness

Status: not run yet. Needs: one GPU. Run: `./run.sh step11`

## Lab checks

The course's success criteria for the whole lab. None is met yet.

- [ ] A measured noise band, and an ablation table that reports only changes that beat it, on both dev and sealed splits.
- [ ] Before-and-after numbers for cache hit rate and cost per solved task.
- [ ] A dev-to-test gap for the searched harness, with a sentence on whether it overfit.
- [ ] A list of harness code you deleted after the model swap, and why.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are none yet.

## Results

None yet. Result files from real runs will go in `results/`, each with the date, hardware, OS, Python version and package versions.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 23
- vLLM: https://github.com/vllm-project/vllm
- Harbor: https://github.com/laude-institute/harbor
- Terminal-Bench 2.0: https://github.com/laude-institute/terminal-bench
- GitHub's: https://github.com/github/github-mcp-server
- Claude Code: https://code.claude.com/docs/en/overview
- Codex: https://github.com/openai/codex
