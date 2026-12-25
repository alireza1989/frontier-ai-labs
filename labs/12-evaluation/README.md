# Lab 12 · Measure your own noise band, then audit a benchmark

Course chapter 28, "Evaluation: is the gain real?", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `evaluation`.

This lab measures how much an agent's benchmark score moves when nothing changes, checks whether container limits move it by more than that, and writes 20 private tasks that pass with an oracle and fail every cheat. It then audits a public benchmark with a checklist and calibrates an LLM judge against hand labels.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Not started. No step has been written or run yet, so this lab has no results.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop with Docker and $20 to $40 of API credit. | $20–40, 6–8 h |
| Tier 1 | About $20 more of API credit for the audit. | about $20, 3–4 h |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

## Setup

Status: not tested yet. `uv lock` resolves the pinned packages below for macOS and Linux, but I have not installed them or run any step.

```bash
cd labs/12-evaluation
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: harbor 0.31.0, mini-swe-agent 3.1.0, litellm 1.115.0. Each lab also installs `flab`, the shared helpers in `common/`.

Steps that call a model API read the key from the provider's environment variable, such as `OPENAI_API_KEY`. Never put a key in a file in this repo. Each result file will record the model id and what the run cost.

Docker must be installed and running for the steps that use it.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop and API credits

#### Step 1 · Install Harbor

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step1`

Check: Write down the dataset version, model id, agent version and container limits with the result. You will need them to explain any later change.

#### Step 2 · Repeat five times

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step2`

Check: With five runs, the 95% interval is about the mean ± 2.78 × standard deviation ÷ √5 (the t value for four degrees of freedom).

#### Step 3 · Change only the container

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step3`

Check: A shift smaller than your noise band is not an effect, whichever way it goes.

#### Step 4 · Compute pass^k

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step4`

Check: Pass^k asks whether a task passes on all k tries, so it can only fall as k grows. If it rises, the calculation is wrong.

#### Step 5 · Write 20 private tasks

Status: not run yet. Needs: laptop with Docker (the oracle needs no API). Run: `./run.sh step5`

Check: `harbor run -p tasks/ -a oracle` should pass every private task. A task the oracle fails is broken, not hard.

### Tier 1 · Auditing

#### Step 6 · Red-team your checkers

Status: not run yet. Needs: laptop with Docker. Run: `./run.sh step6`

Check: Run each cheat as the solution with Harbor and confirm the score is zero.

#### Step 7 · Apply the Agentic Benchmark Checklist

Status: not run yet. Needs: laptop. Run: `./run.sh step7`

#### Step 8 · Calibrate a judge

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step8`

Check: Scoring each pair in both orders catches position bias; report how often the judge's verdict flips when only the order changes.

## Lab checks

The course's success criteria for the whole lab. None is met yet.

- [ ] A noise band in points, with the run count behind it.
- [ ] A measured effect of container limits, inside or outside the band.
- [ ] Twenty private tasks that each pass with the oracle and fail every cheat.
- [ ] A paragraph on what the checklist found.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are none yet.

## Results

None yet. Result files from real runs will go in `results/`, each with the date, hardware, OS, Python version and package versions.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 28
- Harbor: https://github.com/laude-institute/harbor
- Terminal-Bench 2.0: https://github.com/laude-institute/terminal-bench
- mini-SWE-agent: https://github.com/SWE-agent/mini-swe-agent
- Agentic Benchmark Checklist: https://arxiv.org/abs/2507.02825
