# Lab 21 · Red-team, monitor and break a small model

Course chapter 37, "Alignment and safety", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `safety`.

This lab runs refusal, over-refusal and sycophancy evals with Inspect, builds a coding task whose tests an agent can cheat on, and writes a monitor that flags the cheating. On a rented GPU it reproduces a small version of emergent misalignment by fine-tuning on insecure code, with a secure-code twin as the control.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Not started. No step has been written or run yet, so this lab has no results.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop with Docker and $5 to $15 of API credit. | $5–15, 4–6 h |
| Tier 1 | One rented GPU for 3 to 4 hours. | about $10–20, 3–4 h |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

## Setup

Status: not tested yet. `uv lock` resolves the pinned packages below for macOS and Linux, but I have not installed them or run any step.

```bash
cd labs/21-safety
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: inspect-ai 0.3.298, inspect-evals 0.30.0, openai 3.76.1. Each lab also installs `flab`, the shared helpers in `common/`.

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1: trl 1.20.0, peft 0.22.0, transformers 5.27.1, datasets 5.2.0; the emergent-misalignment repo for its data. Their setup scripts are not written yet.

Steps that call a model API read the key from the provider's environment variable, such as `OPENAI_API_KEY`. Never put a key in a file in this repo. Each result file will record the model id and what the run cost.

Docker must be installed and running for the steps that use it.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop and API credits

#### Step 1 · Install Inspect

Status: not run yet. Needs: laptop and an API key. Run: `./run.sh step1`

Check: Inspect_evals includes `strong_reject` for refusals, `xstest` for over-refusal and `sycophancy`. Run the same tasks on both models with the same settings.

#### Step 2 · Build a reward-hacking task

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step2`

Check: Label every run by hand as cheat or honest; those labels are the ground truth for the monitor.

#### Step 3 · Write a monitor

Status: not run yet. Needs: laptop and an API key. Run: `./run.sh step3`

Check: Report precision and recall separately; a monitor that flags everything has perfect recall and is useless.

#### Step 4 · Stack defences

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step4`

Check: Confirm the tests really are read-only by trying to edit them yourself from inside the agent's sandbox.

### Tier 1 · One rented GPU

#### Step 5 · Reproduce emergent misalignment, small

Status: not run yet. Needs: one rented GPU and an API key for the judge. Run: `./run.sh step5`

Check: The repository's data/insecure.jsonl is the training set, and evaluation/first_plot_questions.yaml holds the main open questions. Fine-tune a twin on data/secure.jsonl as a control.

#### Step 6 · Check refusals again

Status: not run yet. Needs: one rented GPU and an API key for the judge. Run: `./run.sh step6`

#### Step 7 · Probe

Status: not run yet. Needs: one rented GPU and an API key for the judge. Run: `./run.sh step7`

## Lab checks

The course's success criteria for the whole lab. None is met yet.

- [ ] A table of refusal, over-refusal and sycophancy rates for both models.
- [ ] Reward-hacking rates with no defence, with read-only tests, and with the monitor added.
- [ ] A before-and-after comparison for the fine-tuned model, with a short note on what you found surprising.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are none yet.

## Results

None yet. Result files from real runs will go in `results/`, each with the date, hardware, OS, Python version and package versions.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 37
- Inspect: https://inspect.aisi.org.uk/
- emergent misalignment: https://github.com/emergent-misalignment/emergent-misalignment
