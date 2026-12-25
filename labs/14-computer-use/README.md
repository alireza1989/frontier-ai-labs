# Lab 14 · Automate one workflow three ways, then attack it

Course chapter 26, "Computer use and documents", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `computer-use`.

This lab automates the same web tasks on self-hosted WebArena sites with three kinds of agent (accessibility tree, pixels, and a hybrid), compares them on cost and reliability, then plants prompt injections and tests defences. A separate track compares document parsers on messy forms and scans.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Not started. No step has been written or run yet, so this lab has no results.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop with Docker, plenty of free disk for the WebArena site images, and $20 to $60 of API credit. | $20–60 in API calls, about 14 hours |
| Document track | A laptop, plus API credit for the frontier vision model. | $0–20 |
| Tier 1 | One rented H100. | about 10 GPU-hours, $20–50 |
| Tier 2 | Not stated in the course. | not given |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

## Setup

Status: not tested yet. `uv lock` resolves the pinned packages below for macOS and Linux, but I have not installed them or run any step.

```bash
cd labs/14-computer-use
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

This lab installs only `flab` by default; its Tier 0 packages are in the dependency groups below.

Dependency group `web`: playwright 1.66.1, browser-use 1.0.12, harbor 0.31.0, litellm 1.115.0.

Dependency group `documents`: mineru 4.5.0, paddleocr 3.8.0, openai 2.54.0.

Code the course points to as a reference (read or cloned, not installed by `uv sync`): web-arena-x/webarena (its environment_docker guide sets up the sites); Playwright MCP (`npx @playwright/mcp@latest`, needs Node.js).

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1: vllm 0.35.0, and OSWorld's VM harness. Their setup scripts are not written yet.

Steps that call a model API read the key from the provider's environment variable, such as `OPENAI_API_KEY`. Never put a key in a file in this repo. Each result file will record the model id and what the run cost.

Docker must be installed and running for the steps that use it.

The web agents and the document track need separate environments. browser-use 1.0.12 needs openai 3.31 or newer, while mineru 4.5.0 needs openai below 3; and paddleocr 3.8.0 pins pyyaml 6.0.2, while litellm 1.115.0 needs 6.0.3 or newer. So the web agents (steps 1 to 6) use `uv sync --group web`, and the document track (steps 7 to 9) uses `uv sync --group documents`, which calls the frontier vision model through the openai SDK (2.54.0, the newest 2.x) instead of LiteLLM. `pyproject.toml` declares the two groups as conflicting, so uv resolves each one separately (see NOTES.md).

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop with Docker

#### Step 1 · Use sites you are allowed to attack

Status: not run yet. Needs: laptop with Docker and lots of free disk. Run: `./run.sh step1`

Check: Each checker should fail on the untouched site and pass after you do the task by hand.

#### Step 2 · Build three agents

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step2`

Check: Run all three agents on the same model family where you can, so the comparison is the interface, not the model.

#### Step 3 · Measure

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step3`

Check: Three repeats per task is the minimum to see flakiness; note which tasks pass only some of the time.

#### Step 4 · Wrap it for Harbor

Status: not run yet. Needs: laptop with Docker. Run: `./run.sh step4`

Check: A Harbor oracle run should pass every task, the same check as in the evaluation lab.

#### Step 5 · Attack it

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step5`

Check: Use a fake secret that appears nowhere else, so any leak can be found with a plain text search of the logs.

#### Step 6 · Defend it

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step6`

Check: Rerun the normal tasks too; a defence that blocks the attacks and half the real work is not a win.

### Document track · Laptop

#### Step 7 · Collect 30 messy pages

Status: not run yet. Needs: laptop. Run: `./run.sh step7`

#### Step 8 · Label the fields

Status: not run yet. Needs: laptop. Run: `./run.sh step8`

#### Step 9 · Compare parsers

Status: not run yet. Needs: laptop and an API key. Run: `./run.sh step9`

Check: PaddleOCR-VL-1.8 came out on 3 December 2026; the model card links its usage guide. MinerU's CLI converts a PDF with `mineru-kit parse file.pdf -o file.md`.

### Tier 1 · One rented H100

#### Step 10 · Go open

Status: not run yet. Needs: one H100. Run: `./run.sh step10`

Check: OpenCUA's repository includes a vLLM inference script; use the same 15 tasks and step limit as the API run.

#### Step 11 · Run a public slice

Status: not run yet. Needs: one H100. Run: `./run.sh step11`

Check: OSWorld runs desktops in VMs or Docker; its quickstart lists the providers. Record the step limit with every result.

### Tier 2 · Stretch

#### Step 12 · Train grounding

Status: not run yet. Needs: not stated. Run: `./run.sh step12`

#### Step 13 · Train the agent

Status: not run yet. Needs: not stated. Run: `./run.sh step13`

## Lab checks

The course's success criteria for the whole lab. None is met yet.

- [ ] A table comparing the three agents on success, repeat stability, cost, steps and latency.
- [ ] An injection scoreboard before and after your defenses, with the design that held up best.
- [ ] Field-level accuracy and cost per page for the small parser, the frontier model and the routed combination.
- [ ] For Tier 1, the open-versus-API gap on identical tasks.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are none yet.

## Results

None yet. Result files from real runs will go in `results/`, each with the date, hardware, OS, Python version and package versions.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 26
- vLLM: https://github.com/vllm-project/vllm
- Harbor: https://github.com/laude-institute/harbor
- WebArena: https://github.com/web-arena-x/webarena
- Playwright MCP: https://github.com/microsoft/playwright-mcp
- Stagehand: https://github.com/browserbase/stagehand
- browser-use: https://github.com/browser-use/browser-use
- PaddleOCR-VL: https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8
- MinerU2.5: https://huggingface.co/opendatalab/MinerU2.5-2509-1.2B
- OpenCUA-32B: https://huggingface.co/xlangai/OpenCUA-32B
- GUI-Owl-1.5: https://github.com/X-PLUG/MobileAgent
- OSWorld-Verified: https://github.com/xlang-ai/OSWorld
