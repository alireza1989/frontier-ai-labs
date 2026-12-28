# Lab 10 · One loop, two agents, one overnight run

Course chapter 21, "The agent loop", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `loops`.

This lab writes a minimal agent loop, scores it against mini-SWE-agent on Terminal-Bench tasks in Harbor, and measures what each autonomy feature (a done check, a progress file, an evaluator, compaction, guardrails) adds per dollar. It then reuses the loop as a research agent, and on a rented GPU runs it on an open model and overnight on a real spec.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Tier 0 steps 1 to 5 are written. Step 1 has run, with a scripted model in a real Docker container. Steps 2 to 5 call a paid model, and I have no API key set up on this machine, so they are not run yet and this lab has no agent scores. Tier 1 and Tier 2 need a rented GPU and are not written; they wait in [gpu/BACKLOG.md](../../gpu/BACKLOG.md).

What step 1 shows is only that the loop, the Docker shell and the log work. The scripted model plays back two fixed replies, so it says nothing about how good a model is inside the loop.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop with Docker and $20 to $50 of API credit. | $20–50 in API calls, about 14 hours |
| Tier 1 | One rented H100 for about 15 hours. | about 15 GPU-hours, $30–60 |
| Tier 2 | Not stated in the course. | not given |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

## Setup

`uv sync` and step 1 worked on my M1 Pro with Docker Desktop. I have not tried Linux.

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

Status: run (scripted model). Needs: Docker. Run: `./run.sh step1`; `./run.sh step1 --live` does the same task with a real model (paid, a few cents; not run yet).

Check: Run one trivial task by hand ("create hello.txt") and read the JSONL log. Every model call, tool call and result should be there in order.

The loop is `solution/loop.py`. It sends the conversation to a model, runs the bash command the model asks for in a container (`python:3.12-slim`, started with `docker run` and used with `docker exec`), appends the output and repeats until the model answers without a command, or a step, token or cost budget runs out. Every event goes to a JSONL log. Result, from `results/step1_run.json` and `results/step1_log.jsonl`: the log has the events `start, model_call, model_reply, tool_result, model_call, model_reply, end` in that order, `hello.txt` in the container contains `hello`, and the run took 2 steps and 1.08 seconds. The brief asks for a loop under 200 lines. The `Agent` class is 146 lines, but `loop.py` as a whole is 330 because it also holds the Docker shell, the OpenAI-compatible client and the config.

#### Step 2 · Get a baseline

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step2`

I wrote the agent as a Harbor agent (`solution/harbor_agent.py`, `harbor run -a solution.harbor_agent:LoopAgent`) and `bench.py` picks 20 Terminal-Bench 2 tasks with a fixed seed. Both agents use the same tasks and the same `FLAB_API_MODEL`. Estimated cost: the course says $20 to $50 for all of Tier 0; mine is an estimate, not a measurement. Run `./run.sh step2 --yes` to start it.

Check: `-l 20` caps the run at 20 tasks. Use the same 20 tasks and the same model for both agents so the gap is the loop, not the sample.

#### Step 3 · Add the ingredients one at a time

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step3`

The variants are in `harbor_agent.VARIANTS`: a baseline rerun, a done check, a progress file, an evaluator, compaction and guardrails, added one at a time. The ingredients are in `solution/ingredients.py`. The progress file is told to the agent in its system prompt, and its history is committed to a git directory outside the work tree (`/tmp/agent-git`), so a task's own repository is not touched. The done check is `pytest`, `unittest` or `make test`; an edit after a passing check makes the agent run it again before it can finish. Run `./run.sh step3 --yes`.

Check: Rerun the baseline once before adding anything, so you know how much the score moves with no change at all.

#### Step 4 · Build the ablation table

Status: not run yet. Needs: laptop with Docker and an API key. Run: `./run.sh step4`

Free, but it reads the job folders of steps 2 and 3. It builds the table of pass rate, cost per solved task (total cost divided by tasks solved, not attempted), tokens and seconds per task, and names the ingredient with the largest pass-rate gain per extra dollar. It prints the baseline's second run next to the table, so you can see how much the score moves with nothing changed. If several variants cost no more than the baseline and gain anything, their score is infinite and the first one listed wins, so read the table, not only the name. It does not compute an interval; with 20 tasks a difference of a few tasks is inside that noise, which is what lab 12 measures.

Check: Divide by solved tasks, not attempted ones, when you compare cost.

#### Step 5 · Turn it into a research agent

Status: not run yet. Needs: laptop and an API key (web search). Run: `./run.sh step5`

This step cannot run without you: the brief asks for 15 questions from your own field with answers you know. Put them in `questions.json` (the format is in `questions.example.json`, which has three public-knowledge examples). It answers each with a single agent and with a lead agent plus three parallel sub-agents, checks each citation against the pages that were fetched, and has a judge grade both answers together, shown as A and B in a seeded random order, without saying which system wrote which; the position of each system is saved with the grades. The judge is the same model that wrote the answers, which favours its own style, and the result file says so. Each answer's token count and cost, including the sub-agents and the merge call, is saved too, because the extra tokens are the price of the multi-agent version. Search uses Wikipedia's public API, not a paid search service. Run `./run.sh step5 --yes`.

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

The course's success criteria for the whole lab. None is met yet: the first is partly met (see step 1), and the other three need the paid runs.

- [ ] A loop under 200 lines that scores within 10 points of mini-SWE-agent on the same model and tasks.
- [ ] An ablation table that names the most cost-effective autonomy ingredient, with numbers.
- [ ] A single-versus-multi-agent research comparison with quality scores and token counts.
- [ ] An overnight log with a tests-passing curve and a classified list of failures and fixes.

## Tests

`./run.sh test` runs the 36 tests in `tests/` that are marked `cpu`, the same ones CI runs. They use scripted models and a `RecordingShell` that records commands without running them, so the guardrail tests never execute a dangerous command. They cover the loop's stop conditions, the budgets, the done check, the log, compaction, the denylist, the ablation maths and the research agent's citation check.

## Results

Only step 1: `results/step1_run.json` and `results/step1_log.jsonl`. Each result file records the date, hardware, OS, Python version and package versions. Nothing was measured with a real model.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 21
- vLLM: https://github.com/vllm-project/vllm
- Harbor: https://github.com/laude-institute/harbor
- Terminal-Bench 2.0: https://github.com/laude-institute/terminal-bench
- mini-SWE-agent: https://github.com/SWE-agent/mini-swe-agent
- Qwen3-Coder-30B-A3B: https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct
- autoresearch: https://github.com/karpathy/autoresearch
