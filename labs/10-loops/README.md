# Lab 10 · One loop, two agents, one overnight run

Course chapter 21, "The agent loop", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `loops`.

This lab writes a minimal agent loop, scores it against mini-SWE-agent on Terminal-Bench tasks in Harbor, and measures what each autonomy feature (a done check, a progress file, an evaluator, compaction, guardrails) adds per dollar. It then reuses the loop as a research agent, and on a rented GPU runs it on an open model and overnight on a real spec.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Tier 0 steps 1 to 5 are written. Step 1 has run, with a scripted model in a real Docker container. Steps 2 to 5 call a paid model, and I have no API key set up on this machine, so they are not run yet and this lab has no agent scores. Tier 1 (steps 6 to 9) is written and not run: it needs a rented H100, and so far it has only run in its smoke mode on my laptop, with a scripted server in place of the model. Tier 2 is not written; it waits in [gpu/BACKLOG.md](../../gpu/BACKLOG.md).

What step 1 shows is only that the loop, the Docker shell and the log work. The scripted model plays back two fixed replies, so it says nothing about how good a model is inside the loop.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop with Docker and $20 to $50 of API credit. | $20–50 in API calls, about 14 hours |
| Tier 1 | One rented H100 for about 15 hours. | about 15 GPU-hours, $30–60 |
| Tier 2 | Not stated in the course. | not given |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

I sized Tier 1 for one spot H100 (`a3-highgpu-1g`) for about 9 to 10 hours, which at $6.59 an hour is about $60 to $66 if Google does not take the machine back. That is my estimate, not a measurement. To get there I cut the two eight-hour runs: step 7 and step 9 run 3 hours each by default (`--hours 8` gives the brief's full night). Why an H100 and not a cheaper GPU is in the Tier 1 section below.

## Setup

`uv sync` and step 1 worked on my M1 Pro with Docker Desktop. I have not tried Linux.

```bash
cd labs/10-loops
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: openai 3.76.1, harbor 0.31.0, mini-swe-agent 3.1.0, litellm 1.115.0. Each lab also installs `flab`, the shared helpers in `common/`.

Tier 1 runs on a rented Linux machine with an NVIDIA GPU. vLLM lives in its own environment, `tier1/` (torch 2.14.0, vllm 0.36.0, transformers 5.27.1), because it pins its own CUDA build of torch. The steps themselves run in the lab's main environment, which has Harbor and the openai client, and start `vllm serve` from `tier1/.venv`. The course lists vllm 0.35.0; I use 0.36.0, which the other Tier 1 labs in this repo pin. Step 9 clones karpathy/autoresearch at a pinned commit and uses its own uv project. `./run.sh setup` does the one-time setup on the GPU machine (see Tier 1 below). Tier 2 is not written.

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

Status: not run yet. Steps 6 to 9 are written, and their smoke runs and checks pass on my laptop's CPU with a scripted server in place of the model (`./run.sh tier1 --smoke`). Nothing has run on a GPU, with vLLM, or through Harbor on the GPU machine. Needs: Linux, one H100 80 GB, Docker, and room on disk for 31 GB of model weights, two Python environments, the Terminal-Bench images and autoresearch's data (the VM that `gpu/gcp.sh` makes has 200 GB). No step calls a paid API. The model, autoresearch's dataset and its attention kernels are public on Hugging Face (I checked with my token through the Hub API on 31 December 2026), so no token is needed.

#### Why one H100, and what I scaled

The model is the brief's example, Qwen3-Coder-30B-A3B-Instruct, in Qwen's own FP8 build: 31 GB of weights. On an A100 40 GB that leaves about 5 GB for the KV cache, about 50,000 tokens at 96 KiB a token, shared by up to 8 agents whose conversations grow with every step. The project has no A100 80 GB quota, and an L4 has 24 GB. Step 9 also wants an H100: autoresearch says it was tested on one, its `train.py` picks a Hopper-only attention kernel, and its five-minute budget is tuned for one. NOTES.md has the details.

My estimate of the GPU time, not a measurement:

| Part | GPU hours |
|---|---|
| `./run.sh setup`: Docker, the two environments, the 31 GB download | about 0.3 |
| Step 6: two Harbor jobs of 20 tasks, 8 at a time | about 2 to 2.5 |
| Step 7: the overnight run | 3 (the brief says 8) |
| Step 8: reads step 7's files | 0 |
| Step 9: install, data, the manual baseline, then the agent | about 3.3 (the brief says 8) |
| Total | about 9 to 10, so about $60 to $66 at $6.59 an hour on spot |

A preemption adds the time to restart.

#### How to run it

From my laptop, after committing, with `gpu/gcp.sh` (see `gpu/README.md`):

```bash
TERMINATION_ACTION=STOP MAX_RUN=14h gpu/gcp.sh create lab10 a3-highgpu-1g us-central1-a
gpu/gcp.sh setup lab10
gpu/gcp.sh run lab10 10-loops setup   # Docker, both environments, the model weights
gpu/gcp.sh log lab10 10-loops         # wait for "setup done" or "run ./run.sh setup again ..."
gpu/gcp.sh run lab10 10-loops setup   # only after the second message: a new ssh session
gpu/gcp.sh log lab10 10-loops         #   picks up the docker group; wait for "setup done"
gpu/gcp.sh run lab10 10-loops tier1   # steps 6, 7, 8 and 9, one after the other
gpu/gcp.sh log lab10 10-loops         # repeat until it prints "wrote results/step9_ratchet.json"
gpu/gcp.sh fetch lab10 10-loops
gpu/gcp.sh delete lab10
```

`TERMINATION_ACTION=STOP` makes a spot VM that Google takes back stop and keep its disk instead of deleting it. Then `gpu/gcp.sh start lab10` and `gpu/gcp.sh run lab10 10-loops tier1` again carry on: step 6 resumes an unfinished Harbor job with `harbor jobs resume` and skips a finished one, steps 7 and 9 continue from their state files with their clocks where they stopped, and a step that is already finished does not start vLLM again. `MAX_RUN=14h` gives the nine to ten hours some room before the VM stops itself.

On the machine itself the same commands are `./run.sh setup` (twice the first time), then `./run.sh tier1`, or one step at a time with `./run.sh step6` to `./run.sh step9`. `./run.sh tier1 --hours 8` gives steps 7 and 9 the brief's full night.

`./run.sh setup` installs Docker because Harbor (step 6) and the overnight sandbox (step 7) need it, and I have not checked whether Google's GPU image has it. It installs Ubuntu's `docker.io` and `docker-compose-v2` only if `docker` is missing. This is in `tier1/setup_vm.sh` rather than in `gpu/gcp.sh`, because only this lab needs it.

On a laptop, `./run.sh tier1 --smoke` (or `./run.sh step7 --smoke` and so on) runs the same code with a scripted server and no GPU, Docker or Harbor, and writes to `outputs/smoke/`.

#### Step 6 · Run on your own model

Status: not run yet. Needs: one H100 80 GB and Docker, after `./run.sh setup`. Run: `./run.sh step6` (`--loop-only` skips the mini-SWE-agent job and saves about an hour).

It starts vLLM with Qwen3-Coder-30B-A3B-Instruct-FP8 at a pinned revision, a 131,072-token context and tool calling (`solution/serve.py`, which lists each flag and the vLLM 0.36.0 file I checked it in). Then it runs step 2's two Harbor jobs on step 2's 20 tasks: this loop with the `baseline` variant, and mini-SWE-agent. The job folders go to `outputs/jobs/tier1-*`. The result, `results/step6_own_model.json`, has for each agent the pass rate, tokens and seconds per task (as in step 4's table), the GPU hours the job took, the GPU cost at an assumed $6.59 an hour, the cost per solved task, and the tasks it solved. If `results/step2_baseline.json` exists, it also has the gap in points between the API model and the open model.

What differs from step 2, on purpose: the model, the job names, 8 trials at a time instead of 4, and one agent kwarg for mini-SWE-agent, its context window (128,000 tokens). mini-SWE-agent 3.1.0 asks LiteLLM for the context window and stops with "Please set `model.context_window`" when LiteLLM does not know the model, which is the case for a local vLLM name; that made all 20 trials of the first mini-SWE-agent job fail. The token prices are 0, because this model costs GPU time, not tokens. mini-SWE-agent runs inside each task's container, where `localhost` is the container itself, so it gets the host's address on Docker's bridge (usually `172.17.0.1`) instead; for that, vLLM listens on all interfaces, with a random API key.

Check: Point the loop's base URL at `http://localhost:8000/v1` and keep everything else identical to the Tier 0 run. Two tests check this: the loop's base URL, and that step 6's Harbor commands are step 2's with only the model, the job name and the number of parallel trials changed.

Harbor 0.31.0 raises a RuntimeError when a command outlives its time limit, which ended a trial instead of telling the model. `harbor_agent.py` now returns exit code 124 for it, as lab 11 does; this fixes Tier 0 too. A rerun of step 6 moves a job in which every trial failed to `outputs/jobs/failed/` and starts it again, and runs the loop's trials that ended with that RuntimeError once more (`harbor jobs resume -f RuntimeError`); the result records both.

Not done: the numbers are not written up here yet. Whether mini-SWE-agent reaches the bridge address from Harbor's task networks is not tested. Tier 0's step 2 has not run either, so there is no API number to compare with yet.

#### Step 7 · Run overnight

Status: not run yet. Needs: one H100 80 GB and Docker, after `./run.sh setup`. Run: `./run.sh step7` (3 hours) or `./run.sh step7 --hours 8`.

The spec is `overnight/SPEC.md`: notesync, a command-line tool in plain Python that turns a folder of Markdown notes into a static HTML site (front matter, a Markdown subset, wiki links with backlinks, an index, tag pages, assets) and keeps the site in sync when notes change. Its 50 acceptance tests are in `overnight/tests/test_acceptance.py`; they run the tool as a user would. `overnight/reference/` is my own implementation, written only to show that all 50 tests can pass. A CPU test runs the tests against it (all 50 pass) and against an empty folder (none pass).

The harness is `solution/overnight.py`. The first session, the initializer, writes no features: it writes `features.json`, `init.sh`, `PROGRESS.md`, a skeleton package and a first commit. Every later session, a worker, starts with an empty context and has up to 40 steps (model replies), reads those notes and the git log, makes one feature or a small group pass, commits and updates the notes. The agent's commands run in a Docker container that sees only its workspace and a read-only copy of the tests, and has no network. After every session the harness, not the agent, runs the 50 tests in a separate container, from the copy in this repo, and adds a point to the curve. It stops when the time is up or all 50 pass. The results are `results/step7_overnight.json` (each session, the curve with the names of the passing tests at each point, and the hashes of the spec and the tests) and `results/step7_sessions.jsonl.gz` (every session's log).

Check: Commit the spec and the 50 tests before the run starts, and don't edit them during it, or the curve measures your edits. `overnight/MANIFEST.sha256` holds the hashes of both files, and a CPU test checks that they match it. The step refuses to start if they don't, or if `overnight/` has uncommitted changes in a git checkout (on the GPU machine the code is an export of one commit, so it is committed by construction). A resumed run refuses to go on if they changed, and the result records whether they were unchanged at the end. The agent cannot change the copy that is measured: it only sees a read-only one.

Each session's model calls share a token budget (`loop.Config.max_tokens`, 400,000 input plus output tokens summed over the calls, the same as Tier 0). `--session-tokens N` changes it, and `--tag NAME` keeps a second run beside the first (`outputs/overnight-NAME/`, `results/step7_*-NAME.*`; step 8 takes the same `--tag`).

Not done: the results are not written up here yet. The 50 tests are mine and were written together with the reference, so they check my reading of my own spec. 
#### Step 8 · Keep a failure log

Status: not run yet. Needs: step 7's results, no GPU (it runs as part of `./run.sh tier1`, and also on a laptop after `gpu/gcp.sh fetch`). Run: `./run.sh step8`.

It plots tests passing against hours, with the stalls shaded (`results/step8_curve.png`), and writes `results/step8_failures.json`. A stall is a run of consecutive worker sessions after which the best count so far did not rise. Each session in a stall gets signals from its log (the share of commands that failed, the longest run of one command, how it stopped, whether it wrote code or touched the tests, which tests stopped passing) and a mode from those signals; the stall takes its sessions' most common mode. The six modes and the one-line fix I would add to the loop for each (`solution/failures.py`):

| Mode | What it looks like | The fix I would add |
|---|---|---|
| regression | Tests that passed before the session fail after it. | Run the acceptance tests before each commit and refuse a commit that lowers the count. |
| tool_error | Half or more of the session's commands failed. | Start every tool result with the working directory and the exit code, in one line. |
| loop | The same command ran three times in a row, or five times in the session. | When a command repeats three times in a row, reply with "repeated command" instead. |
| budget | The session ran out of steps, tokens or time, or the model call failed, mid-change. | Tell the agent ten steps before its step budget ends to commit and update PROGRESS.md. |
| early_stop | The agent changed code and said it was done, but no new test passes. | Refuse to end a session until a test that failed at its start passes (step 3's check). |
| off_task | The agent stopped without changing the code, or tried to change the tests. | Put the names of the failing tests in each session's first message. |

The brief asks for the six failure modes from the chapter's summary, which the brief does not list, so these six are mine (see NOTES.md). The classification is a rule of thumb, so I will read each stall's log before I write up the failure log.

#### Step 9 · Run a ratchet loop

Status: not run yet. Needs: one H100 80 GB, after `./run.sh setup`. Run: `./run.sh step9` (3 hours of experiments) or `./run.sh step9 --hours 8`.

In order, it checks for an NVIDIA GPU with `nvidia-smi` and uses only the first one; clones autoresearch at commit `228791f` and runs `uv sync` and `uv run prepare.py` once; runs `uv run train.py` by hand for the baseline, and stops if that prints no val_bpb; makes the branch `autoresearch/flab` and a `results.tsv` holding that baseline; then starts vLLM with sleep mode and gives this lab's loop autoresearch's `program.md`, with a short preface (the setup is done, nobody will answer questions), in sessions of up to 40 steps (model replies) until the time is up. Each new session sees the current `results.tsv` and git log.

The model and the training share one GPU. When a command runs `train.py`, the shell puts vLLM to sleep (its weights go to CPU memory and its KV cache is freed) and wakes it when training ends; the agent is waiting for that command's output anyway. The shell also records each training run itself: the commit, whether `train.py` had uncommitted changes, and val_bpb. The agent runs on the GPU machine, not in a container, because it needs the GPU, so the loop's denylist is on. Each of its commands starts in a session of its own, and the shell refuses `kill`, `pkill` and `killall`: `pkill python` or `pkill -f "uv run"` would match the harness itself. The agent doesn't need them, because the shell kills a training run, and everything it started, when it outlives its 11-minute limit. If a session is cut off anyway, a rerun keeps its log as `NNN-interrupted-*.jsonl` and starts the session again.

The result, `results/step9_ratchet.json`, lists every training run with a status (kept, reverted, crash, uncommitted or baseline). Kept and reverted come from the branch's history at the end, not from the agent's `results.tsv`, which is recorded next to them. Each kept change has its diff and a label: hyperparameter if every changed line sets a module-level constant such as `MATRIX_LR = 0.04`, structural if any other line changed. It also has the manual baseline's val_bpb and the best kept one.

Check: Autoresearch needs a single NVIDIA GPU and `uv`; its README says to run `uv run prepare.py` once, then `uv run train.py` for a manual baseline before you start the agent. Tests check that the baseline runs before any agent and must print val_bpb, that the step stops without `nvidia-smi`, and that vLLM sleeps while training runs and wakes after it.

Not done: vLLM's sleep mode has not been tried with this FP8 model. Whether a 30B model with 3B active parameters can follow `program.md` for hours is what the step will show. The hyperparameter rule is crude: a change to `WINDOW_PATTERN` counts as a hyperparameter although it changes the attention pattern, so I will read the kept diffs before judging. autoresearch downloads its data from the main branch of `karpathy/climbmix-400b-shuffle` and its attention kernel without a revision; the step records the dataset's revision, but not the kernel's.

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

`./run.sh test` runs the 71 tests in `tests/` that are marked `cpu`, the same ones CI runs. They use scripted models and a `RecordingShell` that records commands without running them, so the guardrail tests never execute a dangerous command. They cover the loop's stop conditions, the budgets, the done check, the log, compaction, the denylist, the ablation maths and the research agent's citation check.

The 26 tests in `tests/test_tier1.py` run Tier 1 on a CPU with a scripted server (`solution/fakeserver.py`) in place of vLLM: the four smoke runs end to end, and each check listed under the Tier 1 steps. They show that the harness code works. They say nothing about how the real model does, and they don't exercise vLLM, Docker or Harbor.

## Results

Only step 1: `results/step1_run.json` and `results/step1_log.jsonl`. Each result file records the date, hardware, OS, Python version and package versions. Nothing was measured with a real model. Tier 1 has no results yet; its smoke runs write to `outputs/smoke/`, which git ignores, never to `results/`.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 21
- vLLM: https://github.com/vllm-project/vllm
- Harbor: https://github.com/laude-institute/harbor
- Terminal-Bench 2.0: https://github.com/laude-institute/terminal-bench
- mini-SWE-agent: https://github.com/SWE-agent/mini-swe-agent
- Qwen3-Coder-30B-A3B: https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct
- autoresearch: https://github.com/karpathy/autoresearch (step 9 uses commit [228791f](https://github.com/karpathy/autoresearch/tree/228791fb499afffb54b46200aca536f79142f117))
- Qwen3-Coder-30B-A3B-Instruct-FP8, the build step 6 serves: https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8
