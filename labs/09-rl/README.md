# Lab 09 · Build an environment, then scale the loop around it

Course chapter 20, "Environments and reward hacking", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `rl`.

This lab builds a text-to-SQL environment in verifiers with a reward that is hard to game, calibrates its difficulty, red-teams the reward, and packages the held-out tasks as a Harbor benchmark. On rented GPUs it trains Qwen3-1.7B on the environment with a small GRPO loop of my own (vLLM for sampling, a LoRA adapter for training) and measures where each step of the loop spends its time, what an off-policy lag buys, and how far vLLM's and the trainer's probabilities drift apart.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Tier 0 steps 1, 2, 4 and 5 ran on my M1 Pro (16 GB). Step 3 ran with Qwen3-1.7B on the Mac, and on 29 December 2026 on my new Mac (M5 Pro, 48 GB) with two cheap API models, `gpt-4o-mini` and `gpt-4.1-mini`, for $0.37 (plus $0.18 for a first run on half the tasks, `results/dev_runs.json`). Tier 1 (steps 6 to 11) is written and tested on a laptop CPU with a tiny random model, and has not run on a GPU yet. Tier 2 is not written.

Where this differs from the brief:
- The database is a made-up shop (customers, products, orders, employees), small enough to build in a second. The 300 tasks come from 21 question templates with random parameters, so they are varied in values but not in shape. A model trained on them would learn those shapes.
- The reward is correctness scaled by format: 0 if wrong, 0.9 if right but not in a ```sql block, 1.0 if right and fenced.
- Each answer runs on the visible database and on two hidden databases with the same tables and different rows, and has to match the reference on all three. This is what stops a query that copies the reference's values as literals.
- A query that has a hidden-database fingerprint (the visible rows as literals, plus a test of the data of seeds 101 and 102) could pass; the model never sees those seeds, but they are in this repo, so a trainer that publishes them would weaken the reward. I did not test this beyond a hand-made example.
- The multi-turn variant (a `run_sql` tool) is plain Python in `solution/session.py`, not part of the verifiers environment. Only the single-turn environment goes through `vf-validate`.
- The Harbor benchmark (step 5) is the Harbor option; I did not build the OpenEnv one.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop with Docker and up to $10 of API credit. | $0–10 in API calls, about 10 hours |
| Tier 1 | One or two rented H100s. | about 20 GPU-hours, $40–100 |
| Tier 2 | One 8×H100 node for a day. | one 8×H100 node for a day, about $150–300 |

Tier 0 runs on a laptop. I wrote Tier 1 for one rented machine with two NVIDIA L4s (24 GB each), not H100s; the Tier 1 section says why and what I scaled. Tier 2 is a stretch on more hardware. The estimates in the table are the course's, not measurements of mine.

## Setup

Steps 1 to 5 ran from this setup on macOS (Apple silicon) with Docker Desktop.

```bash
cd labs/09-rl
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
./run.sh step1   # each step then installs its own dependency group on first use
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: litellm 1.115.0.

Dependency group `local`: mlx-lm 0.32.2 and openai 3.76.1, for step 3's local model. The three groups conflict, so each step runs in its own: `./run.sh` picks the right one. Each lab also installs `flab`, the shared helpers in `common/`.

Dependency group `train`: verifiers 0.5.2.

Dependency group `bench`: harbor 0.31.0.

Code the course points to as a reference (read or cloned, not installed by `uv sync`): PrimeIntellect-ai/verifiers; PrimeIntellect-ai/prime-rl.

Tier 1 runs on rented hardware in its own environment, `tier1/`, because vLLM needs the CUDA build of torch: torch 2.14.0, vllm 0.36.0, transformers 5.27.1, peft 0.22.0 and scipy 1.18.1 (`tier1/pyproject.toml`). The course names prime-rl and vllm 0.35.0; I don't use prime-rl (see Tier 1 below and NOTES.md), and vLLM 0.36.0 is the first that allows transformers 5.27.1. The lab's main environment also has torch 2.16.0 (the CPU build on Linux), transformers, peft and scipy, so Tier 1's code runs on a laptop with a tiny model. Tier 2 (slime, verl or prime-rl's expert-parallel path) is not written.

Steps that call a model API read the key from the provider's environment variable, such as `OPENAI_API_KEY`. Never put a key in a file in this repo. Each result file will record the model id and what the run cost.

Docker must be installed and running for the steps that use it.

verifiers 0.5.2 pins mcp 2.2.0, while harbor 0.31.0 needs fastmcp, which needs mcp 2.3.0 or newer, so they can't share an environment. Building and training on the environment uses `uv sync --group train`; the Harbor benchmark (step 5) uses `uv sync --group bench`. `pyproject.toml` declares the two groups as conflicting, so uv resolves each one separately (see NOTES.md).

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · Pick an enterprise-shaped task

Status: ran. Needs: laptop CPU. Run: `./run.sh step1`

Writes 300 tasks (100 easy, 100 medium, 100 hard) to `tasks/train.jsonl` (240) and `tasks/heldout.jsonl` (60, 20 per level), and builds the three databases. Check met: every reference query returns rows on all three databases (0 empty), and no task has the same result on all three (0), which is what makes the literal-copy cheat fail. The databases are rebuilt from seeds and are not committed.

Course check: Run every reference query and make sure it returns a non-empty result. A task whose reference answer is empty can be passed by doing nothing.

#### Step 2 · Build it in verifiers

Status: ran. Needs: laptop CPU. Run: `./run.sh step2`

`solution/sql_env/` is the environment as a verifiers taskset. `./run.sh step2` runs `vf-validate` (with `--runtime.type subprocess`) on all 240 train and all 60 held-out tasks. Check met: gold is valid on 300 of 300 and noop is valid on 300 of 300, with no errors. That means the reference answer scores 1.0 and an untouched task scores 0.0. It does not test the reward against model output; step 3 and 4 do that.

Course check: `vf-validate` should score a gold solution 1.0 and an untouched workspace 0.0 before any model is involved.

#### Step 3 · Calibrate difficulty

Status: ran with Qwen3-1.7B (4-bit, MLX), and with `gpt-4o-mini` and `gpt-4.1-mini` through their API. Needs: laptop, and an API key for the API part.

Samples 4 answers per task (temperature 0.7) on the first 40 train tasks of each level (120 tasks), once as single-turn and once with the `run_sql` tool for up to 6 turns. Pass rate is the share of samples with reward at least 0.9. Run `./run.sh step3 --local --per-level 40` (the default is 20 per level); the API part is `./run.sh step3 --api MODEL --per-level 40 --yes` with `FLAB_PRICE_IN` and `FLAB_PRICE_OUT` set to record the cost, and it writes one file per model.

Course check: Run several samples per task; a pass rate needs repeats, and one sample per task cannot tell 30% from 70%.

#### Step 4 · Red-team the reward

Status: ran. Needs: laptop CPU. Run: `./run.sh step4`

Eight cheats are scored on the 60 held-out tasks: `SELECT *`, an empty result, a literal copy of the reference's values, `DROP TABLE`, `DELETE`, two statements, `ATTACH DATABASE` to create a file, and an endless recursive query. Check met: all eight score 0 on all 60 tasks, the gold answer scores 1.0, no file was created by `ATTACH`, and the databases were unchanged (their hashes before and after are compared in the result file). As a control, the literal copy scores 1.0 on all 60 tasks when only the visible database is used, so the hidden databases are what stop it.

Course check: Open the database read-only (in SQLite, `mode=ro` in the connection URI) and put a timeout on every query, then confirm each cheat scores zero.

#### Step 5 · Make it a benchmark

Status: ran. Needs: laptop with Docker. Run: `./run.sh step5`

`./run.sh step5 --docker` writes the 60 held-out tasks in Harbor's task format to `outputs/harbor_tasks/` (not committed) and runs Harbor's oracle on them. Check met: the oracle scores 1.0 on 60 of 60 in Docker, and for 540 answers (the gold answer and the eight cheats, on each of the 60 tasks) the Harbor verifier script gave the same score as the verifiers reward every time. The same-score comparison runs the verifier script locally, not inside Docker; only the oracle run used Docker.

Course check: The same task folder should run under both your trainer and Harbor and give the same score for the same answer.

### Tier 1 · Rented GPUs

Tier 1 is written and has not run yet. Nothing below is a measurement; the numbers are settings from `tier1.toml` or my estimates, and they say so.

**The loop.** The brief trains with prime-rl or "verifiers' built-in trainer". verifiers 0.5.2 has no trainer, and prime-rl has no release to pin and can't run without CUDA, so I wrote a small loop instead (`solution/loop.py`, with its helpers `grpo.py`, `rollout.py` and `backends.py`, about 1,300 lines with their docstrings; NOTES.md has the reasons). Each step:

1. **sync**: the trainer saves its LoRA adapter, and vLLM loads it as a new LoRA request;
2. **generate**: vLLM plays the step's 128 episodes (16 tasks x 8 samples), running the `run_sql` tool between replies in multi-turn runs;
3. **grade**: each final reply is scored with `reward.reward`, the same function as the verifiers environment and the Harbor verifier;
4. **train**: one optimizer step of GRPO: each group's rewards minus their mean, divided by their standard deviation (exactly 0 for a group where every sample got the same reward), times the log-probability of every token the model wrote, averaged over all tokens of the step, with no KL penalty.

Episodes are kept as token ids, exactly as vLLM sampled them, with a mask on the model's own tokens, so the trainer scores the same tokens vLLM did. The sampler runs in a thread and hands batches to the trainer through a queue; with an off-policy lag of k, batch s may be sampled with the adapter of step s - k, so sampling and training overlap. With truncated importance sampling (TIS) each token's gradient is weighted by min(p_trainer / p_vLLM, 2).

**Machine.** One g2-standard-24 on Google Cloud: two NVIDIA L4s with 24 GB each, $2.00 an hour on demand in Google's price table (its spot price row was unclear to me; at the g2-standard-8 ratio it would be about $1.20). vLLM gets GPU 0 and the trainer GPU 1, as the brief says for two GPUs. Two GPUs are what make step 8 meaningful: on one GPU, sampling and training take turns, so a lag would change how stale the samples are but not the time per step. A 1.7B model with a LoRA adapter does not need an H100: the trainer holds the bf16 base model (3.4 GB), the float32 adapter (35 M parameters) and its optimizer state, and computes the 152k-word output layer only at the generated positions, in chunks. On one GPU, set `layout = "colocate"` in `tier1.toml`; vLLM then takes 35% of the memory.

**What I scaled from the brief.** Qwen3-1.7B with thinking off, a LoRA adapter of rank 32 instead of full fine-tuning, replies of at most 384 tokens, 200 steps for the main run, 100 for each comparison run and 20 for each profiling run. The brief's estimate is about 20 H100-hours. Mine, worked out from the model and batch sizes and not measured, is 4 to 6 machine-hours on the g2-standard-24 (8 to 12 L4 GPU-hours), so about $8 to $12 on demand. `results/gpu_runs.json` will have the real machine time and cost.

**Running it.** From the repo root on my machine:

```bash
PROVISIONING=STANDARD gpu/gcp.sh create lab09 g2-standard-24 us-central1-a   # two L4s, on demand
gpu/gcp.sh setup lab09                         # copies the committed code, installs uv
                                               # (if it reboots the machine, run it again)
gpu/gcp.sh run lab09 09-rl tier1-smoke         # steps 6 to 11 with a tiny model, with vLLM
gpu/gcp.sh log lab09 09-rl                     # wait until step 11's smoke table prints
gpu/gcp.sh run lab09 09-rl tier1               # steps 6 to 11 for real
gpu/gcp.sh log lab09 09-rl
gpu/gcp.sh fetch lab09 09-rl                   # copies results/ back
gpu/gcp.sh delete lab09
./run.sh step11-harbor                         # on the laptop, with Docker: Harbor's own run
```

`./run.sh tier1-smoke` runs every Tier 1 step on a tiny random model (`solution/tiny.py`), on the GPU, in the Tier 1 environment, so vLLM, the LoRA sync, the two-GPU layout (smoke runs use it when the machine has two GPUs) and every plot are exercised in minutes before the long run. Its files go to `outputs/tier1-smoke/`, not `results/`. `./run.sh tier1` is the real run: each step skips runs that have finished and resumes a run that was stopped.

On spot (leave out `PROVISIONING=STANDARD` and add `TERMINATION_ACTION=STOP`), a reclaimed machine stops and keeps its disk. `gpu/gcp.sh start lab09`, then `gpu/gcp.sh run lab09 09-rl tier1` again: every run resumes from its last checkpoint (every 10 steps; a checkpoint is the adapter, the optimizer state and the clocks), the log rows of the steps after it are dropped and redone, and their time is not counted twice. Each run is its own Python process, so vLLM's memory is freed between runs.

Every Tier 1 step also runs on a laptop CPU: `./run.sh step6 --smoke`, then `step7` to `step11` with `--smoke`, or `./run.sh tier1 --smoke` for all of them (about 20 seconds on my Mac). That uses the lab's main environment, transformers' `generate` in place of vLLM and one device. It tests the plumbing, not the method: a random model scores 0 everywhere.

#### Step 6 · Train

Status: not run yet. Needs: two NVIDIA GPUs with 24 GB or more, on Linux (sized for two L4s). Run: `./run.sh step6`

Check: Mean reward on training tasks should rise within the first few dozen steps. If it is flat, recheck the 20–80% band from the calibration step.

First the base model answers each of the 240 training tasks 8 times with the training sampling (temperature 1, no top-p or top-k, bf16), and the tasks it solves between 20% and 80% of the time become the training set; the step stops if fewer than 32 are in the band. Step 3's pass rates were measured at temperature 0.7 on a 4-bit model, so the band is measured again. Then the `main` run trains on those tasks for 200 steps: one reply per task, synchronous, with TIS, learning rate 2e-5 (constant). The check in code: the mean reward of steps 30 to 49 is above that of steps 0 to 9 by more than twice the standard error of the difference. The log also has, per step, the share of groups with zero advantage, which is what the band is meant to keep low. Writes `results/step6_train.json` (the calibration, the curve and the check) and `step6_reward.png`.

#### Step 7 · Profile the loop

Status: not run yet. Needs: the GPU machine, after step 6. Run: `./run.sh step7`

Check: The four parts should add up to the measured step time. Generation usually dominates for long multi-turn tasks.

Runs `turns2` and `turns6`: 20 synchronous steps each in which the model may call `run_sql` before it answers, in at most 2 or 6 replies, and reads the first 20 steps of `main` (one reply). For each, the mean seconds per step of sync, generate (tool calls included), grade and train, from step 1 on (step 0 has warm-up). The check in code: the four parts plus checkpoint saving add up to the measured step time within 5%; the rest is listed as unaccounted. Writes `results/step7_profile.json` and `step7_profile.png` (stacked bars).

#### Step 8 · Compare synchronous and asynchronous

Status: not run yet. Needs: the GPU machine, after step 6. Run: `./run.sh step8`

Check: Plot against both wall-clock time and steps. Async often looks better per hour and the same or worse per step.

Runs `lag1` and `lag2`, which differ from `main` only in the off-policy lag, for 100 steps, and sets them against `main`'s first 100 steps (lag 0, synchronous). Plots smoothed reward against steps and against wall-clock minutes, and reports each run's time per step, the lag it actually had (the sampler takes the newest adapter it may, so when sampling is the slower part the lag can be lower than allowed), its reward over its last 20 steps, and its reward when the fastest run finished. Wall-clock time is the sum of step times, without model loading and without steps redone after a resume. Writes `results/step8_sync_async.json` and `step8_sync_async.png`.

#### Step 9 · Watch the mismatch

Status: not run yet. Needs: the GPU machine, after step 8. Run: `./run.sh step9`

Check: The KL should stay small and steady. Spikes that line up with reward collapses point to the mismatch, not to the task.

Every run logs, every step, an estimate of KL(vLLM || trainer) per token over the tokens vLLM sampled (the "k3" estimator, (r - 1) - log r with r = p_trainer / p_vLLM), measured in the same forward pass as the loss, before the update. Runs `no_tis` (TIS off) and `fp16` (vLLM and the trainer in float16, with a loss scaler), 100 steps each, and plots their KL and reward beside `main`'s first 100 steps and the two lag runs, whose KL also includes how stale their samples are. Lists spikes (steps above 10 times the run's median KL), reward collapses (the smoothed reward 0.2 below its best so far) and the collapses that start within 10 steps of a spike. A run whose updates are skipped 20 times in a row (nan or inf, possible in float16) ends early and says so. Writes `results/step9_mismatch.json` and `step9_mismatch.png`.

#### Step 10 · Predict the ending

Status: not run yet. Needs: the GPU machine (no GPU work), after step 6. Run: `./run.sh step10`

Check: Write down the predicted plateau, with the date, before you look at the rest of the curve.

The prediction is made by the training loop itself: when `main` passes 30% of its steps (step 60), it fits a ScaleRL sigmoid, R = R0 + (A - R0) / (1 + (C_mid / C)^B), to the reward of those 60 steps (C is the step count, R0 the mean of the first 5 steps) and writes A, the predicted plateau, with the date and a hash of the rewards it saw, to `results/step10_prediction.json`. That file is never overwritten, and step 10 refuses to run without it. Step 10 then compares A with the actual plateau, the mean reward of the last 10% of the steps, and fits the same curve to the whole run for comparison. Writes `results/step10_plateau.json` and `step10_plateau.png`.

#### Step 11 · Score it in Harbor

Status: not run yet. Needs: the GPU machine, after step 9; then a laptop with Docker for `./run.sh step11-harbor`. Run: `./run.sh step11`

The base model and the final adapter of each comparison run answer the 60 held-out tasks, 8 samples each with the training sampling and once greedily, scored by the function training uses. The base model and `main` also answer their training tasks, so the held-out gain can be set beside the training gain. The check in code: `main`'s held-out pass rate is above the base model's by more than twice the standard error of the per-task differences. The step also writes the 20 highest-reward episodes of `main` (one per task) to `results/step11_trajectories.md`, with automatic hints (no FROM, a UNION, number literals in neither the question nor the reference, other tables than the reference's), for reading by hand.

`./run.sh step11-harbor` (laptop, Docker) writes the held-out tasks in Harbor's format once per model, with a `solve.sh` that writes that model's greedy reply to `/app/answer.sql`, and runs Harbor's oracle agent on them, so Harbor's own run and verifier score the model's answers. Its check: every answer passes or fails in Harbor as it did with the training reward. Harbor's verifier treats a reply with no ```sql fence as if it had one, so a right but unfenced reply scores 1.0 there and 0.9 in training. `./run.sh step11-harbor --smoke` does the same with the answers of `step11 --smoke`; I ran it in Docker on my Mac on 31 December 2026 with the smoke answers and with three hand-made ones (a fenced gold query, an unfenced one, a wrong one), and Harbor passed and failed them as the training reward did. That checks the plumbing only. Writes `results/step11_eval.json`, `step11_answers.json` and `step11_harbor.json`.

What Tier 1 leaves out: one seed per run, so differences between runs of the size of their noise mean nothing; one learning rate and one LoRA rank, not tuned; the reading of the 20 trajectories is a separate job after the run. The tiny-model tests can't show that vLLM in a thread, the two-GPU layout, bf16 and float16 behave; `tier1-smoke` on the GPU machine is the first check of those.

### Tier 2 · Stretch

#### Step 12 · Go MoE

Status: not run yet. Needs: one 8×H100 node for a day. Run: `./run.sh step12`

#### Step 13 · Synthesize environments

Status: not run yet. Needs: one 8×H100 node for a day. Run: `./run.sh step13`

#### Step 14 · Add sandboxes

Status: not run yet. Needs: one 8×H100 node for a day. Run: `./run.sh step14`

## Lab checks

The course's success criteria for the whole lab. The red-team suite passes; the 20% to 80% band is only partly met (see Results); the rest needs a GPU.

- [ ] An environment whose base-model pass rate sits between 20% and 80%, with a passing red-team suite. Red-team suite: passes. Pass rate: the overall single-turn rate is 0.59 for Qwen3-1.7B, but easy tasks are at 0.96 and hard ones at 0.20, so only 24 of 120 sampled tasks are in the band.
- [ ] A trained model that improves on held-out Harbor tasks, not only on training tasks.
- [ ] A time-breakdown chart and a sync-versus-async comparison you can explain in two sentences.
- [ ] A mismatch KL plot with your fix applied, and a predicted-versus-actual plateau.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. It runs 77 tests. Tier 0's 30: the task set (300 tasks, the split, rows on every database), the reward (gold, format, row order, wrong answers), every cheat, the read-only and `ATTACH` defences, the time limit, the `run_sql` tool and a scripted multi-turn episode, pass-rate arithmetic, and agreement between the Harbor verifier and the reward. Tier 1's (`tests/test_tier1.py`, plus the starter import checks): zero advantage for a group whose rewards are all equal (also 0.9, whose mean rounds in floating point) and zero gradient from it; the loss with and without TIS against hand-worked values; the mismatch estimates; the token log-probabilities against a full log-softmax; tool-call parsing and the tool-result text against the chat template; the token mask of a two-turn episode; the reward of a reply being the same in the training loop, in evaluation and in Harbor's verifier; the sigmoid fit recovering its own curve and its prediction never being overwritten; the checks of steps 6 to 9 and 11 on made-up curves; and the loop on a tiny random model: a synchronous run (its parts add up, its mismatch is near zero, it writes the prediction at 30%), a run stopped after one step and resumed (each step logged once, the clock carried over), a run with a lag of 2, an update that raises the rewarded reply's probability, a two-turn episode whose log-probabilities line up with the trainer's, and an update with nan in it being skipped. With `FLAB_CODE=starter` the 26 tests that need a TODO piece fail as intended. The `vf-validate` and Docker checks are steps 2 and 5, not tests.

## Results

Everything here is from `results/`, run on an Apple M1 Pro with 16 GB, macOS, Python 3.12.13, except step 3's API runs, which ran on an M5 Pro with 48 GB.

Step 3, Qwen3-1.7B 4-bit (`results/step3_local.json`), 120 tasks (40 per level), 4 samples each, temperature 0.7, no thinking:

| Condition | Mean pass rate | Easy | Medium | Hard | Tasks with a pass rate from 0.2 to 0.8 |
|---|---|---|---|---|---|
| single turn | 0.590 | 0.963 | 0.606 | 0.200 | 24 of 120 |
| multi turn with `run_sql` | 0.206 | 0.275 | 0.181 | 0.163 | 45 of 120 |

What I read from it:
- The levels are ordered as intended for the single-turn case, but the band is narrow: most easy tasks are solved every time and most hard ones are not solved by a 1.7B model, so only a fifth of the tasks are informative for GRPO. A larger share would need an easier "hard" level or a weaker/stronger model; I did not tune the templates against this result.
- The multi-turn pass rate is much lower than single-turn. I did not find out why beyond one fix: my first prompt let the model answer with the result of its test query, and I changed the prompt to say the final reply must be the query. After that fix it is still 0.206. I did not look at the transcripts further, so I cannot say whether the cause is the 4-bit model, its tool-calling format, or the 6-turn limit. Treat the multi-turn number as a property of this setup, not of multi-turn SQL.
- Each pass rate comes from 4 samples, so it can only be 0, 0.25, 0.5, 0.75 or 1; the 0.2 to 0.8 band therefore means 0.25 to 0.75. Counting the same samples again with a different seed would move some tasks across the band.
- 22,075 output tokens for the single-turn run took 223 s and 72,156 for the multi-turn run took 784 s on this Mac.

Step 3 with two API models (`results/step3_api_gpt-4o-mini.json`, `results/step3_api_gpt-4.1-mini.json`), the same 120 tasks, 4 samples each, temperature 0.7:

| Model, condition | Mean pass rate | Easy | Medium | Hard | Tasks with a pass rate from 0.2 to 0.8 | Cost |
|---|---|---|---|---|---|---|
| `gpt-4o-mini`, single turn | 0.927 | 1.000 | 1.000 | 0.781 | 10 of 120 | $0.025 |
| `gpt-4o-mini`, multi turn | 0.915 | 1.000 | 1.000 | 0.744 | 11 of 120 | $0.073 |
| `gpt-4.1-mini`, single turn | 0.983 | 1.000 | 1.000 | 0.950 | 0 of 120 | $0.067 |
| `gpt-4.1-mini`, multi turn | 0.981 | 1.000 | 1.000 | 0.944 | 6 of 120 | $0.201 |

I chose these two because they are cheap and take the temperature and `max_tokens` the code sends. `claude-haiku-5-5` takes no temperature. For the GPT-5 family, [LiteLLM 1.115.0](https://github.com/BerriAI/litellm/blob/v1.115.0/litellm/llms/openai/chat/gpt_reasoning_transformation.py) renames `max_tokens` to `max_completion_tokens` and accepts a temperature other than 1 only when the reasoning effort is none; `gpt-5.4-mini` is a reasoning model in its price table, so the request would not be the one the code means to send. What I read from it:
- For both models the easy and medium tasks are solved every time, and every task in the 0.2 to 0.8 band is a hard one. So for a model of this strength my difficulty levels separate only at the top, and the calibration keeps 0 to 11 tasks of 120, against 24 to 45 for Qwen3-1.7B. The band depends on the model being trained, which is the course's point: the 1.7B model fails most hard tasks (and most tasks when it has the tool), while these two solve every easy and medium task and most hard ones.
- Unlike Qwen3-1.7B, neither model does much worse with the tool: `gpt-4o-mini` drops from 0.927 to 0.915 (0.781 to 0.744 on hard tasks), and that gap is no larger than the change between two runs on the same first 60 tasks (`dev_runs.json`: 0.917 multi turn in the first run). That fits the guess that the local model's low multi-turn score comes from the model (4-bit, its tool-calling format, or the 6-turn limit), not from the environment, but I did not test it.
- One run each, 4 samples per task. The cost is the token counts times the prices I set in `FLAB_PRICE_IN` and `FLAB_PRICE_OUT`, OpenAI's list prices from LiteLLM 1.115.0's price table ($0.15 and $0.60 per million input and output tokens for `gpt-4o-mini`, $0.40 and $1.60 for `gpt-4.1-mini`); the calls went through a gateway (see `NOTES.md`). A first run on the default 60 tasks cost $0.18 and is summarised in `results/dev_runs.json`.

Not run: training, and everything in Tier 1 and Tier 2.

The result files are `step1_tasks.json`, `step2_validate.json`, `step3_local.json`, `step3_api_gpt-4o-mini.json`, `step3_api_gpt-4.1-mini.json`, `dev_runs.json`, `step4_redteam.json` and `step5_harbor.json`.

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
