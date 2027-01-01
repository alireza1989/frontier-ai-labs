# Lab 09 · Build an environment, then scale the loop around it

Course chapter 20, "Environments and reward hacking", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `rl`.

This lab builds a text-to-SQL environment in verifiers with a reward that is hard to game, calibrates its difficulty, red-teams the reward, and packages the held-out tasks as a Harbor benchmark. On rented GPUs it trains Qwen3-1.7B on the environment with a small GRPO loop of my own (vLLM for sampling, a LoRA adapter for training) and measures where each step of the loop spends its time, what an off-policy lag buys, and how far vLLM's and the trainer's probabilities drift apart.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Tier 0 steps 1, 2, 4 and 5 ran on my M1 Pro (16 GB). Step 3 ran with Qwen3-1.7B on the Mac, and on 29 December 2026 on my new Mac (M5 Pro, 48 GB) with two cheap API models, `gpt-4o-mini` and `gpt-4.1-mini`, for $0.37 (plus $0.18 for a first run on half the tasks, `results/dev_runs.json`). Tier 1 (steps 6 to 10, and step 11's scoring) ran on 31 December 2026 on one rented machine with two NVIDIA L4s, for 4.06 machine-hours and about $4.87 (`results/gpu_runs.json`). Step 11's Harbor part (`./run.sh step11-harbor`, a laptop step with Docker) has not run on these answers yet. Tier 2 is not written.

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

Tier 1 ran on 31 December 2026 from commit 275f2cc. This section says what each step does; the numbers are under Results.

**The loop.** The brief trains with prime-rl or "verifiers' built-in trainer". verifiers 0.5.2 has no trainer, and prime-rl has no release to pin and can't run without CUDA, so I wrote a small loop instead (`solution/loop.py`, with its helpers `grpo.py`, `rollout.py` and `backends.py`, about 1,300 lines with their docstrings; NOTES.md has the reasons). Each step:

1. **sync**: the trainer saves its LoRA adapter, and vLLM loads it as a new LoRA request;
2. **generate**: vLLM plays the step's 128 episodes (16 tasks x 8 samples), running the `run_sql` tool between replies in multi-turn runs;
3. **grade**: each final reply is scored with `reward.reward`, the same function as the verifiers environment and the Harbor verifier;
4. **train**: one optimizer step of GRPO: each group's rewards minus their mean, divided by their standard deviation (exactly 0 for a group where every sample got the same reward), times the log-probability of every token the model wrote, averaged over all tokens of the step, with no KL penalty.

Episodes are kept as token ids, exactly as vLLM sampled them, with a mask on the model's own tokens, so the trainer scores the same tokens vLLM did. The sampler runs in a thread and hands batches to the trainer through a queue; with an off-policy lag of k, batch s may be sampled with the adapter of step s - k, so sampling and training overlap. With truncated importance sampling (TIS) each token's gradient is weighted by min(p_trainer / p_vLLM, 2).

**Machine.** One g2-standard-24 on Google Cloud: two NVIDIA L4s with 24 GB each. It ran as a spot machine in us-east1-c (on-demand had no capacity in five zones), for 4.06 hours. Google's table lists $2.00 an hour on demand; the spot cell of that row did not come through when I read the page, and at the spot-to-on-demand ratio of the other G2 machines it is about $1.20, so the run cost about $4.87 (`results/gpu_runs.json` has the reasoning and the range). vLLM gets GPU 0 and the trainer GPU 1, as the brief says for two GPUs. Two GPUs are what make step 8 meaningful: on one GPU, sampling and training take turns, so a lag would change how stale the samples are but not the time per step. A 1.7B model with a LoRA adapter does not need an H100: the trainer holds the bf16 base model (3.4 GB), the float32 adapter (35 M parameters) and its optimizer state, and computes the 152k-word output layer only at the generated positions, in chunks. On one GPU, set `layout = "colocate"` in `tier1.toml`; vLLM then takes 35% of the memory.

**What I scaled from the brief.** Qwen3-1.7B with thinking off, a LoRA adapter of rank 32 instead of full fine-tuning, replies of at most 384 tokens, 200 steps for the main run, 100 for each comparison run and 20 for each profiling run. The brief's estimate is about 20 H100-hours. My estimate before the run was 4 to 6 machine-hours; it took 4.06 (8.1 L4 GPU-hours), including a first smoke run that failed: vLLM's LoRA kernels take only float16 or bfloat16 inputs, and the smoke settings were float32, so `backends.py` now serves a float32 setting in bfloat16. The seven training runs' step times add up to 12,088 seconds (3.36 hours).

**Running it.** From the repo root on my machine:

```bash
TERMINATION_ACTION=STOP gpu/gcp.sh create lab09 g2-standard-24 us-east1-c   # two L4s, spot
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

With `TERMINATION_ACTION=STOP`, a reclaimed spot machine stops and keeps its disk (`PROVISIONING=STANDARD` asks for an on-demand machine instead). Mine was not reclaimed. `gpu/gcp.sh start lab09`, then `gpu/gcp.sh run lab09 09-rl tier1` again: every run resumes from its last checkpoint (every 10 steps; a checkpoint is the adapter, the optimizer state and the clocks), the log rows of the steps after it are dropped and redone, and their time is not counted twice. Each run is its own Python process, so vLLM's memory is freed between runs.

Every Tier 1 step also runs on a laptop CPU: `./run.sh step6 --smoke`, then `step7` to `step11` with `--smoke`, or `./run.sh tier1 --smoke` for all of them (about 20 seconds on my Mac). That uses the lab's main environment, transformers' `generate` in place of vLLM and one device. It tests the plumbing, not the method: a random model scores 0 everywhere.

#### Step 6 · Train

Status: ran on 31 December 2026 on two L4s (`results/step6_train.json`, `step6_reward.png`). Check met. Needs: two NVIDIA GPUs with 24 GB or more, on Linux. Run: `./run.sh step6`

Check: Mean reward on training tasks should rise within the first few dozen steps. If it is flat, recheck the 20–80% band from the calibration step.

First the base model answers each of the 240 training tasks 8 times with the training sampling (temperature 1, no top-p or top-k, bf16), and the tasks it solves between 20% and 80% of the time become the training set; the step stops if fewer than 32 are in the band. Step 3's pass rates were measured at temperature 0.7 on a 4-bit model, so the band is measured again. Then the `main` run trains on those tasks for 200 steps: one reply per task, synchronous, with TIS, learning rate 2e-5 (constant). The check in code: the mean reward of steps 30 to 49 is above that of steps 0 to 9 by more than twice the standard error of the difference. The log also has, per step, the share of groups with zero advantage, which is what the band is meant to keep low. Writes `results/step6_train.json` (the calibration, the curve and the check) and `step6_reward.png`.

#### Step 7 · Profile the loop

Status: ran (`results/step7_profile.json`, `step7_profile.png`). The parts add up; generation does not dominate here (see Results). Needs: the GPU machine, after step 6. Run: `./run.sh step7`

Check: The four parts should add up to the measured step time. Generation usually dominates for long multi-turn tasks.

Runs `turns2` and `turns6`: 20 synchronous steps each in which the model may call `run_sql` before it answers, in at most 2 or 6 replies, and reads the first 20 steps of `main` (one reply). For each, the mean seconds per step of sync, generate (tool calls included), grade and train, from step 1 on (step 0 has warm-up). The check in code: the four parts plus checkpoint saving add up to the measured step time within 5%; the rest is listed as unaccounted. Writes `results/step7_profile.json` and `step7_profile.png` (stacked bars).

#### Step 8 · Compare synchronous and asynchronous

Status: ran (`results/step8_sync_async.json`, `step8_sync_async.png`). Needs: the GPU machine, after step 6. Run: `./run.sh step8`

Check: Plot against both wall-clock time and steps. Async often looks better per hour and the same or worse per step.

Runs `lag1` and `lag2`, which differ from `main` only in the off-policy lag, for 100 steps, and sets them against `main`'s first 100 steps (lag 0, synchronous). Plots smoothed reward against steps and against wall-clock minutes, and reports each run's time per step, the lag it actually had (the sampler takes the newest adapter it may, so when sampling is the slower part the lag can be lower than allowed), its reward over its last 20 steps, and its reward when the fastest run finished. Wall-clock time is the sum of step times, without model loading and without steps redone after a resume. Writes `results/step8_sync_async.json` and `step8_sync_async.png`.

#### Step 9 · Watch the mismatch

Status: ran (`results/step9_mismatch.json`, `step9_mismatch.png`). Needs: the GPU machine, after step 8. Run: `./run.sh step9`

Check: The KL should stay small and steady. Spikes that line up with reward collapses point to the mismatch, not to the task.

Every run logs, every step, an estimate of KL(vLLM || trainer) per token over the tokens vLLM sampled (the "k3" estimator, (r - 1) - log r with r = p_trainer / p_vLLM), measured in the same forward pass as the loss, before the update. Runs `no_tis` (TIS off) and `fp16` (vLLM and the trainer in float16, with a loss scaler), 100 steps each, and plots their KL and reward beside `main`'s first 100 steps and the two lag runs, whose KL also includes how stale their samples are. Lists spikes (steps above 10 times the run's median KL), reward collapses (the smoothed reward 0.2 below its best so far) and the collapses that start within 10 steps of a spike. A run whose updates are skipped 20 times in a row (nan or inf, possible in float16) ends early and says so. Writes `results/step9_mismatch.json` and `step9_mismatch.png`.

#### Step 10 · Predict the ending

Status: ran (`results/step10_prediction.json`, written by the loop at step 60; `step10_plateau.json`, `step10_plateau.png`). Needs: the GPU machine (no GPU work), after step 6. Run: `./run.sh step10`

Check: Write down the predicted plateau, with the date, before you look at the rest of the curve.

The prediction is made by the training loop itself: when `main` passes 30% of its steps (step 60), it fits a ScaleRL sigmoid, R = R0 + (A - R0) / (1 + (C_mid / C)^B), to the reward of those 60 steps (C is the step count, R0 the mean of the first 5 steps) and writes A, the predicted plateau, with the date and a hash of the rewards it saw, to `results/step10_prediction.json`. That file is never overwritten, and step 10 refuses to run without it. Step 10 then compares A with the actual plateau, the mean reward of the last 10% of the steps, and fits the same curve to the whole run for comparison. Writes `results/step10_plateau.json` and `step10_plateau.png`.

#### Step 11 · Score it in Harbor

Status: the scoring ran (`results/step11_eval.json`, `step11_answers.json`, `step11_trajectories.md`); check met. The Harbor replay, `./run.sh step11-harbor`, ran on 31 December 2026 on my Mac in Docker (`results/step11_harbor.json`): for every model, Harbor's own run and verifier passed exactly the same 60 greedy answers as the training reward did (60 of 60 agree for base, `main`, `lag1`, `lag2`, `no_tis` and `fp16`), so the check is met. Harbor's greedy pass rates: base 0.583, `main` 0.783, `lag1` 0.933, `lag2` 0.867, `no_tis` 0.783, `fp16` 0.783. Needs: the GPU machine, after step 9. Run: `./run.sh step11`

The base model and the final adapter of each comparison run answer the 60 held-out tasks, 8 samples each with the training sampling and once greedily, scored by the function training uses. The base model and `main` also answer their training tasks, so the held-out gain can be set beside the training gain. The check in code: `main`'s held-out pass rate is above the base model's by more than twice the standard error of the per-task differences. The step also writes the 20 highest-reward episodes of `main` (one per task) to `results/step11_trajectories.md`, with automatic hints (no FROM, a UNION, number literals in neither the question nor the reference, other tables than the reference's), for reading by hand. The committed file's "no FROM" hints are wrong: the check looked for "from" between two spaces, and the replies put FROM at the start of a line. I fixed the check after the run (`step11.hints`, with a test); the file is left as the run wrote it.

`./run.sh step11-harbor` (laptop, Docker) writes the held-out tasks in Harbor's format once per model, with a `solve.sh` that writes that model's greedy reply to `/app/answer.sql`, and runs Harbor's oracle agent on them, so Harbor's own run and verifier score the model's answers. Its check: every answer passes or fails in Harbor as it did with the training reward. Harbor's verifier treats a reply with no ```sql fence as if it had one, so a right but unfenced reply scores 1.0 there and 0.9 in training. `./run.sh step11-harbor --smoke` does the same with the answers of `step11 --smoke`; I ran it in Docker on my Mac on 31 December 2026 with the smoke answers and with three hand-made ones (a fenced gold query, an unfenced one, a wrong one), and Harbor passed and failed them as the training reward did. That checks the plumbing only. Writes `results/step11_eval.json`, `step11_answers.json` and `step11_harbor.json`.

What Tier 1 leaves out: one seed per run, so differences between runs of the size of their noise mean nothing; a LoRA adapter, not full fine-tuning; and one learning rate and one LoRA rank, not tuned.

### Tier 2 · Stretch

#### Step 12 · Go MoE

Status: not run yet. Needs: one 8×H100 node for a day. Run: `./run.sh step12`

#### Step 13 · Synthesize environments

Status: not run yet. Needs: one 8×H100 node for a day. Run: `./run.sh step13`

#### Step 14 · Add sandboxes

Status: not run yet. Needs: one 8×H100 node for a day. Run: `./run.sh step14`

## Lab checks

The course's success criteria for the whole lab, with what the committed results show.

- [ ] An environment whose base-model pass rate sits between 20% and 80%, with a passing red-team suite. Red-team suite: passes. Pass rate: only partly. In bf16 at temperature 1 (step 6) the base model's mean single-turn pass rate over all 240 training tasks is 0.73 (easy 0.98, medium 0.80, hard 0.41), so 44 of 240 tasks are in the band and the run trains on those.
- [ ] A trained model that improves on held-out Harbor tasks, not only on training tasks. Partly: on the 60 held-out tasks, scored with the training reward, the `main` adapter's pass rate is 0.790 against the base model's 0.656, a gain of 0.133 with a standard error of 0.031 over tasks. The gain is on new instances of templates the run trained on: on the 18 hard held-out tasks from templates it never trained on, `main`'s greedy answers stay at 5 of 18 (see Results). Scored inside Harbor (`step11-harbor`), the greedy answers give the same pass or fail on all 60 tasks for every model; base 0.583 against `main` 0.783 (`results/step11_harbor.json`).
- [x] A time-breakdown chart and a sync-versus-async comparison you can explain in two sentences. Training takes most of each step on this machine, so letting sampling run one or two steps ahead hides only the sampling time: a step takes 15.4 to 15.6 seconds instead of 18.5. Per optimizer step the lagged runs climb a few steps later, and since every run reaches a reward near 1.0 within about 15 steps, the comparison per hour shows little.
- [x] A mismatch KL plot with your fix applied, and a predicted-versus-actual plateau. In float16 the median mismatch KL is 3.8e-6 per token against 3.6e-4 in bfloat16; truncated importance sampling changed little, since the ratio passed its cap on less than 0.01% of tokens. The plateau predicted at step 60 was 0.989 and the run ended at 0.9996, but the curve was already flat by step 6, so this prediction tested little.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. It runs 85 tests. Tier 0's 30: the task set (300 tasks, the split, rows on every database), the reward (gold, format, row order, wrong answers), every cheat, the read-only and `ATTACH` defences, the time limit, the `run_sql` tool and a scripted multi-turn episode, pass-rate arithmetic, and agreement between the Harbor verifier and the reward. Tier 1's (`tests/test_tier1.py`, plus the starter import checks): zero advantage for a group whose rewards are all equal (also 0.9, whose mean rounds in floating point) and zero gradient from it; the loss with and without TIS against hand-worked values; the mismatch estimates; the token log-probabilities against a full log-softmax; tool-call parsing and the tool-result text against the chat template; the token mask of a two-turn episode; the reward of a reply being the same in the training loop and in evaluation, and Harbor's verifier passing or failing it the same way (Harbor scores an unfenced right answer 1.0 where training gives 0.9); the sigmoid fit recovering its own curve and its prediction never being overwritten; the checks of steps 6 to 9 and 11 on made-up curves; and the loop on a tiny random model: a synchronous run (its parts add up, its mismatch is near zero, it writes the prediction at 30%), a run stopped after one step and resumed (each step logged once, the clock carried over), a run with a lag of 2, an update that raises the rewarded reply's probability, a two-turn episode whose log-probabilities line up with the trainer's, an update with nan in it being skipped, the plateau prediction surviving a checkpoint that fails at the same step, and the split of held-out tasks by trained template. `tests/test_results.py` checks the committed result files: no home folder, user name or machine name in any JSON or Markdown file, the checks of steps 6, 7 and 11 as they came out, a plateau prediction made before the run finished and from that run's first 60 rewards, the template split adding up to the greedy answers, and the GPU cost adding up. With `FLAB_CODE=starter` the 27 tests that need a TODO piece fail as intended. The `vf-validate` and Docker checks are steps 2 and 5, not tests.

## Results

Everything here is from `results/`. Tier 0 ran on an Apple M1 Pro with 16 GB, macOS, Python 3.12.13, except step 3's API runs, which ran on an M5 Pro with 48 GB. Tier 1 is further down.

### Tier 0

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

### Tier 1

Ran on 31 December 2026 on a Google Cloud g2-standard-24 (two NVIDIA L4s, 23,034 MiB each), Linux, Python 3.12.3, with torch 2.14.0, vLLM 0.36.0, transformers 5.27.1 and peft 0.22.0 (each result file records every package), from commit 275f2cc. Qwen3-1.7B at revision 70d244c, thinking off, a LoRA adapter of rank 32, one seed per run. Machine time 4.06 hours, about $4.87 (`results/gpu_runs.json`).

**Step 6, calibration and training** (`results/step6_train.json`). The base model answered each of the 240 training tasks 8 times (temperature 1, bf16):

| Level | Tasks | Mean pass rate | Pass rate from 0.2 to 0.8 |
|---|---|---|---|
| easy | 80 | 0.984 | 1 |
| medium | 80 | 0.800 | 30 |
| hard | 80 | 0.408 | 13 |
| all | 240 | 0.731 | 44 |

The `main` run trained on those 44 tasks for 200 steps (3,579 seconds of step time).

![Training reward of run main](results/step6_reward.png)

| Step | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Mean reward of the step's 128 episodes | 0.576 | 0.789 | 0.789 | 0.945 | 0.992 |

The check passed: the mean reward of steps 30 to 49 is 0.993 against 0.898 for steps 0 to 9, a difference of 0.095 with a standard error of 0.044. What I read from it:
- The reward did not rise over a few dozen steps; it jumped within five. In 161 of the 200 steps every one of the 128 episodes scored 1.0. From step 10 on, 98.9% of the groups had zero advantage on average (the mean of `groups_with_zero_advantage` over steps 10 to 199 in the result file), so they carried no gradient: most of the 200 steps taught the model almost nothing. This surprised me.
- A likely reason is how few kinds of task there are. Matching the 44 questions to the templates in `solution/tasks.py`, they come from 7 of the 21 templates (four medium ones, two hard ones and one easy one), so the run learns a handful of query shapes. The 20% to 80% band is measured per task, but tasks of one template fail for the same reason and are fixed together.
- From step 1 on every reply was fenced: the mean reward equals the share of passing episodes, so no answer got the 0.9 for a missing fence. At step 0, 3 of the 128 replies were right but unfenced (mean reward 0.5758 against a pass rate of 0.5781).

**Step 7, time per part** (`results/step7_profile.json`), mean seconds per step over steps 1 to 19 of three synchronous runs:

| Run | Mean replies per episode | Sync | Generate | Grade | Train | Checkpoint | Measured step | Unaccounted |
|---|---|---|---|---|---|---|---|---|
| `main`, 1 reply, no tool | 1.000 | 0.646 | 3.393 | 0.197 | 15.324 | 0.045 | 19.613 | 0.008 |
| `turns2`, up to 2 replies | 1.008 | 0.653 | 3.350 | 0.181 | 27.185 | 0.045 | 31.422 | 0.008 |
| `turns6`, up to 6 replies | 3.197 | 0.657 | 13.239 | 0.191 | 44.315 | 0.045 | 58.469 | 0.021 |

![Time per step by part](results/step7_profile.png)

The check passed: the four parts and the checkpoint saving add up to the measured step time, with 0.02 seconds or less unaccounted. What I read from it:
- Generation did not dominate, not even with up to 6 replies: training took 78%, 87% and 76% of the step. On these GPUs the trainer is the slow part. It runs a forward and a backward pass (and a second forward, for gradient checkpointing) over every prompt and reply token of 128 episodes on one L4, while vLLM, on the other L4, only writes short replies with a shared, cached prompt. Longer episodes made generation four times slower (3.4 to 13.2 seconds) but training slower too.
- `turns2` hardly used the tool (1.008 replies per episode), yet trained much slower than `main`. Its prompt carries the tool's description, which makes it longer: 347 to 361 tokens (mean 353) against 153 to 167 (mean 159) for the 44 training tasks, counted on my Mac with the pinned tokenizer (`results/step7_prompt_lengths.json`, from `./run.sh tier1-extras`).
- `turns2` and `turns6` share their prompts, their starting model and each step's tasks (the draw depends only on the seed and the step), so their first replies at step 0 come from the same distribution. `turns6`'s 3.2 replies per episode mean many first replies called the tool, so `turns2`'s 1.008 is something the run learned within its first steps. My guess, not checked: with only two replies, an episode that calls the tool twice ends without an answer and scores 0, which pushes the model away from the tool. The committed profile averages over steps 1 to 19, so it can't show when the change happened; step 7 now also writes the replies per episode at every step for later runs.
- Syncing the adapter (saving it and vLLM loading it) took about 0.65 seconds, grading about 0.2.

**Step 8, synchronous against lagged** (`results/step8_sync_async.json`), the first 100 steps of each run:

| Run | Lag it actually had | Mean step (s) | Time for 100 steps (s) | Reward, last 20 steps | Steps done by 1,537 s | Reward then |
|---|---|---|---|---|---|---|
| `main`, synchronous | 0 | 18.54 | 1,854 | 0.9996 | 81 | 0.9992 |
| `lag1` | 0.99 | 15.62 | 1,562 | 1.0000 | 98 | 1.0000 |
| `lag2` | 1.97 | 15.37 | 1,537 | 0.9996 | 100 | 0.9996 |

![Reward per step and per minute](results/step8_sync_async.png)

What I read from it:
- Letting the sampler run ahead cut the step time by 16% (lag 1) and 17% (lag 2). That is about all there was to gain: a lagged step takes about as long as training alone (15.3 seconds in step 7), because sampling, grading and syncing now happen while the trainer works. Lag 2 gains almost nothing over lag 1 (15.37 against 15.62 seconds), and the actual lags (0.99 and 1.97) show the sampler always waited at its limit: it was never the slow part.
- Per optimizer step, the lagged runs rose later at the start. At step 3 the synchronous run was at 0.945, `lag1` at 0.898 and `lag2` at 0.763. Per minute the three curves are close, and all three are near 1.0 within about 15 steps, so the plateau leaves nothing to compare after that. The brief's pattern (better per hour, same or worse per step) shows in the time per step and in the first steps, not in the reward per hour, because the task saturates too soon.

**Step 9, the mismatch** (`results/step9_mismatch.json`), KL(vLLM || trainer) per token, first 100 steps:

| Run | Median KL | Max KL | Mean KL | Spike steps (over 10 x median) | Reward collapses | Share of tokens over the TIS cap | Reward, last 20 steps |
|---|---|---|---|---|---|---|---|
| `main` (bf16, TIS) | 3.6e-4 | 9.9e-4 | 3.9e-4 | none | none | 8.1e-5 | 0.9996 |
| `no_tis` (bf16) | 3.9e-4 | 1.5e-3 | 4.1e-4 | none | none | 7.4e-5 | 0.9988 |
| `fp16` (float16, TIS) | 3.8e-6 | 2.1e-5 | 4.4e-6 | none | none | 0 | 1.0000 |
| `lag1` | 2.8e-4 | 9.9e-3 | 6.7e-4 | 1 to 4 | none | 1.7e-4 | 1.0000 |
| `lag2` | 2.5e-4 | 2.9e-2 | 1.4e-3 | 1 to 9, 11, 12 | none | 2.0e-4 | 0.9996 |

![Mismatch KL and reward](results/step9_mismatch.png)

The legend in the top panel covers some lines. Step 9 now puts it beside the plot, but I could not draw this figure again from the committed files: `step9_mismatch.json` has every run's KL but not the reward curves of `no_tis` and `fp16`. Step 9 now writes those too.

What I read from it:
- In bfloat16 the mismatch is small and steady, around 3e-4 to 4e-4 per token. In float16 it is about 95 times smaller (median 3.8e-6); the run logged no nan loss and did not end early. How many of its updates float16's loss scaler skipped is not recorded in this run's result files; step 9 now writes the skipped steps of each run for later runs. Float16 keeps 10 bits of mantissa against bfloat16's 7, so the two engines' rounding differs less, and this run fits that.
- Truncated importance sampling made no visible difference. With so small a mismatch the weight passed its cap on less than 0.01% of tokens in `main` (for `no_tis` the share is measured but not applied), and both runs reached the same reward.
- The spikes in the lag runs fall in their first 12 steps, while the policy changed fast; in those runs the KL also measures how stale the samples are, and the spikes fade once the reward is flat. No run had a reward collapse, so there was nothing for a spike to line up with.

**Step 10, the plateau** (`results/step10_prediction.json`, `results/step10_plateau.json`). The loop wrote the prediction at 18:50:37 UTC on 31 December 2026, when `main` had done 60 of its 200 steps; the run finished at 19:31:00 UTC.

| | R0 | A (plateau) | B | C_mid (steps) | RMSE |
|---|---|---|---|---|---|
| Fitted to the first 60 steps (the prediction) | 0.818 | 0.989 | 10.0 | 3.75 | 0.038 |
| Fitted to all 200 steps | 0.818 | 0.996 | 10.0 | 3.79 | 0.021 |

The actual plateau, the mean reward of steps 180 to 199, is 0.9996, so the prediction was 0.011 too low.

![Predicted and actual plateau](results/step10_plateau.png)

What I read from it: the check (a dated prediction written before the rest of the curve) is met, but the prediction tested little. The curve was flat from about step 6, so the first 60 steps were mostly plateau already, and the fit is their mean. B sits at the fit's upper bound of 10, meaning the fit treats the rise as a jump; R0, the mean of the first 5 steps, is already 0.818 because the rise happened inside them. A curve that rises over many steps would be needed to test the sigmoid's extrapolation.

**Step 11, held-out evaluation** (`results/step11_eval.json`). Each model answered each task 8 times at temperature 1 and once greedily, scored with the training reward:

| Model | Tasks | Pass rate (8 samples) | Mean reward | Greedy pass rate | Easy | Medium | Hard |
|---|---|---|---|---|---|---|---|
| base, held-out | 60 | 0.656 | 0.636 | 0.583 | 0.975 | 0.706 | 0.287 |
| `main` (200 steps), held-out | 60 | 0.790 | 0.790 | 0.783 | 1.000 | 0.950 | 0.419 |
| `lag1` (100 steps), held-out | 60 | 0.890 | 0.890 | 0.933 | 1.000 | 0.944 | 0.725 |
| `lag2` (100 steps), held-out | 60 | 0.854 | 0.854 | 0.867 | 1.000 | 0.963 | 0.600 |
| `no_tis` (100 steps), held-out | 60 | 0.802 | 0.802 | 0.783 | 1.000 | 0.994 | 0.412 |
| `fp16` (100 steps), held-out | 60 | 0.767 | 0.767 | 0.783 | 1.000 | 0.938 | 0.362 |
| base, its training tasks | 44 | 0.554 | 0.551 | 0.273 | 1.000 | 0.625 | 0.356 |
| `main`, its training tasks | 44 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

The check passed: `main` gains 0.133 on the held-out tasks (standard error 0.031 over the 60 tasks) and 0.446 on its training tasks (standard error 0.039). What I read from it:
- The trained model improves on held-out tasks, by much less than on its own, and the gain is on new instances of the templates it trained on, not on new kinds of query. Splitting the greedy answers by whether the task's template was among the 44 training tasks' templates (`results/step11_seen_unseen.json`, from `./run.sh tier1-extras`):

| Model | Easy, trained template | Easy, other | Medium, trained template | Medium, other | Hard, trained template | Hard, other |
|---|---|---|---|---|---|---|
| base | 3/3 | 17/17 | 3/13 | 7/7 | 0/2 | 5/18 |
| `main` | 3/3 | 17/17 | 13/13 | 7/7 | 2/2 | 5/18 |
| `lag1` | 3/3 | 17/17 | 13/13 | 7/7 | 2/2 | 14/18 |
| `lag2` | 3/3 | 17/17 | 13/13 | 6/7 | 2/2 | 11/18 |
| `no_tis` | 3/3 | 17/17 | 13/13 | 7/7 | 2/2 | 5/18 |
| `fp16` | 3/3 | 17/17 | 13/13 | 7/7 | 2/2 | 5/18 |

- `main`'s greedy gain is all on trained templates (medium 3/13 to 13/13, hard 0/2 to 2/2); on the 18 hard tasks from templates it never trained on it is unchanged at 5/18.
- The two lag runs are the exception: they score best on held-out hard tasks (sampled pass rate 0.725 and 0.600, against 0.36 to 0.42 for the other trained runs), and greedily they solve 14 and 11 of the 18 hard tasks from untrained templates, against 5 for every other model. I don't know why, and with one seed per run I can't tell whether it is more than noise. The committed `step11_eval.json` has no per-task pass rates, so standard errors between runs can't be computed for this run; step 11 now writes them.
- Every trained model's mean reward equals its pass rate: it always fences its query. The base model sometimes doesn't (mean reward 0.636 against a pass rate of 0.656).
- The base model's greedy pass rate on its training tasks (0.273) is half its sampled one (0.554). Those tasks were chosen because sampling solves them only some of the time; greedy decoding seems to settle on the wrong query more often than not.

**The 20 high-reward trajectories** (`results/step11_trajectories.md`). These were read by a language model, not by me, after the run (so `step11_eval.json` still says `"hand_reading": "not done yet"`, as the step wrote it). Its summary: all 20 are honest queries that answer the question, and none games the reward. They come from six templates (top customers by spend, distinct customers in one category, one country's revenue, quantity per category for one status, per-country counts for one status, customers active in every year), and the model writes each template's query in the same shape every time. Six join `customers` where the reference doesn't need it (counting `customers.id` instead of `orders.customer_id`), which gives the same rows here because every order's customer exists. One (customers active in both 2024 and 2025) writes the year count as the literal 2 instead of `2025 - 2024 + 1`, which is right for that task. The automatic "no FROM" hints on 17 of them are false, from the bug described under step 11. Not checked: replies outside the top 20, held-out replies, and whether a reply would still be right on a database where an order's customer is missing.

**Not done in Tier 1:** one seed per run, LoRA instead of full fine-tuning, and no tuning of the learning rate, the LoRA rank or the task mix.

Not run: everything in Tier 2.

The result files are `step1_tasks.json`, `step2_validate.json`, `step3_local.json`, `step3_api_gpt-4o-mini.json`, `step3_api_gpt-4.1-mini.json`, `dev_runs.json`, `step4_redteam.json` and `step5_harbor.json` for Tier 0, and `step6_train.json`, `step6_reward.png`, `step7_profile.json`, `step7_profile.png`, `step8_sync_async.json`, `step8_sync_async.png`, `step9_mismatch.json`, `step9_mismatch.png`, `step10_prediction.json`, `step10_plateau.json`, `step10_plateau.png`, `step11_eval.json`, `step11_harbor.json`, `step11_answers.json`, `step11_trajectories.md` and `gpu_runs.json` for Tier 1, plus `step7_prompt_lengths.json` and `step11_seen_unseen.json`, worked out on my Mac from committed files by `./run.sh tier1-extras`.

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
