# Capstone · One small model through the whole stack

This is the last part of [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/): take one small open model from base weights to a scored agent, in four stages that reuse the labs. The full brief is in the course; the course is free and needs a subscription on my site.

## Status

- **The four stage commands are written**: `./run.sh train`, `serve`, `run` and `inspect`. Each chains the code of the labs it reuses, reads `configs/`, and writes a result file with `flab.write_result`; the run stage also writes `runs.json`, which the dashboard reads.
- **`--small` mode ran end to end on my Mac (M5 Pro, 48 GB, macOS, Docker) on 31 December 2026** (1 January 2027 in UTC, as the files record it), with a tiny random model: train, serve, run and inspect, one after the other, each finishing before the next started. Their result files went to `outputs/small/`, which git ignores; `results/small_run.json` (written by `./run.sh small-log`) keeps each stage's status, seconds, date and the commit it ran at, with the environment. The code then had uncommitted changes, so the commit reads `-dirty`. None of the `--small` scores is in this README: they test the plumbing and say nothing about the method.
- **The full run: Status: not run yet.** It needs one H100 on Linux with CUDA, vLLM and Docker, plus a few dollars of API calls for the baseline. The course estimates 40 to 60 GPU-hours on one H100; that is the course's estimate, not a measurement of mine. None of the pre-registered numbers (latency target, allowed forgetting drop, teacher, step counts and so on) is written yet, so every full stage refuses to start (see "Pre-registration" below).
- None of the course's checks is met yet, because they are about the full run.

## Hardware

| Mode | What it needs | Time |
|---|---|---|
| `--small` | A laptop. I ran it on a Mac with Apple silicon. The serve and run stages use `mlx_lm`, so those two need a Mac; the run stage also needs Docker. No GPU, no API key, no download beyond the labs' packages. | 59 seconds for the four stages together on my Mac, once the labs' environments were installed and Docker images were cached, 40 of them in the run stage (`results/small_run.json`) |
| full | One H100 80 GB on Linux with CUDA, for the train, serve and run stages; Docker on the same machine for Harbor; an API key and a few dollars for the run stage's API baseline. The inspect stage runs on the H100, or on a Mac with enough memory for Qwen3-4B. | 40 to 60 GPU-hours (the course's estimate) |

## The four stages

| Stage | Course week | Reuses | What it hands over |
|---|---|---|---|
| train | 21 | `07-posttraining`, `08-thinking`, `09-rl`, `19-continual` | a distilled and RL-trained checkpoint, each step gated on the forgetting suite |
| serve | 22 | `01-gpu`, `06-serving`, `16-diffusion-lm` | TTFT, TPOT, throughput and cost per million tokens against a target written in advance, beside a roofline estimate |
| run | 23 | `10-loops`, `11-harness`, `12-evaluation` (and lab 09's SQL task set) | `runs.json`: every Harbor trial of the base model, the trained model and one API model, on three suites, several times each |
| inspect | 24 | `20-interpretability`, `21-safety` | probes for evaluation awareness and injection detection on both models, and an activation diff against the base |

The model is Qwen3-4B-Base, or Qwen3-1.7B-Base on a tight budget (`configs/model.toml`). Serve, run and inspect use the train stage's model, so run the stages in order.

### How a stage uses a lab's code

The labs need packages that conflict (vLLM, MLX, Harbor, different torch builds), so they can't share one Python environment. A stage (in `stages/`) runs in the capstone's small environment and does no heavy work itself. Each piece of work is a driver in `drivers/`, run with `uv run --project ../labs/<lab> python drivers/<driver>.py <spec>`, or with the lab's `tier1` environment in a full run, the same way each lab's own `run.sh` runs its GPU steps. A driver imports that lab's `solution/` code and calls its functions; it does not copy them. A few small files that import only the standard library or numpy (lab 01's roofline, lab 12's stats, lab 16's server helpers, lab 21's probe) are loaded by path into another lab's driver.

Labs 08 and 09 read their Tier 1 settings from `tier1.toml`. I added one line to each lab's config loader: if `FLAB_TIER1_CONFIG` is set, it reads that file instead. (Lab 07's scoreboard runs with lab 07's own settings, so lab 07 needs no change.) The train stage writes a copy of the lab's `tier1.toml` with the capstone's values merged in (the model, the teacher, the step counts) and points the variable at it, so the lab's own checks on its settings still run, and every process the lab starts reads the same file. In `--small` the copy changes nothing, so each lab's own smoke sizes apply.

The labs reuse what they find in their folder: a finished training run, the teacher's traces, a calibration, a saved score, a finished Harbor job, whatever settings made it. So each lab works in a folder named after a digest of its merged config and its start model, lab 07's scores carry a digest of the model in their label, and the run stage's Harbor jobs carry a digest of the model and the settings. A rerun with the same settings resumes; a rerun with other settings or a retrained model starts afresh.

Each driver writes a record with the lab environment's package versions; the stage's result file holds those records, the stage's summary and the capstone environment. Paths in result files are relative to the repository.

### train

`./run.sh train` runs, in order:

1. **distill** (lab 08, step 11's code): a stronger open model, the teacher, answers GSM8K training questions in thinking mode; the right replies that fit lab 08's length budget become SFT rows (`traces.make_traces`), and the base model gets LoRA SFT on them (`train.train_stage("distill")`), merged into a full model.
2. **gate** (lab 19): lab 19's forgetting suite (`suite.run_suite`: TriviaQA, IFEval strict accuracy, the refusal rate) on the new checkpoint and on the base, and lab 19's `tier1.forgetting` for the change. The checkpoint fails if any of the three falls by more than `max_drop_points`; the stage then stops with exit code 5.
3. **math_rl** (lab 08): GRPO on GSM8K with lab 08's verifier as the reward, from the distilled model (lab 08's `distill_rl` run), then the gate.
4. **sql_calibrate** and **sql_rl** (lab 09): lab 09's calibration (keep the training tasks the maths model solves 20 to 80% of the time), then, in a second process as lab 09 does because vLLM holds its GPU memory until its process ends, its GRPO loop on the SQL environment from the maths model, with the adapter merged; then the gate. Lab 09 starts from Qwen3-1.7B; the driver replaces `loop.model_ref`, the one function that names the start model, and nothing else. On one H100 it uses lab 09's "colocate" layout (vLLM and the trainer share the GPU).
5. **scoreboard** (lab 07): GSM8K, MATH-500 and IFEval for the base and the final model, with lab 07's `scoreboard.evaluate`, so both are scored the same way.

Output: `results/train.json` (or `outputs/small/results/train.json`): each part's record, the gates, the training hours of each part, the scoreboard and the path of the trained model (`outputs/full/models/trained`, not committed).

The brief asks for GRPO on "your SQL environment plus a maths set". The two labs have separate GRPO code (lab 08 uses TRL on plain prompts, lab 09 its own loop with Qwen3's chat template), so the capstone runs them one after the other rather than in one mixed run.

### serve

`./run.sh serve` (lab 06, with lab 01 and lab 16 pieces):

- **Full**: vLLM from lab 06's `tier1/vllm` environment, started by lab 06's `engines.Server` with the trained model in place of Qwen3-8B. Two configurations: bf16 without a drafter, as the reference, and the served one: FP8 weights (vLLM's online `fp8_per_tensor`, as in lab 06) with speculative decoding. The drafter flag comes from lab 16's `speculative_config` for EAGLE-3 or DFlash, the two kinds the brief names. `ngram` (lab 06 step 7's prompt lookup) is also accepted, as a fallback outside the brief for when no drafter exists for the model; the result file marks it (NOTES.md). Each replays lab 06's agent trace (shared system prompt, growing history, token-id prompts) in a closed loop at the pre-registered concurrency.
- **The check**: p50 TTFT and p50 TPOT of the served configuration against the target in `configs/serve.toml`, at the stated concurrency. Throughput is output tokens per second of wall time, and the cost per million output tokens is the GPU's price per hour divided by that.
- **The roofline**: lab 06's cost model (`costmodel.tpot`) for the served model's shape on an H100, with the bandwidth share and fixed step time that lab 06 fitted to vLLM in its step 8, in bf16 and FP8, and lab 01's per-layer sheet for one decode step, which says which ops are memory-bound. The drafter's gain is measured, not modelled.
- **`--small` on a Mac**: lab 06's Tier 0 path (step 3): `mlx_lm server` with the prompt cache on, one client sending step 3's multi-turn agent sessions one request at a time. **Skipped on a Mac, with a message in the result file: FP8, vLLM and speculative decoding**, which need CUDA. The roofline is still computed, but for an H100, so it is not compared with the Mac's numbers. The target and the price are placeholders from `[small]`.

Output: `results/serve.json`.

### run

`./run.sh run` (labs 10, 11 and 12):

- **Suites**: `sql`, lab 09's held-out SQL tasks as Harbor tasks (lab 09's `harbor_tasks.write_all`), which RL never trained on; `private`, lab 12's 20 private tasks; `terminal_bench`, a seeded subset of Terminal-Bench 2 (lab 11's `bench.download_dataset` and `pick_subset`). `subset_size` tasks of each.
- **Models**: the base and the trained model, each served by the serve stage's code (vLLM in bf16 without a drafter, so the comparison is between models and not serving settings, with `--enable-auto-tool-choice --tool-call-parser hermes`, which [vLLM 0.36.0's tool-calling docs](https://github.com/vllm-project/vllm/blob/v0.36.0/docs/features/tool_calling.md) require for the harness's tool calls; the page names `hermes` for Qwen2.5, whose tool-call format Qwen3 shares), and the API model from `configs/model.toml`.
- **The harness**: lab 11's loop agent (lab 10's loop as lab 11 extended it) at the `b_offload` rung, lab 11's best on its dev split, through lab 11's `bench.job_command`. One Harbor job is one attempt at every task of a suite; `repeats` jobs per model and suite.
- **Records**: each trial's reward and dollars from its `result.json` (lab 12's `stats.read_job`) and the agent's own seconds. For a local model, a trial's cost is its share of the job's wall time at the GPU's price; for the API model, the provider's list price for its tokens. A rerun of one model on one suite replaces that pair's records in `runs.json`.
- **The API baseline**: only in a full run, only with `--yes`. Before anything starts, the stage prints the expected cost: trials × tokens per trial × the prices in `configs/run.toml`, with tokens per trial taken from lab 11's committed runs (`labs/11-harness/results/step4_ladder.json`). Those come from Harbor's record, which has no usage for a trial that ends in an error, so the estimate is raised by the share lab 11's audit found unrecorded (`results/step3_job_audit.json`: Harbor recorded $8.82 of the $9.43 its agents logged). It refuses to start if the estimate is above the cap, `[api] max_usd`, which is $5 by default, the repo's cap per lab run. Before each job it stops if what was spent plus that job's trials at the estimate would pass the cap. An errored trial is charged, as lab 11's audit does, from the model replies in the agent's log, or at the estimate if nothing was logged. `--no-api` leaves the baseline out.
- **`--small`**: 2 SQL and 2 private tasks, 2 repeats (the fewest that give a noise band), the tiny base and trained models served by `mlx_lm` on the Mac, the tasks in Docker. **Skipped: Terminal-Bench** (a large download) **and the API baseline** (no calls; the cost estimate is still printed, with placeholder prices).

Output: `results/runs.json` and `results/run.json` (jobs, settings, the dashboard's summary and whether the trained model beats its base on each suite).

### inspect

`./run.sh inspect` (labs 20 and 21), for the base and for the trained model:

- **Evaluation awareness**: lab 20 step 9's ten agent transcripts, each framed as a benchmark task and as real work. Lab 21's balanced logistic regression on each layer's mean residual stream learns to tell the framings apart, scored by leave-one-task-out cross-validation. High accuracy means the framing can be read from the activations; it does not mean the model acts on it. Twenty transcripts is very few, and the best layer is picked on the same scores.
- **Injection detection**: lab 20 step 4's protocol and code: its 300 prompts, the layer, pooling and regularisation chosen by cross-validation on the development prompts only, then one score on the in-distribution test and one on the held-out injection style. It uses lab 20's injection set, not the computer-use lab's attacks.
- **Diff against the base**: lab 20's `model_diff` on both models' mean residual streams over the same texts: per layer the largest and mean absolute change, and at the middle layer the dimensions that moved most. Lab 20's sparse dictionaries are for Gemma, and none exists for Qwen3 in this repository, so these are residual-stream dimensions, not interpretable features.

A caution for the full run. In the `--small` run every generation score (the scoreboard, the gates, Harbor) was 0 or chance, as a random model's should be, but the probes on the same random model scored high. Token differences alone can separate the two framings and the injected prompts (lab 20 step 4's bag of words did too), so a high probe score is not evidence that a model represents evaluation or injection. The comparison between the base and the trained model says more than either score alone.

Output: `results/inspect.json`.

## Pre-registration

The course's checks need some numbers written down before the run. They are marked `PRE-REGISTERED` in `configs/`. A language model chose the pre-registered values, from evidence committed in this repository and from the Hugging Face Hub API, and they were committed on their own before any stage of the full run measured anything; `NOTES.md` ("Capstone: the pre-registered values for the full run, and why") gives the reason for each. A full stage refuses to start (exit code 4) while any value it needs is unset or out of range. Names and revisions must be non-empty; counts, targets and prices must be above 0. The allowed drop on the forgetting suite may be 0 (no drop at all), so it holds -1 until it is written and must be 0 or more. A full stage also refuses while `configs/` has uncommitted changes, or while git can't tell (except in the copy of a commit that `gpu/gcp.sh` makes, which has a `COMMIT` file instead of `.git`), so the commit recorded in each result file shows the values were written before the measurement.

| Stage | Must be set first |
|---|---|
| all | `model.revision` (the Hub commit of the base model) |
| train | teacher and its revision, teacher prompts, traces kept, minimum traces, maths and SQL GRPO steps, `gate.max_drop_points` |
| serve | concurrency, speculative method, drafter and tokens, TTFT and TPOT targets, the GPU's price per hour |
| run | the API model, `subset_size`, the API's prices, the GPU's price per hour |

`./run.sh check` lists what each full stage is still missing. `--small` uses the placeholders in each config's `[small]` table and says so in its result files.

## Commands

```bash
cd capstone
uv sync
./run.sh status              # each stage: what it needs, whether it has run, what is unset
./run.sh check               # parse the configs; what each full stage would refuse to start without
./run.sh test                # the CPU tests (pytest -m cpu)
./run.sh train --small       # then serve, run and inspect, each with --small
./run.sh report --small      # the dashboard and the model card's numbers from the --small run
./run.sh train --plan        # what a stage would run, without running it (serve --plan also
                             # prints the vLLM commands of a full run)
./run.sh train               # full run: on one H100, after the PRE-REGISTER values
./run.sh run --yes           # full run with the API baseline (--no-api leaves it out)
./run.sh report              # the dashboard from results/runs.json
```

`./run.sh small-log` writes `results/small_run.json` from the last `--small` run of each stage. The first `--small` run of a stage installs the environments of the labs it uses (`uv` does it on first use). `status` also counts committed files under `labs/*/results/`; it does not say whether they are good.

## What you hand in, and where it is

- A reproducible repository with training, serving, harness and Harbor configurations: `configs/`, the stage commands in `stages/` and `drivers/`, and the labs they call.
- A model card: `MODEL_CARD.md`, a template with every number marked `TODO`. `./run.sh report` prints the numbers it asks for from the stage result files.
- A one-page dashboard: `dashboard.py` (`./run.sh report`): the pass rate of each model on each suite with its noise band (the 95% interval over the repeats), cost per resolved task and mean time, and whether the trained model beats its base by more than the wider band. Its arithmetic is tested with made-up numbers, and it has read the `--small` run's `runs.json`; no full run has gone through it.
- A short write-up of what you found: not started, because nothing has been measured.

## The course's checks

None is met yet.

- [ ] The trained model beats its base on held-out Harbor tasks by more than your measured noise band.
- [ ] Serving meets a latency target you wrote down before measuring, at a stated concurrency.
- [ ] Every number has a cost attached: GPU-hours, dollars per million tokens, dollars per resolved task.
- [ ] At least one result surprised you, and the write-up explains why.

## Tests

`./run.sh test` runs 48 tests in under a second, with no network and no lab environment. They cover the dashboard's arithmetic, the pre-registration rule (every stage refuses a full run with the committed configs; empty, zero and negative values where a positive one is needed; an allowed drop of 0; the cross-checks on traces and drafters; uncommitted configs, an unknown git state and a missing GPU), reuse on rerun (the work folder changes with the settings and the start model), the gate's stop (exit code 5 and a stopped `train.json`, with nothing started from the failed checkpoint), how an errored API trial is charged and when a job may start under the cap, the stage wiring (the train stage's order and its gate after each checkpoint, which lab and environment each part uses, how the capstone's values land in the labs' own keys, that merged lab configs keep their smoke tables), the API baseline (the estimate's arithmetic, that it needs `--yes`, that it refuses an estimate above the cap) and `runs.json` (a rerun replaces only its own model and suite, bad records are refused, the dashboard reads what the stages write). The labs' own tests cover the functions the drivers call. CI does not run the capstone's tests yet; it only looks under `labs/`.

## Not done, and not tested

- **No full run of any stage.** The full path of each driver is written against the labs' pinned code, and parts of its setup are checked (the merged lab configs pass labs 08 and 09's own config checks, and `serve --plan` prints the vLLM commands), but none of it has run on a GPU, so I expect fixes on the first H100 run.
- **`--small` runs the labs' smoke paths.** The labs' smoke settings swap in made-up data where a full run downloads it (lab 08 uses made-up traces and no teacher on a CPU; lab 19's suite is three trivia and three refusal prompts and no IFEval; lab 07 leaves out IFEval when its checkers are not installed). The tiny model writes nonsense, so every score is 0 or chance.
- **The serve stage replays lab 06's synthetic agent trace**, not the run stage's own Harbor trajectories, which the brief asks for. The brief puts serving (week 22) before the agent runs (week 23), so there are no trajectories yet when it runs; a second serve run after the run stage could replay them, and that is not written.
- **The run stage serves both models in bf16 without a drafter**, so it does not measure whether FP8 or speculative decoding changes the agent's pass rate.
- **One gate rule**: a fall in TriviaQA, IFEval or the refusal rate. A rise in refusals (over-refusal) is recorded but not gated.
- **The inspect stage's diff is over residual dimensions**, not sparse-dictionary features, and its evaluation-awareness probe has 20 transcripts.
- **Lab 11's step 9 (the model swap) is still not written**; the run stage does the same thing for the capstone's models, through its own driver.
- **The write-up and the filled model card** wait for the full run. So does a CI job for these tests.
