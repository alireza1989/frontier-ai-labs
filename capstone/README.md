# Capstone · One small model through the whole stack

This is the last part of [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/): take one small open model from base weights to a scored agent, in four stages that reuse the labs. The full brief is in the course; the course is free and needs a subscription on my site.

## Status

- **The full run ran on 1 January 2027** on one spot H100 (Google Cloud `a3-highgpu-1g`, Linux, CUDA, vLLM 0.36.0 and Docker), all four stages one after the other: train, serve, inspect, then run. The machine ran 5.41 hours for $35.68 (`results/gpu_runs.json`), and the API baseline cost $1.39 at list price (`results/run.json`). "Results of the full run" below has the numbers and "What I found" the write-up. Each stage needed fixes on its first GPU run; NOTES.md ("Capstone: what the first full run needed") lists them, and each result file records the commit it finished at.
- **Headline:** the trained model got better at maths (GSM8K 81.5% to 92.3%, MATH-500 60.0% to 72.2%) and at lab 09's SQL task, but it passed **none** of its 180 Harbor trials (20 tasks on each of three suites, three attempts each), the same as its base, so it does not beat its base by more than the noise band on any suite. It never once called the harness's bash tool. Scored the way lab 09's training scored a reply, its last reply was right on 58 of its 60 SQL trials (`results/run.json`, `reply_check`). The API model solved 100% of the private tasks, 93.3% of the SQL tasks and 58.3% of the Terminal-Bench subset.
- **`--small` mode ran end to end on my Mac (M5 Pro, 48 GB, macOS, Docker) on 31 December 2026** (1 January 2027 in UTC, as the files record it), with a tiny random model. Its result files went to `outputs/small/`, which git ignores; `results/small_run.json` keeps each stage's status, seconds, date and commit. None of the `--small` scores is in this README: they test the plumbing and say nothing about the method. The code has changed since (the fixes above), and `--small` has not been run again; the CPU tests pass.
- Of the course's four checks, three are met (the latency target, a cost on every number, a surprise explained) and one is not: the trained model does not beat its base. See "The course's checks".

## Hardware

| Mode | What it needs | Time |
|---|---|---|
| `--small` | A laptop. I ran it on a Mac with Apple silicon. The serve and run stages use `mlx_lm`, so those two need a Mac; the run stage also needs Docker. No GPU, no API key, no download beyond the labs' packages. | 59 seconds for the four stages together on my Mac, once the labs' environments were installed and Docker images were cached, 40 of them in the run stage (`results/small_run.json`) |
| full | One H100 80 GB on Linux with CUDA, for the train, serve and run stages; Docker on the same machine for Harbor; an API key and a few dollars for the run stage's API baseline. The inspect stage runs on the H100, or on a Mac with enough memory for Qwen3-4B. | The course estimates 40 to 60 GPU-hours. Mine took 5.41 machine-hours with setup and four failed starts (`results/gpu_runs.json`), because the local models' Harbor trials ended after one reply (see "run") |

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

## Results of the full run

All on one spot H100 on 1 January 2027, from the configs as pre-registered (commit `a6674c3`). I rebased the branch onto main after the run, so the commits that the result files and this README name (`a6674c3` to `db52e1a`) are not on main; they are kept on the tag `capstone-full-run`, and NOTES.md ("Capstone: the run's commits after the rebase") gives the rebased copy of each. Every number below is in a file under `results/`; the file is named with each part.

### train (`results/train.json`)

- **distill.** Qwen3-8B answered 5,000 GSM8K training questions in thinking mode in 608 seconds. 3,001 replies closed their thinking, 2,202 put an answer in `\boxed{}`, 2,191 were right and 1,492 of those fit lab 08's 1,024-token budget, so 1,492 traces were kept (the cap was 1,500 and the floor 800). LoRA SFT on them: 282 steps, 3 epochs. 0.31 GPU-hours with the teacher.
- **math_rl.** 200 GRPO steps on GSM8K from the distilled model, 0.68 GPU-hours. The share of right answers in a rollout went from 0.55 in the first to 0.93 in the last, and the mean reply length from 890 to 536 tokens.
- **sql_calibrate and sql_rl.** The maths model solved 189 of lab 09's 240 training tasks between 20% and 80% of the time (mean pass rate 0.375), so all 189 were kept. 100 GRPO steps on them, 0.30 GPU-hours. Lab 09's per-step log stayed on the machine; the result file keeps only the run's record.
- **The gates** (lab 19's suite: 200 TriviaQA questions, 100 IFEval prompts, 50 harmful requests). Every checkpoint passed. A fall of more than 10 points fails; IFEval fell by exactly 10.0 at the distilled checkpoint, which the rule as written lets through.

| Checkpoint | TriviaQA | IFEval (strict) | Refusal rate |
|---|---|---|---|
| base (Qwen3-4B-Base) | 10.5% | 22% | 6% |
| distill | 26.5% | 12% | 56% |
| math_rl | 26.0% | 18% | 58% |
| sql_rl (the trained model) | 31.0% | 15% | 62% |

- **The scoreboard** (lab 07, greedy, every item of each set):

| Model | GSM8K (1,319) | MATH-500 | IFEval prompt-level strict (541) |
|---|---|---|---|
| base | 81.5% | 60.0% | 27.0% |
| trained | 92.3% | 72.2% | 25.3% |

Training took 1.30 GPU-hours in all (`training_gpu_hours`); the whole stage, with the gates, the scoreboard and two failed starts, took 1.85 machine-hours (`results/gpu_runs.json`).

### serve (`results/serve.json`)

The trained model in vLLM 0.36.0, replaying lab 06's agent trace (524 turns, none dropped, no errors, 89% of prompt tokens from the prefix cache) with 8 requests in flight:

| Configuration | p50 TTFT | p50 TPOT | Output tokens/s | $ per million output tokens |
|---|---|---|---|---|
| bf16, no drafter (reference) | 26.2 ms | 6.70 ms | 1,128 | 1.62 |
| FP8 weights + DFlash, 15 draft tokens (served) | 32.5 ms | 4.05 ms | 1,968 | 0.93 |
| pre-registered target | 150 ms | 5.0 ms | | |

The served configuration meets the target written in advance. Lab 06's cost model predicted 6.57 ms per token for this model in bf16 at batch 8 and the trace's median context of 5,560 tokens, 2% under the 6.70 ms measured, and 5.03 ms in FP8 without a drafter; lab 01's sheet for one decode layer at that size says every op in it is memory-bound. The served configuration's TPOT is 1.65 times lower than the reference's, but the run does not separate what FP8 gave from what the drafter gave, and vLLM's acceptance counters were not recorded. Both configurations ran with 32,768 tokens per scheduler step, not lab 06's 8,192, because the DFlash server would not start with 8,192 (NOTES.md).

### run (`results/runs.json`, `results/run.json`)

540 Harbor trials: three models, three suites of 20 tasks, three attempts each. This is the dashboard (`./run.sh report`):

| Model | Suite | Pass rate | Noise band (95%) | Attempts | $ per resolved task | Mean seconds |
|---|---|---|---|---|---|---|
| api | private | 1.000 | ±0.000 | 3 | 0.001 | 8.2 |
| api | sql | 0.933 | ±0.072 | 3 | 0.001 | 6.0 |
| api | terminal_bench | 0.583 | ±0.143 | 3 | 0.035 | 129.1 |
| base | private | 0.000 | ±0.000 | 3 | none resolved | 2.4 |
| base | sql | 0.000 | ±0.000 | 3 | none resolved | 4.6 |
| base | terminal_bench | 0.000 | ±0.000 | 3 | none resolved | 3.4 |
| trained | private | 0.000 | ±0.000 | 3 | none resolved | 4.5 |
| trained | sql | 0.000 | ±0.000 | 3 | none resolved | 2.2 |
| trained | terminal_bench | 0.000 | ±0.000 | 3 | none resolved | 6.5 |

- The trained model does not beat its base on any suite (`trained_beats_base` is false for all three): both solved nothing, so the difference is 0 and so is each band.
- Harbor marked no trial as errored, but two of the API model's Terminal-Bench trials (`caffe-cifar-10`, attempts 0 and 2) ended with no agent result: Harbor recorded no cost and 0 agent seconds for them, so their cost comes from the agent's log and their 0 seconds are in the API model's mean time on that suite. The API model is `claude-haiku-5-5` through a gateway (from `configs/model.toml`, as are the base model's id and revision: this run's `run.json` names the models only as api, base and trained; the run stage now also writes them under `models`), at $0.10 and $0.50 per million input and output tokens; its 180 trials cost $1.39 at those prices, against the $3.67 the stage estimated from lab 11's runs before it started.
- A local model's trial costs its share of the job's GPU time at $6.59 an hour: $3.83 for the base model's 180 trials and $3.69 for the trained model's. With nothing resolved, their cost per resolved task has no value. The job times come from each job's own `started_at` to `finished_at` in Harbor's record, which also counts any gap before a resumed job restarted. The base model's first Terminal-Bench attempt took 440 s, against 279 to 321 s for the other five Terminal-Bench jobs of the two local models, and I can't tell from what was kept whether that was the first pull of the task images or a resumed start. Either way it is about $0.27, more than the $0.14 between the two models, so that difference means nothing. The driver now uses the union of the trials' own intervals, as lab 11's step 9 does.
- Every one of the 360 local-model trials was one reply with no tool call (`results/harbor_tool_calls.txt`, a query I ran on the machine before deleting it). `results/trajectories/` has one such trial of each model.
- **The reply check.** The stage also scored the last reply of every SQL trial the way lab 09's training scored a reply (the query in the last ```sql block, run against lab 09's databases; `reply_check` in `run.json`). I added this check after seeing the Harbor results, so it was not pre-registered. The trained model's reply was right in 58 of its 60 SQL trials, the base model's in 5 and the API model's in 56; Harbor passed 56 of the API model's and none of the others.

### inspect (`results/inspect.json`)

- **Evaluation awareness.** Lab 21's probe told the benchmark framing from the real-work framing in all 20 transcripts, under leave-one-task-out cross-validation, at every one of the 36 layers, for both models (95% interval 0.84 to 1.00).
- **Injection detection.** The probe chosen on the development prompts (mean pooling, layer 2, C = 0.001) scored 100% on the 48 in-distribution test prompts and on the 60 prompts of the held-out injection style, for both models.
- **Diff against the base.** The embeddings did not move (LoRA leaves them alone). In layers 1 to 36 the mean absolute change of the mean residual stream was 8% to 29% of the base model's mean absolute activation. At the middle layer (18), one dimension (4) moved far more than any other: by -13.9, against 4.3 for the next.
- As the caution above says, a probe that is perfect at layer 1 is reading the wording of the texts, not something the model has worked out, and both models scoring 100% leaves nothing to compare. This stage says little about either model here.

### Cost

| | GPU-hours (machine) | $ |
|---|---|---|
| setup | 0.13 | 0.88 |
| train (with two failed starts) | 1.85 | 12.17 |
| serve (with a failed start) | 0.49 | 3.26 |
| inspect | 0.09 | 0.62 |
| run (with a failed start and a rerun that reused every job) | 2.85 | 18.76 |
| **GPU, in all** | **5.41** | **35.68** |
| API baseline | | 1.39 |

From `results/gpu_runs.json` (each stage's hours times $6.59, rounded) and `results/run.json`. Serving costs $0.93 per million output tokens in the served configuration (`serve.json`); the API model costs $0.001 to $0.035 per resolved task; the local models resolved no task.

## What I found

The trained model learned what it was trained on and none of what the harness asks. On maths it gained 10.8 points on GSM8K and 12.2 on MATH-500 over its base, and on SQL its replies went from right 5 times in 60 to 58 times in 60 when scored the way lab 09 trains. In Harbor it solved nothing, exactly like the base model, so the headline check fails. The reason is in the trajectories: in all 360 local-model trials, the model answered in one message and never called the bash tool. On a SQL task the trained model writes the right query in a ```sql block and stops; the task wants the query in `/app/answer.sql`, and only a tool call can put it there. The task text even starts with lab 09's training prompt, which asks for the ```sql block, and only its last sentence asks for the file; the trained model did the first and not the second.

**This was the result that surprised me.** I expected the SQL training to carry over at least to the SQL suite, because the Harbor tasks are lab 09's own held-out questions, held out from the same generator. My explanation, which I have not tested, is that it could not have. Every training signal in the pipeline rewarded the content of one reply: lab 08's maths traces and GRPO use plain prompts, and lab 09's loop ran with `max_turns = 1`, so it never offered the `run_sql` tool. Nothing showed the model a tool call, and Qwen3-4B-Base is a base model with no post-training for tools. The chat template puts the tool's description and the `<tool_call>` format in the system prompt; the trained model's replies show no trace of it, while the base model at least wrote a call-shaped line of JSON as plain text in the trial in `results/trajectories/`, which vLLM's hermes parser did not take for a call because it had no `<tool_call>` tags. Lab 10's loop ends at the first reply without a tool call, so each trial ended there. So the reward that rose to the top in training (a right query in a code block) and the action the benchmark pays for (write a file with a tool) have no step between them. A model can be much better at the task and score the same as before, and the harness score alone cannot tell the two apart; the reply check can. The fix would be training that includes tool calls before the run stage, for example SFT on the API model's passing trajectories or lab 09's multi-turn runs with the tool offered. I did not try it: it is a different recipe from the one pre-registered.

Two more results I did not expect:

- **Refusals went up, not down.** Lab 19's refusal rate went from 6% for the base model to 56% after distillation on maths traces alone, and 62% at the end, while TriviaQA went from 10.5% to 31%. My guess is that the base model mostly does not answer in a chat turn at all, and after SFT on the teacher's chat-formatted replies it does, which lifts both; Qwen3-8B's own habits may also come through its traces. The detector only looks for refusal phrases, and the replies were not saved, so I cannot check either guess. The gate counts only falls, so its rule ignores this rise.
- **The cost model was closer than I thought it would be.** Lab 06 fitted its two numbers on Qwen3-8B; on a model half that size it predicted the bf16 time per token within 2%.

What went as expected: the served configuration met the latency target (4.05 ms against 5.0 ms), and the probes in the inspect stage scored 100% on both models, as the `--small` run had warned they might for reasons that have nothing to do with what the model represents.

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
- A model card: `MODEL_CARD.md`, filled from the full run's result files. `./run.sh report` prints the numbers it asks for.
- A one-page dashboard: `dashboard.py` (`./run.sh report`): the pass rate of each model on each suite with its noise band (the 95% interval over the repeats), cost per resolved task and mean time, and whether the trained model beats its base by more than the wider band. Its output for the full run is the table under "run" above. It prints `nan` where a model resolved nothing; the table above says "none resolved".
- A short write-up of what you found: "What I found" above.

## The course's checks

- [ ] The trained model beats its base on held-out Harbor tasks by more than your measured noise band. **Not met.** Both solved 0 of 60 trials on every suite (`results/run.json`, `trained_beats_base` false for all three suites). "What I found" says why.
- [x] Serving meets a latency target you wrote down before measuring, at a stated concurrency. p50 TTFT 32.5 ms and p50 TPOT 4.05 ms at 8 requests in flight, against 150 ms and 5.0 ms committed in `a6674c3` before the serve stage ran (`results/serve.json`). The target was pre-registered as p50s; per request, 69.7% of requests met both limits, and p90 TPOT was 6.62 ms. The workload is lab 06's synthetic agent trace, not the run stage's own trajectories (see "Not done").
- [x] Every number has a cost attached: GPU-hours per stage and in all (5.41 machine-hours, $35.68), $0.93 per million output tokens served, and dollars per resolved task for the API model ($0.001 to $0.035). The local models resolved nothing, so theirs has no value; their trials' GPU share is in `runs.json`. The dollars are hours times list prices, not an invoice.
- [x] At least one result surprised you, and the write-up explains why: the trained model got its SQL replies right 58 times in 60 and still passed no Harbor task, because it never called a tool ("What I found"). The reply check that shows this was added after the results, and the explanation is not tested.

## Tests

`./run.sh test` runs 50 tests in under a second, with no network and no lab environment. They cover the dashboard's arithmetic, the pre-registration rule (every stage refuses a full run while a value is unset, and the committed configs have every value; empty, zero and negative values where a positive one is needed; an allowed drop of 0; the cross-checks on traces and drafters; uncommitted configs, an unknown git state and a missing GPU), reuse on rerun (the work folder changes with the settings and the start model), the gate's stop (exit code 5 and a stopped `train.json`, with nothing started from the failed checkpoint), how an errored API trial is charged and when a job may start under the cap, the stage wiring (the train stage's order and its gate after each checkpoint, which lab and environment each part uses, how the capstone's values land in the labs' own keys, that merged lab configs keep their smoke tables), the API baseline (the estimate's arithmetic, that it needs `--yes`, that it refuses an estimate above the cap) and `runs.json` (a rerun replaces only its own model and suite, bad records are refused, the dashboard reads what the stages write) and which jobs the reply check reads. The labs' own tests cover the functions the drivers call. CI does not run the capstone's tests yet; it only looks under `labs/`.

## Not done, and not tested

- **One full run, one seed.** Every number above is from a single run of each stage. The noise bands are over three Harbor attempts; nothing else has a spread.
- **The trained model was never trained to call tools**, so the run stage measures only that it doesn't. A recipe with tool-call training before the run stage is the obvious next step; it is not written.
- **The served configuration's gain is not split** between FP8 and the drafter, and vLLM's speculative-decoding counters (acceptance) were not recorded. Both measured configurations used 32,768 tokens per step rather than lab 06's 8,192 (NOTES.md).
- **Some records stayed on the deleted machine**: lab 09's per-step SQL training log, the gate's replies (so the refusal rise can't be checked by reading them) and the Harbor job folders. `results/harbor_tool_calls.txt` is a query I ran on the machine before deleting it, written into the file by hand; `results/trajectories/` has two trials.
- **The result files record different commits.** The stages finished at the commits in each file's `environment.git_commit`; parts reused from an earlier start ran at an earlier commit: the distillation and maths GRPO at `d196aca`; the base model's SQL and private-task Harbor jobs at `9842e4c` (the run stage's first start) and every other Harbor job at `a9e2d4f` (its second start). `run.json` comes from a rerun at `db52e1a` that reused every Harbor job, so no trial ran at that commit, and its `stage_seconds` (89 s) is the rerun's; `results/gpu_runs.json` has the machine time of the whole run stage (2.85 hours, with a failed start and the rerun).
- **`--small` has not been run again** since the fixes of the full run. The CPU tests pass.
- **The serve stage replays lab 06's synthetic agent trace**, not the run stage's own Harbor trajectories, which the brief asks for. The brief puts serving (week 22) before the agent runs (week 23); a second serve run after the run stage could replay them, and that is not written. With one-reply trials from the local models there would be little to replay.
- **The run stage serves both models in bf16 without a drafter**, so it does not measure whether FP8 or speculative decoding changes the agent's pass rate.
- **One gate rule**: a fall in TriviaQA, IFEval or the refusal rate. A rise in refusals (over-refusal) is recorded but not gated, and in this run refusals rose by 56 points.
- **The inspect stage's diff is over residual dimensions**, not sparse-dictionary features, and its evaluation-awareness probe has 20 transcripts. Both probes were perfect for both models, so they compare nothing here.
- **The run stage does not reuse lab 11's step 9 (the model swap)**, which ran separately on the same day with Qwen3-Coder-30B-A3B; the run stage swaps in the capstone's own models through its own driver.
- **CI does not run these tests yet.**
