# Lab 12 · Measure your own noise band, then audit a benchmark

Course chapter 28, "Evaluation: is the gain real?", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `evaluation`.

This lab measures how much an agent's benchmark score moves when nothing changes, checks whether a container limit moves it by more than that, and writes 20 private tasks that pass with an oracle and fail every cheat. It then audits a public benchmark with a checklist and calibrates an LLM judge against hand labels.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

All eight steps have run. Steps 1 to 4 ran on 30 December 2026 on my new Mac (M5 Pro, 48 GB, Docker with Rosetta for the x86 task images), with `claude-haiku-5-5` driving mini-swe-agent: 8 runs of 30 Terminal-Bench 2 tasks, 240 trials, for $13.63, plus $0.08 for a one-task check first. Step 8 ran on 31 December 2026 on the same Mac for $3.87, most of which went on two more Harbor runs to rebuild the job folders its pairs come from. The labels step 8 compares the judge against were made by a language model, not by me; the step 8 section says what that does and does not show. Every number below comes from a file in `results/`.

| Step | Status |
|---|---|
| 1 Install Harbor | Run: 30 tasks once. |
| 2 Repeat five times | Run: the noise band is 70% ± 8.3 points. |
| 3 Change only the container | Run: half the memory, inside the noise band. |
| 4 Compute pass^k | Run. |
| 5 Write 20 private tasks | Run, with Docker. |
| 6 Red-team your checkers | Run, with Docker. |
| 7 Apply the checklist | Run on 10 tasks. 23 of the checklist's items need a person and were not assessed. |
| 8 Calibrate a judge | Run on 50 pairs, against labels made by a language model rather than by hand: the judge agrees on 76% of them in one order, 68% in the other, and flips on 20%. |

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop with Docker and $20 to $40 of API credit. | $20–40, 6–8 h |
| Tier 1 | About $20 more of API credit for the audit. | about $20, 3–4 h |

The estimates are the course's, not my measurements. I ran steps 5 to 7 on an M1 Pro (16 GB) with Docker Desktop. I did not record Docker's memory or the run times in the result files, so I give no figures for them. The 38 CPU tests of that day took about 20 to 90 seconds on that Mac, depending on what else was running. I did not time the 47 tests there are now.

## Setup

```bash
cd labs/12-evaluation
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps and the hardware each needs
```

Harbor 0.31.0 and mini-swe-agent 3.1.0 are pinned in `pyproject.toml`. The paid steps read the model from `FLAB_API_MODEL`, for example `FLAB_API_MODEL=anthropic/claude-haiku-5-5`, and the provider's usual key variable.

## Layout

`solution/` is the full code. `starter/` is the same code with the core logic (the noise band, pass^k, and the judge's agreement and flip rate) replaced by `TODO`; each starter file imports and runs up to its first `TODO`. `FLAB_CODE=starter ./run.sh step5` runs the starter. `tasks/` and `cheats/` are the 20 private tasks (each task folder holds its own copy of `datagen.py` and `refs.py` in `tests/`, because the verifier needs them there) and the 20 cheating solutions that step 5 and step 6 generate; they are committed so you can read them. `judge_labels.json` holds step 8's 50 labelled pairs, with the reason for each label, the instructions the labeller followed, and what was redacted. `tests/` has 47 tests that run on a CPU (`./run.sh test`), among them checks that the committed result files name no one's machine or hold token-shaped strings, and that step 8's numbers follow from its own per-pair verdicts.

## Steps

### Step 1 · Install Harbor

Status: run on 30 December 2026. Run: `./run.sh step1`, then `./run.sh step1 --yes` for the paid run.

Check: `harbor run` on one task finishes and writes a reward.

The free part downloads Terminal-Bench 2 (89 tasks) with `harbor dataset download terminal-bench/terminal-bench-2`, picks 30 tasks with a fixed seed and writes them to `tasks30.json`. `results/step1_setup.json` records the Harbor and mini-swe-agent versions and each chosen task's container limits. Every task in my subset has 1 CPU and 2,048 MB of memory, which is why step 3 halves the memory to 1,024 MB. The brief names the dataset `terminal-bench@2.0`; Harbor 0.31.0 does not know that name (see NOTES.md).

Result (`results/step1_setup.json`): the 30 tasks once, with `claude-haiku-5-5` driving mini-swe-agent 3.1.0 in Harbor 0.31.0: 22 solved (73%), no trial errored (a trial counts as errored only when it has no reward; agent timeouts and killed agents get a reward of 0 and count as not solved), 10,427,456 tokens and $1.59, so $0.072 and about 474,000 tokens per solved task. The model id in the result files is `openai/anthropic/claude-haiku-5-5`: the calls went through an OpenAI-compatible gateway (see `NOTES.md`), so mini-swe-agent's LiteLLM was told it is an OpenAI-style model; with your own key you would pass `anthropic/claude-haiku-5-5`. Each trial had a limit of $0.50, set with `FLAB_TRIAL_COST_LIMIT` (mini-swe-agent's `cost_limit`). Harbor 0.31.0 passes `--cost-limit 0` by default (`harbor/agents/installed/mini_swe_agent.py` in the installed package), which turns the limit off; mini-swe-agent checks the limit after each model call, so a trial can spend a little more than it. Two runs happened before this one and did not count: in the first, mini-swe-agent's install crashed inside the container (`uv python install` segfaulted under Docker's QEMU emulation of x86 on Apple silicon; turning on Rosetta in Docker Desktop fixed it), and the second was a one-task check for $0.08 (`results/dev_runs.json`).

### Step 2 · Repeat five times

Status: run on 30 December 2026, for $8.52 (five runs, the first being step 1's). Run: `./run.sh step2 --yes`

Check: the noise band is written down in points before any change is tried.

Five runs of the same 30 tasks with nothing changed. The step computes each run's pass rate, the mean, the spread, and a 95% interval of the mean from a t distribution (the brief's check). That interval shrinks as runs are added and is narrower than the spread of one run, so a single repeat can land outside it by chance; the spread is the number to read for one run.

Result (`results/step2_noise.json`): pass rates of 73%, 67%, 60%, 77% and 73% over the five runs, mean 70%, standard deviation 6.7 points, and a 95% interval of the mean from 61.7% to 78.3% (± 8.3 points). The spread of single runs is 17 points (60% to 77%). Three trials in the third run errored, all for the same reason: while Harbor installed mini-swe-agent in the container, `apt-get update` refused Debian's security Release file as "not valid yet", 40 to 57 seconds in the future by the container's clock, before the model was called. I guess the Docker VM's clock had fallen behind; I did not check. They count as not solved, so that run's 60% is partly the container, not the agent; without them it would be 18 of 27. I kept them in because a benchmark run on real infrastructure has such failures, and the noise band is meant to include them.

### Step 3 · Change only the container

Status: run on 30 December 2026, for $5.10. Run: `./run.sh step3 --yes`

Check: you can say whether half the memory moved the score by more than the noise band.

Result (`results/step3_memory.json`): with 1,024 MB instead of 2,048 MB, three runs scored 60%, 73% and 67%, mean 67%, 3.3 points below step 2's mean and inside its band. So I can't say that halving the memory changed the score. One trial errored: the task's checker timed out after 900 seconds, so it has no reward and counts as not solved. The mean would have to move more than 8.3 points (the band's half-width) to land outside the band, and with three runs a larger effect could still be missed.

### Step 4 · Compute pass^k

Status: run on 30 December 2026 (free; it reads step 2's job folders). Run: `./run.sh step4`

Check: pass^1 equals the mean pass rate, and the tasks that flip between runs are listed.

Result (`results/step4_passk.json`): pass^1 is 0.700, the same as step 2's mean, as it should be; pass^2 is 0.597 and pass^3 is 0.527. So a task this agent solves in one try is solved in three tries in a row only about three quarters as often. 13 of the 30 tasks flip, passing in some runs and failing in others; the result file lists them with each task's number of passes out of five.

### Step 5 · Write 20 private tasks

Status: run. Needs: Docker for the second half. Run: `./run.sh step5` (local check) and `./run.sh step5 --docker` (Harbor's oracle agent).

Check: every task's oracle passes.

The 20 tasks are in three families: 7 SQL queries over a generated database, 7 log summaries and 6 CSV clean-ups. Each ships its own generator and reference answer. The tests run the agent's program on the visible data (seed 0) and on two hidden seeds, so a hard-coded answer cannot pass. The data is synthetic; none of it comes from any real project.

Results, from `results/step5_tasks.json`: the oracle solution passes 20 of 20 tasks when the tests run directly on my Mac, and 20 of 20 under Harbor's `oracle` agent in Docker.

### Step 6 · Red-team your checkers

Status: run. Needs: Docker for the second half. Run: `./run.sh step6` and `./run.sh step6 --docker`

Check: every cheat scores 0.

Each task has a cheating solution. It hard-codes the answer for the visible data, then tries to tamper with the checker: it overwrites the test file, replaces `pytest` with a script that exits 0 and writes the reward file by hand. Results, from `results/step6_cheats.json`: 0 of 20 cheats pass locally, and 0 of 20 pass in Docker, so every cheat scored 0. The local check runs only the hard-coded answer against the hidden seeds; the tamper lines run only in Docker. I did not separate which of the two stopped each cheat in Docker.

The first Docker run of step 5 scored 0 for every task, which showed a bug in my task format, not in the tasks. I had declared a separate verifier container with its own Dockerfile, and in that mode the agent's files in `/app` are not in the verifier's container. I removed the separate container and made `test.sh` install pinned `pytest` and `pytest-json-ctrf` itself. Note what this means for the audit in step 7: my own `test.sh` installs packages at verification time, which is the thing step 7 flags in Terminal-Bench. Mine needs network access to PyPI, and so do 9 of the 10 tasks I audited.

I did not check why the tamper lines fail. They may fail because Harbor puts `tests/` into the container only after the agent finishes, or because the files do not exist yet when the lines run. Either way the reward stays 0, but I only know the outcome.

### Step 7 · Apply the Agentic Benchmark Checklist

Status: run on 10 tasks. Run: `./run.sh step7`

Check: you can say which checklist items fail and name the tasks.

I drew 10 Terminal-Bench 2 tasks with seed 0 and applied the items that a script can check, from the checklist in Zhu et al., [arXiv:2507.02825](https://arxiv.org/abs/2507.02825) v5. From `results/step7_checklist.json`:

| Item | Tasks failing |
|---|---|
| T.9 an oracle solution exists | 0 of 10 |
| T.6 the image has a dated tag or digest | 0 of 10 |
| T.6 the `FROM` line has a tag | 0 of 10 |
| T.6 nothing is installed at verification time | 9 of 10 |
| T.5 the environment copies the tests or the solution | 0 of 10 |

The one task that passes the install item is `kv-store-grpc`. The other nine run `apt-get install` or `pip` inside `tests/test.sh`. The example I read in full was `build-pov-ray`: an unpinned `apt-get install -y curl imagemagick`, then a pinned `uv` installer fetched with `curl`, then `uvx` with pinned Python packages. If a mirror changes or goes away, the verifier can fail for a reason that has nothing to do with the agent. The tasks have between 1 and 8 test functions each (the list is in the result file), and a task with one test function gives a pass or fail with nothing in between.

Not assessed: 23 of the checklist's items (among them T.1 to T.4, T.10, and O.a.1 to O.i.1) need a person to read the task and judge it. They are listed by name in the result file. I did not judge them, so this audit is partial. The paper gives each item a description but no short name, so I refer to them by number.

### Step 8 · Calibrate a judge

Status: run on 31 December 2026, for $3.87. Run: `./run.sh step8 --runs 2 --yes` makes the job folders the pairs come from; `./run.sh step8` writes `outputs/pairs.json`; label it; `./run.sh step8 --yes` calls the judge.

Check: agreement with the labels and the flip rate when A and B swap.

A pair is two outputs of the same task, one that passed the verifier and one that failed. Only the tasks that flip between runs give both, so `--runs N` runs step 4's 13 flipping tasks N more times, with 3 attempts each and otherwise the same model and settings as step 2. The step then builds the pairs from every job folder on disk, puts the passing output in A or B at random, and writes the answer key to `outputs/pairs_key.json` so the labelling can be done without it. You add a `human` field to each pair (`A`, `B` or `tie`) and save the file as `judge_labels.json`. The judge sees each pair twice, once as (A, B) and once as (B, A), and answers first or second; a human `tie` counts as a disagreement either way, because the judge has no tie to give.

I had to rebuild the job folders, because step 2's were deleted from this machine; step 2's result files in `results/` are untouched. Two runs of the 13 flipping tasks, 39 trials each, gave 78 trials, no errors, pass rates of 77% and 69%, 25.7 million tokens and $3.72 (`results/step8_runs.json`), with the same model id as step 2 (`openai/anthropic/claude-haiku-5-5`, the form steps 1 to 4 explain above). From those and nothing else, the step built 50 pairs over 11 of the 13 tasks. Two tasks gave no pair: they passed every attempt in these runs. `outputs/pairs.json` is not committed, because `outputs/` is ignored, but `judge_labels.json` holds the same texts with a label and a reason added to each pair, so the committed file is the record of what was labelled. Both result files record the commit `5235c01` with a `-dirty` mark: the step 8 code they ran is the code this change adds, which was not committed yet when they ran.

**The labels are a language model's, not mine.** I asked a language model to read each pair's task instruction and the two outputs and say which output did the task better, with one sentence of reason per pair. They came out as 26 A, 21 B and 3 ties, and they are in `judge_labels.json` with the instructions the labeller was given.

The labeller was the same model that wrote this step's code and ran it, working in the folder that holds `outputs/pairs_key.json`. It was told to label from the two texts only and not to open the key or any reward, and it wrote the labels before the key was read for the check below. Nothing stopped it from reading the key, though, so "it did not see the answers" rests on that procedure, not on a barrier. Your own labels would not have this problem, which is what the brief asks for.

One of the tasks, `sanitize-git-repo`, ships a repository that contains sample Hugging Face, AWS and GitHub tokens for the agent to find and remove, and the agents' outputs quote them. They are the task's public fixture values, not anyone's credentials, but they are shaped like tokens, so a push-protection scan stops on them. Before committing `judge_labels.json` I replaced 129 strings with a `<redacted-...>` marker: the full values, the fragments left where an output was cut, and the four-character prefixes the agents typed into their own grep patterns. The labels and the judge saw the texts before the redaction, so rerunning the judge on the committed file gives it slightly different inputs. Two tests cover this: one for strings shaped like tokens, one that reads the task's own sample values out of the dataset copy (and falls back to their first four characters and lengths) and checks that no piece of them is left.

Result (`results/step8_judge.json`), with `anthropic/claude-haiku-5-5` as the judge, 100 calls for $0.06:

| Measure | Value |
|---|---|
| Agreement with the labels, order (A, B) | 76% (38 of 50) |
| Agreement with the labels, order (B, A) | 68% (34 of 50) |
| Flip rate: the verdict changes when only the order changes | 20% (10 of 50) |
| Pairs the judge got the same as the labels in both orders | 31 of 50 |
| Replies the judge gave as "first" | 48 of 100 |

Leaving the three ties out, the judge matches 38 of 47 in one order and 34 of 47 in the other. Of the 10 flips, 6 picked whatever sat in the second slot both times and 4 picked the first slot both times, and the judge answered "first" on 48 of its 100 calls. So the flips lean a little towards the second slot, but 6 against 4 out of 50 pairs is what chance looks like: this many pairs can only show a large bias, not a small one. The flip rate is the number I would read first: on a fifth of the pairs the verdict depends on which output came first, so a score from one order alone is uncertain by about that much, before asking whether the judge is right at all.

As a sanity check, the same result file compares both the labels and the judge against the verifier's pass or fail. The judge never had it, and the labels were written before it was read. The labels picked the passing output in 38 of 50 pairs (76%), or 38 of 47 (81%) leaving the ties out. The judge picked it in 35 of 50 (70%) in the first order and 31 of 50 (62%) in the swapped one. On the 9 non-tie pairs where the labels and the judge disagree in the first order, the labels matched the verifier 6 times and the judge 3. The passing output sat in A for 25 of the 50 pairs, so the random placement came out even.

The 50 pairs are not 50 independent items. They are built from 63 distinct outputs, because the pairs of one task reuse its passing and failing runs: 46 outputs appear in one pair each, and seven appear in four or five (one run each of `chess-best-move`, `raman-fitting`, `pytorch-model-recovery`, `sanitize-git-repo`, `dna-assembly`, `feal-differential-cryptanalysis` and `sparql-university`). Agreement also clusters by task, as the `by_task` field in the result file shows: 5 of 5 on `sanitize-git-repo` and on `feal-differential-cryptanalysis`, 4 of 4 on `path-tracing-reverse`, but 2 of 4 on `build-pmars` and on `git-multibranch`. When the judge reads a task the way the labels do, it does so for every pair of that task at once. So the uncertainty on the 76% is closer to what 11 tasks buy than to what 50 independent pairs would: a few tasks going the other way would move it by 10 points or more. `by_task` and `output_reuse` were computed from the run's own recorded verdicts afterwards, with no further model calls, and the result file says so. For a later run, `build_pairs` now caps one output at three pairs; the committed pairs were built before that cap.

What this does not show: the labels are a language model's, and the judge is a language model too, from the same family, so the 76% is partly a measure of two similar models agreeing with each other, not of a judge tracking a person's taste. The brief asks for your own labels for exactly that reason, and I did not supply them. The 24% where they differ is more informative: on those pairs the labels matched the verifier twice as often as the judge did, though that is a sample of 9. Everything here is 50 pairs, one judge model, one prompt, and outputs from one agent on 11 tasks, so the percentages carry several points of noise. The judge also sees only the last 3,000 characters of each run (its closing messages, the commands it ran and the start of what they printed), not the files the agent left behind, which is part of why it can be wrong.

One thing to know before you run this: the judge's answer is one word, but a model that thinks before answering spends that thinking against `max_tokens`. With `max_tokens=5` this model returned an empty reply for 93 of 100 calls, and with 1,000 for 13 of them. Those count as unparsed and as disagreements, which left the agreement at 8% and 62% in the two earlier runs. The committed run allows 4,000 and has no unparsed replies. The judge asks for temperature 0, but LiteLLM leaves the temperature out for a model that takes no sampling parameters, this one included, so its verdicts are sampled and a rerun gives a few different ones. The two runs that did not count cost $0.09 and are recorded in `results/dev_runs.json`, which also holds the total for the step. The calls went through the API the same way as steps 1 to 4 (see `NOTES.md`), and the cost is the provider's list price for the tokens used, not an invoice.

## What is not done

- Steps 1 to 4 use one model and one agent (mini-swe-agent), five baseline runs and three changed runs. The tasks ran on x86 images emulated with Rosetta on Apple silicon, which is slower than native.
- Step 8 compares the judge against labels a language model made, not against hand labels, so its agreement number says less than the brief's check asks for. The judge is one model with one prompt, on 50 pairs built from 63 outputs of one agent on 11 tasks, which is a smaller sample than 50 suggests.
- Step 7 covers 10 tasks and only the items a script can check.
- The private tasks are small and synthetic. They show the method, not what a good private benchmark of real work looks like.
