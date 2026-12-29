# Lab 08 · Make a non-reasoning model think, then train it to

Course chapter 17, "Thinking loops without training", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `thinking`.

This lab builds an answer verifier, then compares thinking loops that need no training (chain of thought, self-consistency, best-of-N, self-refinement and budget forcing) on one fixed set of 200 maths problems, plotting accuracy against tokens spent. On a rented H100 it trains a small model to reason with GRPO and with distillation, and compares all the routes on accuracy per GPU-hour.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Tier 0 steps 1 to 5 ran on my M1 Pro (16 GB) with the numbers below. Step 6 (the recursive loop) ran on 29 December 2026 on my new Mac (M5 Pro, 48 GB) with `claude-haiku-5-5`, for $0.19. Tier 1 and Tier 2 need a GPU and are not written.

Where this is smaller or different from the brief:
- The model is Qwen3-0.6B (pinned revision) run with MLX (mlx-lm 0.32.2), not PyTorch. The brief's helper package `reasoning-from-scratch` is PyTorch only, so I wrote the verifier and the loops myself (`solution/verifier.py`, `solution/loops.py`).
- Greedy chain of thought, and the samples of the other methods, are cut at 768 new tokens (33 of 200 greedy replies were cut off, 514 sampled ones). The verifier takes the last number in a cut-off reply as its answer, so a truncated reply can be right by chance and also votes in self-consistency. This hits the non-thinking methods (budget forcing works differently), so the comparison with budget forcing is not like for like.
- Self-consistency, best-of-N and pass@N for N = 4, 8 and 16 use the first 4, 8 and 16 of the same 16 samples per problem. Their curves are therefore not independent runs, and their confidence intervals overlap a lot.
- The accuracy numbers have wide intervals (200 problems, so roughly plus or minus 7 points). Differences of a few points between methods are not distinguishable.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop, plus a few dollars of API credit for the recursive loop. | $0 to 5, about 12 hours |
| Tier 1 | One rented H100 for about 15 hours. | about 15 GPU-hours, $30 to 60 |
| Tier 2 | One H100 for 20 to 40 more hours. | one H100, 20 to 40 more GPU-hours |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

## Setup

Steps 1 to 5 were run from this setup on macOS (Apple silicon).

```bash
cd labs/08-thinking
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: mlx-lm 0.32.2 (on macOS), sympy 1.14.0, rlms 0.1.4, datasets 5.2.0, litellm 1.115.0, matplotlib 3.11.2. Models and datasets are downloaded at pinned revisions (Qwen3-0.6B, GSM8K, MATH-500). Each lab also installs `flab`, the shared helpers in `common/`.

Tier 0 needs an Apple silicon Mac, because the model runs on MLX. I did not write a PyTorch path for Linux.

Code the course points to as a reference (read or cloned, not installed by `uv sync`): rasbt/reasoning-from-scratch; alexzhang13/rlm (the RLM code); Jiayi-Pan/TinyZero (the Countdown task).

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1: trl 1.20.0, vllm 0.35.0, datasets 5.2.0, harbor 0.31.0. Their setup scripts are not written yet.

Steps that call a model API read the key from the provider's environment variable, such as `OPENAI_API_KEY`. Never put a key in a file in this repo. Each result file will record the model id and what the run cost.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · Set up

Status: ran. Needs: Mac with 16 GB or more (MLX). Run: `./run.sh step1`

Draws 100 GSM8K and 100 MATH-500 problems with a fixed seed, saves their ids and answers in `problems.json`, and loads that file on every later run. The result file records the dataset and model revisions and a hash of the ids. Check met: the same file is used by every step.

Course check: Save the 200 problem ids to a file and load them from it every time, so every method and tier sees exactly the same set.

#### Step 2 · Build the verifier first

Status: ran. Needs: laptop CPU. Run: `./run.sh step2`

The verifier turns a model's final answer and the gold answer into a comparable form (fractions, LaTeX, units, commas) and checks them with SymPy where needed. Check met: my 30 hand-checked cases include 1/2 against 0.5 and answers with units. The verifier gets 30 of 30 right; plain string matching gets 10 of 30. It also accepts all 200 gold answers as equal to themselves. The 30 cases are mine, so this shows the verifier handles the forms I thought of, not every form.

Course check: Your 30 hand-checked cases should include equivalent forms that string matching gets wrong, such as 1/2 and 0.5, or answers with units.

#### Step 3 · Implement five loops

Status: ran. Needs: Mac with 16 GB or more (MLX). Run: `./run.sh step3`

Runs greedy chain of thought, self-consistency, best-of-N scored by mean log-probability, pass@N and self-refinement (the model is shown its answer and asked to check it, for one or two rounds) on the 200 problems. The table below is from `results/step3_loops.json` (95% intervals in the file).

Course check: Self-consistency should improve on greedy as N grows and then flatten, and pass@N should stay above every other method, since it is the ceiling.

#### Step 4 · Try budget forcing

Status: ran. Needs: Mac with 16 GB or more (MLX). Run: `./run.sh step4`

Qwen3-0.6B thinks in thinking mode with its thoughts capped at 256, 512 or 1,024 tokens. If it closes its thoughts early with budget left, `</think>` is replaced by "Wait" and it thinks on, up to four times. Every token counts toward the total: the thoughts, each forced "Wait", the forced closing and the answer. Check met.

Course check: Count the forced "Wait" tokens and everything after them in the token total, or the budget curve flatters the method.

#### Step 5 · Plot the curve

Status: ran. Needs: laptop CPU. Run: `./run.sh step5`

Plots accuracy against mean tokens per answer for every method, from the measured token counts of steps 3 and 4 (`results/step5_curve.png`). Check met: every point sits at its measured cost. The result file also lists the best method within each token budget.

Course check: Every method should appear as a line or point at the token cost it actually used, measured, not estimated.

#### Step 6 · Run a recursive loop

Status: ran on 29 December 2026 with `claude-haiku-5-5`, for $0.19. Needs: laptop and an API key (capped by `FLAB_BUDGET_USD`, default 3, checked after each question). Run: `./run.sh step6` for the free part; `FLAB_API_BACKEND=anthropic FLAB_API_MODEL=claude-haiku-5-5 FLAB_PRICE_IN=0.10 FLAB_PRICE_OUT=0.50 ./run.sh step6 --yes` for the paid part

A made-up pile of 5,500 order records (301,105 tokens by the Qwen3 tokenizer) in 52 weekly files, with ten questions that need the whole year. The plain prompt keeps whole weekly files up to 100,000 tokens; a recursive loop (the `rlms` package) holds the whole pile in a Python variable and writes code to answer. Check met for the fair-comparison part: for none of the ten questions is the answer computed from the kept part (21 of 52 files, 1,725 of 5,500 orders) equal to the true answer. Result (`results/step6_longdoc.json`): the recursive loop answered all 10 questions right and the plain prompt none.

| | Right | Input tokens | Output tokens | Cost |
|---|---|---|---|---|
| Plain prompt (about 99,100 input tokens each time, by Anthropic's count) | 0 of 10 | 991,168 | 143,246 | $0.17 |
| Recursive loop (whole pile in its REPL) | 10 of 10 | 138,274 | 10,450 | $0.019 |

Each of the loop's replies is exactly the right answer and nothing else, so the lenient grader (a name anywhere in the reply counts) made no difference. The plain prompt gave a wrong value on 8 questions and an empty reply on 2: on those two it used all 32,768 output tokens it was allowed (rlms' default `max_tokens`), I suppose on thinking, before writing an answer. The loop was also about 9 times cheaper: the plain prompt read 991,168 input tokens and wrote 143,246, the loop 138,274 and 10,450. That ratio depends on the 100,000-token budget I chose for the plain prompt. Question 7's plain call took 1,466 seconds, against 2 to 113 for the others; if the client timed out and retried, the earlier attempts may have been billed and are not counted here, since the tokens come only from the final response.

This is the result the task was built to give, so it says less than it seems. The plain prompt sees 1,725 of the 5,500 orders, and the fairness check above shows that no question can be answered from them; it could only have scored by luck. What the run does show is that the loop worked: on all ten questions it reached the right answer from a 300,000-token pile while reading only 9,000 to 16,000 tokens per question. The result file keeps only its final answers, not the code it wrote.

Cost: the step's cap is enforced from token counts at `FLAB_PRICE_IN` and `FLAB_PRICE_OUT` ($0.10 and $0.50 per million tokens for this model, for prompts under 100,000 tokens; the plain prompts stayed just under that), because the `rlms` clients for Anthropic and OpenAI report no cost ([`ModelUsageSummary.total_cost`](https://github.com/alexzhang13/rlm/blob/11bca9a755ab7ec62fde89481ca118d3046cea56/rlm/core/types.py) stays None). rlm's own `max_budget` is checked against that cost, so within one question nothing limits the loop; the cap is step 6's check after each question. Before the run I fixed two problems in how step 6 uses `rlms` 0.1.4: it did not pass the Anthropic key, and the library reads only [the first block of a reply](https://github.com/alexzhang13/rlm/blob/11bca9a755ab7ec62fde89481ca118d3046cea56/rlm/clients/anthropic.py), which for this model is a thinking block when it thinks, so the first call failed with an error and stopped the run (`fix_rlm_anthropic` in `solution/step6.py`). That one plain-prompt call was billed and is not counted above. The calls went through a gateway (see `NOTES.md`).

Course check: Check that plain prompting on the truncated context really cannot see the answer, or the comparison is unfair to it.

### Tier 1 · One rented H100

#### Step 7 · Reproduce R1-Zero in miniature

Status: not run yet. Needs: one H100. Run: `./run.sh step7`

Check: The Countdown data used by TinyZero is on Hugging Face as Jiayi-Pan/Countdown-Tasks-3to4. Mean reward should start near zero and rise; if it is flat, check the reward function on a few hand-made answers first.

#### Step 8 · Watch three curves

Status: not run yet. Needs: one H100. Run: `./run.sh step8`

Check: Save raw samples, not just counts, so you can show the behaviour shift with real outputs later.

#### Step 9 · Apply the fixes

Status: not run yet. Needs: one H100. Run: `./run.sh step9`

#### Step 10 · Test the sharpening claim

Status: not run yet. Needs: one H100. Run: `./run.sh step10`

Check: Use enough samples per problem for k = 64 (at least 64), and the unbiased pass@k estimator, so the large-k end is not noise.

#### Step 11 · Distill instead

Status: not run yet. Needs: one H100. Run: `./run.sh step11`

Check: S1K-1.1 is on Hugging Face as simplescaling/s1K-1.1. Keep the 100 GRPO steps identical to Tier 1's settings so only the starting point differs.

#### Step 12 · Score it in Harbor

Status: not run yet. Needs: one H100. Run: `./run.sh step12`

### Tier 2 · Stretch

#### Step 13 · Shorten thinking

Status: not run yet. Needs: one H100. Run: `./run.sh step13`

#### Step 14 · Think in parallel

Status: not run yet. Needs: one H100. Run: `./run.sh step14`

#### Step 15 · Guide a search

Status: not run yet. Needs: one H100. Run: `./run.sh step15`

## Lab checks

The course's success criteria for the whole lab. The first is met at the size I ran; the rest need a GPU.

- [x] One accuracy-versus-tokens chart with at least five methods on the same 200 problems. You can name the best method at each budget (see Results).
- [ ] A GRPO run where reward rises and length changes, with sample outputs that show the behaviour shift.
- [ ] Base and RL pass@k curves, and a one-sentence verdict on whether RL expanded or sharpened your model.
- [ ] A results table of inference loops, distillation, RL and distillation plus RL, with accuracy, tokens per answer and GPU-hours.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. It runs 39 tests: the verifier, the loops with a scripted model (no model download), the problem set, the long-document task and the fairness check. `FLAB_CODE=starter` runs them against the starter, where the pieces marked TODO fail as intended.

## Results

Everything here is from `results/`, run on an Apple M1 Pro with 16 GB, macOS, Python 3.12.13, mlx-lm 0.32.2. Accuracy is on the same 200 problems (100 GSM8K, 100 MATH-500) for every row.

| Method | Accuracy | 95% interval | Mean tokens per answer |
|---|---|---|---|
| greedy chain of thought | 0.520 | 0.451 to 0.588 | 419 |
| one sample, temperature 0.7 | 0.465 | 0.397 to 0.534 | 410 |
| self-refinement, 1 round | 0.535 | 0.466 to 0.603 | 778 |
| self-refinement, 2 rounds | 0.535 | 0.466 to 0.603 | 1,127 |
| self-consistency, N = 4 / 8 / 16 | 0.545 / 0.565 / 0.595 | 0.476 to 0.661 | 1,657 / 3,338 / 6,671 |
| best-of-N by log-probability, N = 4 / 8 / 16 | 0.570 / 0.550 / 0.525 | 0.456 to 0.637 | 1,657 / 3,338 / 6,671 |
| pass@N, N = 4 / 8 / 16 (ceiling) | 0.715 / 0.775 / 0.820 | 0.649 to 0.867 | 1,657 / 3,338 / 6,671 |
| budget forcing, thoughts capped at 256 / 512 / 1,024 | 0.420 / 0.485 / 0.465 | 0.354 to 0.554 | 556 / 814 / 1,331 |

What I read from it, with the caveat that the intervals are wide:
- The point estimates of self-consistency rise with N (0.545, 0.565, 0.595), but the intervals overlap almost completely and the N values share samples, so I cannot say the rise is real. pass@N stays above every other method, as the course's check expects. I did not see it flatten by N = 16; I only ran up to 16.
- Best-of-N by mean log-probability did not improve with N (0.570, 0.550, 0.525). A small model's own log-probability is a weak judge here, and the three values are within each other's intervals.
- Self-refinement scored 0.535 after one round against 0.520 for greedy, a gain of 1.5 points that is inside the noise (the single sample it starts from scored 0.465). Two rounds scored the same as one. Between the first and the last round, three answers changed from wrong to right and none from right to wrong; I did not record the flips round by round.
- Budget forcing did not beat plain greedy chain of thought for this model. Most thoughts did not close on their own within the cap (97.5% were forced closed at 512 tokens, 88% at 1,024), and a forced "Wait" was rare (on average 0.01 at 512 and 0.67 at 1,024 per answer). At 256 tokens 4 of 200 answers had no final answer at all.
- Best method within a budget, from `step5_curve.json`: under about 600 tokens per answer, greedy (0.520); under about 1,000, self-refinement with one round (0.535); under 2,000 to 5,000, best-of-4 by log-probability (0.570); under 20,000, self-consistency with N = 16 (0.595). Because these differ by a few points, the ordering between neighbours is not reliable.

Not measured here: everything in Tier 1 and Tier 2.

The result files are `step1_setup.json`, `step2_verifier.json`, `step3_loops.json`, `step3_samples.json` (raw samples), `step4_budget.json`, `step4_rows.json`, `step5_curve.json` and `step5_curve.png`, and `step6_longdoc.json`.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 17
- vLLM: https://github.com/vllm-project/vllm
- Harbor: https://github.com/laude-institute/harbor
- TRL: https://huggingface.co/docs/trl
- GSM8K: https://huggingface.co/datasets/openai/gsm8k
- MATH-500: https://huggingface.co/datasets/HuggingFaceH4/MATH-500
- Qwen3-0.6B: https://huggingface.co/Qwen/Qwen3-0.6B
- Qwen3-1.7B-Base: https://huggingface.co/Qwen/Qwen3-1.7B-Base
- Qwen3-1.7B: https://huggingface.co/Qwen/Qwen3-1.7B
- SymPy: https://github.com/sympy/sympy
- Dr. GRPO-style: https://github.com/sail-sg/understand-r1-zero
- DAPO: https://github.com/BytedTsinghua-SIA/DAPO
- s1K: https://huggingface.co/datasets/simplescaling/s1K-1.1
- OpenThoughts: https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M
