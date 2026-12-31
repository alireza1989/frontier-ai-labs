# Lab 08 · Make a non-reasoning model think, then train it to

Course chapter 17, "Thinking loops without training", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `thinking`.

This lab builds an answer verifier, then compares thinking loops that need no training (chain of thought, self-consistency, best-of-N, self-refinement and budget forcing) on one fixed set of 200 maths problems, plotting accuracy against tokens spent. On a rented H100 it trains a small model to reason with GRPO and with distillation, and compares all the routes on accuracy per GPU-hour.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Tier 0 steps 1 to 5 ran on my M1 Pro (16 GB) with the numbers below. Step 6 (the recursive loop) ran on 29 December 2026 on my new Mac (M5 Pro, 48 GB) with `claude-haiku-5-5`, for $0.19. Tier 1 (steps 7 to 12) is written and has not run yet; it needs a rented GPU (see its section below). Tier 2 is not written.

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

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine. I plan Tier 1 for one A100 40 GB rather than an H100, with LoRA instead of full fine-tuning; the Tier 1 section says why.

## Setup

Steps 1 to 5 were run from this setup on macOS (Apple silicon).

```bash
cd labs/08-thinking
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: mlx-lm 0.32.2 (on macOS), sympy 1.14.0, rlms 0.1.4, datasets 5.2.0, litellm 1.115.0, matplotlib 3.11.2. The same environment also has torch 2.16.0 (the CPU build on Linux), transformers 5.27.1, TRL 1.20.0 and PEFT 0.22.0, so Tier 1's code runs on tiny models in the tests. Models and datasets are downloaded at pinned revisions (Qwen3-0.6B, GSM8K, MATH-500). Each lab also installs `flab`, the shared helpers in `common/`.

Tier 0 needs an Apple silicon Mac, because the model runs on MLX. I did not write a PyTorch path for Linux.

Code the course points to as a reference (read or cloned, not installed by `uv sync`): rasbt/reasoning-from-scratch; alexzhang13/rlm (the RLM code); Jiayi-Pan/TinyZero (the Countdown task).

Tier 1 runs on a rented Linux machine with an NVIDIA GPU, in its own environments (`tier1/` and, for Harbor, `tier1-bench/`), which `./run.sh` uses for steps 7 to 12; the Tier 1 section lists their versions. The course pins Tier 1 to trl 1.20.0, vllm 0.35.0, datasets 5.2.0 and harbor 0.31.0, and the first two and the last can't share one environment (NOTES.md). Tier 2's setup is not written.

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

### Tier 1 · One rented GPU

Tier 1 is written and has not run yet. Nothing below is a measurement unless it names a result file; the other numbers are settings from `tier1.toml` or my estimates, and they say so.

**Machine.** The brief asks for one H100 for about 15 hours. I plan to run Tier 1 on one A100 40 GB (`a2-highgpu-1g`, $2.20 an hour on spot, $3.67 on demand; prices in `gpu/README.md`). My Google Cloud project has no quota for the A100 80 GB, and a one-GPU H100 machine is sold only as spot, at $6.59 an hour. To fit in 40 GB, every training run is LoRA (rank 32, alpha 64, on every linear layer) with the base weights in bf16, not full fine-tuning: vLLM holds 35% of the GPU during GRPO, and full fine-tuning of a 1.7B model with fp32 weights, gradients and AdamW state needs about 27 GB by my arithmetic (1.7 billion parameters at 16 bytes each) before activations. I kept the brief's model, Qwen3-1.7B-Base. An L4 (24 GB, $0.51 an hour on spot) would hold the LoRA runs too, but it reads memory about five times slower than an A100, and GRPO spends much of its time generating, so I expect it to take several times longer for a similar cost, with more chances of being reclaimed. Nothing in the code depends on the GPU model.

**What I chose.** The brief gives no batch sizes or training lengths. Mine, all in `tier1.toml`: each GRPO rollout is 32 prompts with 8 replies each (256 replies of up to 1,024 tokens), split into 4 optimizer steps of 64 replies. The Countdown and GSM8K runs are 200 optimizer steps each (50 rollouts), step 9's rerun is 200 steps, and step 11's GRPO is the brief's 100. Learning rates are 2e-5 for GRPO and 1e-4 for SFT; I chose them and did not tune them. Every model is scored on Tier 0's 200 problems. Every result file records the whole config it ran with.

**Estimate.** My estimate before any run, worked out from the sizes above and not measured: about 5 to 7 hours of machine time in all, so about $11 to $16 on spot or $18 to $26 on demand. By part: setup and downloads (the 1.7B and 8B models, two environments) 0.5 h, the GPU smoke run 0.5 h, step 7 1.2 to 1.7 h, step 9 0.6 to 0.9 h, step 10 0.3 to 0.6 h, step 11 1 to 1.5 h (teacher traces, SFT, 100 GRPO steps and five evaluations), step 12 0.3 to 0.5 h. Step 11's table will have the measured GPU-hours of each model, and `results/gpu_runs.json` the machine time and cost.

**Running it.** From the repo root on my machine:

```bash
TERMINATION_ACTION=STOP gpu/gcp.sh create lab08 a2-highgpu-1g us-central1-a
gpu/gcp.sh setup lab08                           # copies the committed code, installs uv
                                                 # (if it reboots the machine, run it again)
gpu/gcp.sh run lab08 08-thinking tier1-smoke     # every step on tiny models, with vLLM
gpu/gcp.sh log lab08 08-thinking                 # wait until it prints step 12's lines
gpu/gcp.sh run lab08 08-thinking tier1           # steps 7 to 11, step 8 again, step 12
gpu/gcp.sh log lab08 08-thinking
gpu/gcp.sh fetch lab08 08-thinking               # copies results/ back
gpu/gcp.sh delete lab08
```

No step needs a Hugging Face token: the models and datasets are not gated (I checked each repo's page through the Hub's API on 31 December 2026).

`./run.sh tier1-smoke` runs steps 7 to 12 on tiny random models (`tiny.py`) with a few made-up problems, on the GPU, in the Tier 1 environment, so vLLM's colocate mode, its offline engine and its server, and Harbor, are exercised before the long run. Its files go to `outputs/`, not `results/`. `./run.sh tier1` is the real run.

Step 12 needs Docker on the VM, and `gpu/gcp.sh setup` does not install it. I have not checked whether Google's Deep Learning VM image has it. Before `tier1`, try `gcloud compute ssh lab08 --command "docker run --rm hello-world"`. If that fails, install it with `sudo apt-get install -y docker.io docker-compose-v2` and `sudo usermod -aG docker $USER`, then reconnect. Without Docker, `tier1` stops at step 12 with a message, after the other steps have run.

On a spot machine created with `TERMINATION_ACTION=STOP`, a reclaimed machine stops and keeps its disk. `gpu/gcp.sh start lab08` brings it back, and running `tier1` again resumes: a finished training run is skipped, an interrupted one resumes from its last checkpoint (every 20 optimizer steps for GRPO, 50 for SFT), an evaluation already made with the same settings is reused, the teacher's traces are made once, and a Harbor job with a result for every task is not run again.

Every Tier 1 step also runs on a laptop CPU with tiny random models: `./run.sh step7 --smoke`, then `step8` to `step12` with `--smoke`. That uses the lab's main environment and transformers' `generate` in place of vLLM, and step 12 checks its task set without Docker. It tests the plumbing, not the methods: a random model scores 0 everywhere.

Two environments: `tier1/` has torch 2.14.0, vLLM 0.35.0, transformers 5.25.1, TRL 1.20.0, PEFT 0.22.0, accelerate 1.16.0, datasets 5.2.0 and sympy 1.14.0 (TRL 1.20.0 supports vLLM up to 0.35.x, and vLLM 0.35.0 pins torch 2.14.0). `tier1-bench/` has Harbor 0.31.0, which can't share an environment with vLLM 0.35.0 (they need different fastapi versions; NOTES.md), so step 12 runs Harbor from there and Harbor's agent talks to the vLLM server over HTTP.

#### Step 7 · Reproduce R1-Zero in miniature

Status: not run yet. Needs: one NVIDIA GPU with 40 GB, on Linux (written for one A100 40 GB). Run: `./run.sh step7` (`--stage countdown` or `--stage gsm8k` runs one of the two)

Check: The Countdown data used by TinyZero is on Hugging Face as Jiayi-Pan/Countdown-Tasks-3to4. Mean reward should start near zero and rise; if it is flat, check the reward function on a few hand-made answers first.

- **Prompt.** Every prompt, in training and in evaluation, is R1-Zero's plain-text template ("A conversation between User and Assistant. ... User: {question} Assistant:"), ending with `<think>` so the reply starts inside the reasoning. The base model gets no chat template. vLLM stops a reply at `</answer>` or at the end-of-text token.
- **Rewards.** Only the two the brief allows. Correctness is 1 or 0: for Countdown, the text in the last `<answer>` block must use each given number exactly once, only + - * / and parentheses, and equal the target (it is evaluated by walking Python's syntax tree, never with `eval`); for GSM8K, the Tier 0 verifier compares it with the reference number. Format is 1 or 0, weighted 0.1: one reasoning part closed by `</think>`, then one non-empty answer block, then nothing.
- **The reward check, first.** Before training, the step scores 15 hand-made replies (`HAND_MADE` in `solution/step7.py`: right and wrong equations, a reused number, a number that isn't given, an attempt to call Python, text after the answer, a missing reasoning part) and stops unless each gets the score written next to it. The CPU tests run the same check. Writes `results/step7_reward_check.json`.
- **countdown.** GRPO from the base model on a seeded sample of 10,000 rows of TinyZero's Countdown data, pinned to a commit. TRL 1.20.0's `GRPOTrainer` with vLLM 0.35.0 in colocate mode, LoRA, a constant learning rate of 2e-5, temperature 1, no KL penalty, and R1-Zero's objective: each reply's loss averaged over its own tokens, rewards divided by their group's standard deviation, clipping at 0.2 on both sides. TRL's own default loss is already DAPO's, so the step sets these explicitly (NOTES.md).
- **gsm8k.** The same recipe on GSM8K's train split, again from the base model. This is the "RL model" of steps 10 to 12. Its LoRA adapters are also saved at step 100, for step 11.

Writes `results/step7_countdown.json` and `step7_gsm8k.json`: the training log, every rollout's mean reward, correctness, format, length and self-check share, the first and last rollouts' means, and the GPU-hours. The brief expects Countdown's reward to start near zero. On GSM8K the base model may already answer some questions right with this prompt, so that run's reward need not start near zero.

#### Step 8 · Watch three curves

Status: not run yet. Needs: step 7's outputs only (no GPU). Run: `./run.sh step8` (again after steps 9 and 11 to add their runs; `tier1` runs it after step 7 and after step 11)

Check: Save raw samples, not just counts, so you can show the behaviour shift with real outputs later.

- **The curves** come from GRPO's own reward function, which writes one line per rollout as it scores it: mean reward, mean reply length in tokens (up to and including `</answer>` or the end-of-text token), and the share of replies with a self-check. A self-check is one of a fixed list of words and phrases (`SELF_CHECKS` in `solution/tasks.py`): "wait", "let me check", "let me verify", "let's check", "double-check", "recheck", "verify" and its forms. It counts words, so a reply that says "verify" without checking anything counts, and "waiter" does not.
- **Raw samples.** Every reply of the first rollout (the model before training) and of each rollout that crosses a multiple of 50 steps is saved under `outputs/`. The step copies the first 16 replies of each of those rollouts (two prompts with all 8 replies each) to `results/step8_samples.json`, in full.

Writes `results/step8_curves.json`, `step8_curves.png` (one row per run, three panels, no shared axes) and `step8_samples.json`.

#### Step 9 · Apply the fixes

Status: not run yet. Needs: the GPU machine, after step 7. Run: `./run.sh step9`

Step 7's GSM8K run again, from the base model, with three settings changed and nothing else (`tier1_config.check` refuses any other difference):

- Dr. GRPO's loss normalization: `loss_type` "grpo" to "dr_grpo" (each reply's token losses are summed and divided by a constant, 1,024, instead of the reply's own length, which removes the bias toward short right answers and long wrong ones) and `scale_rewards` "group" to "none" (advantages are no longer divided by the group's standard deviation).
- DAPO's clip-higher: `epsilon_high` 0.2 to 0.28, so a token's probability ratio may rise to 1.28 before it is clipped.

Clip-higher only does something when a rollout feeds more than one optimizer step; with one, TRL 1.20.0 doesn't keep the rollout's log-probabilities and the ratio is always 1 (NOTES.md). That is why every GRPO run here splits each rollout into 4 optimizer steps.

One side effect to keep in mind when reading the result: dr_grpo divides every reply's loss by 1,024, not by its length, so at the same learning rate its updates are smaller whenever replies are shorter than 1,024 tokens. A slower rise in reward can come from that alone.

The step compares the two runs on reward and length at the start and the end, the length's slope (tokens per 100 steps, least squares), how jumpy the reward curve is (the mean absolute change between neighbouring rollouts), the share of tokens clipped (TRL's `clip_ratio/*` logs) and the largest gradient norm. Each run has one seed, so a difference in stability may be noise; I don't run repeats. Writes `results/step9_gsm8k_fixed.json`, `step9_fixes.json` and `step9_fixes.png`.

#### Step 10 · Test the sharpening claim

Status: not run yet. Needs: the GPU machine, after step 7. Run: `./run.sh step10`

Check: Use enough samples per problem for k = 64 (at least 64), and the unbiased pass@k estimator, so the large-k end is not noise.

- The base model and step 7's GSM8K model each write 64 replies to every one of the 200 problems, at temperature 0.6 and top-p 0.95 (my choice), with step 7's prompt. The step refuses to run with fewer than 64 samples per problem.
- pass@k for k from 1 to 64 uses the unbiased estimator 1 - C(n - c, k) / C(n, k), where c of n = 64 replies are right, averaged over problems (`metrics.pass_at_k`; a test checks it against counting every subset of a few samples). With n = 64, pass@64 is the share of problems with at least one right reply.
- The verdict is one sentence from two differences, RL minus base, at k = 1 and at k = 64, each with a 95% interval from resampling the 200 problems: "sharpened" if RL is better at k = 1 and not at k = 64 (what Yue et al. report), "expanded" if it is better at both, and otherwise a sentence saying what the numbers show (`metrics.verdict`). The step also reports the smallest k at which the base model is at least as good.
- The same samples give self-consistency (majority vote over the first 4, 8, 16 and 64 replies) for both models, with every drawn reply's tokens counted, for step 11's table.

The base model is scored with the same R1-Zero prompt; it was never trained on it, and a few-shot prompt might suit it better. Writes `results/step10_passk.json` and `step10_passk.png`.

#### Step 11 · Distill instead

Status: not run yet. Needs: the GPU machine, after step 7 (step 10 adds the self-consistency rows). Run: `./run.sh step11`

Check: S1K-1.1 is on Hugging Face as simplescaling/s1K-1.1. Keep the 100 GRPO steps identical to Tier 1's settings so only the starting point differs.

- **Why not s1K-1.1 or OpenThoughts3.** Their traces are far longer than this tier's budget of 1,024 reply tokens. I measured them on my laptop with the Qwen3 tokenizer (`./run.sh trace-lengths`, `results/step11_trace_lengths.json`): s1K-1.1's DeepSeek-R1 thinking traces have a median of 8,979 tokens, and 2 of its 1,000 fit in 1,024 (143 fit in 4,096). In one of OpenThoughts3's 120 files (10,000 math rows), the median reply is 16,701 tokens and none fits in 1,024 (8 fit in 4,096). A 1.7B model fine-tuned on them would write replies that GRPO's limit and the evaluation cut off. The dataset in the check is there; I measured it and did not use it.
- **traces.** Instead, Qwen3-8B (a stronger open model with the same tokenizer), in thinking mode with Qwen3's recommended sampling (temperature 0.6, top-p 0.95, top-k 20), answers 3,000 GSM8K train questions once each. A reply is kept if its thinking closed, its final part has a `\boxed{}` answer, the answer is right by the Tier 0 verifier, and the SFT reply built from it ("{thinking} `</think>` `<answer>` {answer} `</answer>`", step 7's format) has at most 1,024 tokens. The first 1,500 kept replies are the SFT data; the step stops if fewer than 1,000 pass (the brief asks for 1,000 to 2,000). Before generating, it checks that its prompt string is exactly what Qwen3-8B's own chat template makes. The teacher's generation time counts toward distillation's GPU-hours.
- **distill.** LoRA SFT of Qwen3-1.7B-Base on the traces (same adapter shape as GRPO), 3 epochs, learning rate 1e-4 with a cosine schedule, 16 sequences per step, loss on the replies only.
- **distill_rl.** 100 GRPO steps from the distilled model with step 7's GSM8K settings; only the starting point and the number of steps may differ (`tier1_config.check`). The seed and data are the same, so it sees the same prompts in the same order as the first 100 steps of step 7's GSM8K run, whose adapters were saved at step 100 for this comparison.
- **The table.** Every model answers the 200 problems greedily with the same prompt, decoding (up to 1,024 tokens) and answer extraction. Rows: the base model's greedy chain of thought, its self-consistency over step 10's samples (if step 10 ran), RL after 100 and after 200 steps, distillation, and distillation plus RL. Columns: accuracy with a 95% interval, mean tokens per answer, GPU-hours of training from the base model, GPU-hours of answering the 200 problems, and accuracy points gained over the base model's greedy answer per GPU-hour. GPU-hours are the seconds inside optimizer steps (generation included) and the seconds of generating the answers, on one GPU; loading models and saving checkpoints are not counted. Self-consistency's answering time is the 64-sample run's time scaled down by N/64, and the file says so.

Distillation and RL both learn from GSM8K train questions only, while half of the evaluation set is MATH-500, so both are tested partly away from what they trained on. Writes `results/step11_traces.json`, `step11_distill.json`, `step11_distill_rl.json` and `step11_table.json`.

#### Step 12 · Score it in Harbor

Status: not run yet. Needs: the GPU machine with Docker, after step 11. Run: `./run.sh step12` (`--local` checks the task set without Docker; that is not a Harbor run)

The brief asks for "the same Harbor scoreboard as the post-training topic", but the post-training lab's brief has no Harbor scoreboard: it scores GSM8K, MATH-500 and IFEval in its own harness (NOTES.md). So this step builds a Harbor task set from the 200 problems:

- **Tasks** (`solution/harbor_math.py`): one folder per problem. The instruction is the question; the agent's reply goes to `/app/reply.txt`; the task's verifier scores it with a copy of the Tier 0 verifier and the same answer extraction as the rest of Tier 1 (a test checks it gives the same score as the GRPO reward on hand-made replies). The container is `python:3.12-slim` with sympy 1.14.0. Each task's `solution/solve.sh` writes the right answer, so `harbor run -a oracle` checks the task set itself.
- **Agent** (`solution/harbor_agent.py`): Harbor's process calls the model; nothing runs in the container. It adds step 7's prompt to the question, asks the vLLM server's completions endpoint for one greedy reply with step 11's settings, and uploads the reply to `/app/reply.txt`.
- **Run.** The best checkpoint is the trained model with the highest greedy accuracy in step 11's table. For the base model and then that checkpoint, the step starts `vllm serve`, runs `harbor run` with 8 trials at a time, and stops the server.
- **Compare.** Harbor's score with step 11's greedy score of the same model, problem by problem. The prompt, decoding and extraction are the same, so they should agree except where vLLM's batching changes a greedy reply.

The best checkpoint is chosen on the same 200 problems it is then scored on, so its score is a little flattering. Writes `results/step12_harbor.json`.

#### What Tier 1 doesn't do, and what isn't tested

- Nothing in Tier 1 has run on a GPU. On a CPU, the tests run TRL's GRPO and SFT trainers on tiny random models (including a run that is stopped and resumed), the rollout record, the evaluation cache, the pass@k estimator and the Harbor task verifier. On my Mac with Docker Desktop I also ran Harbor 0.31.0 by hand on the smoke run's task set: with Harbor's oracle agent every task passed, and with the one-shot agent pointed at a stand-in server that always answers 7, the agent sent the Tier 1 prompt with the expected settings and only the task whose answer is 7 passed. That checks the task format, the verifier in the container and the agent, not a model, and I kept no log of it. vLLM (colocate mode, the offline engine and the server), bf16, and the real models and datasets are untested until `tier1-smoke` runs on the GPU machine.
- LoRA, not full fine-tuning, for every run. A full fine-tune might learn faster or differently; I haven't compared them here (the course's post-training lab, step 7, is where that comparison belongs).
- One seed and one learning rate per method, chosen and not tuned. On 200 problems, the 95% interval of an accuracy near 50% is about plus or minus 7 points (Tier 0's intervals show this), so smaller differences between rows may be noise.
- Tier 0 ran Qwen3-0.6B on MLX with chat prompts; Tier 1 runs Qwen3-1.7B-Base with R1-Zero's prompt. They share the 200 problems and the verifier, not the model, so Tier 1's rows don't belong in Tier 0's table or chart.
- The self-check share counts words, not actual checking.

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

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. It runs 124 tests: the verifier, the loops with a scripted model (no model download), the problem set, the long-document task and the fairness check, and Tier 1's code (`tests/test_tier1.py`): the rewards and the hand-made reward check, the self-check counter, the pass@k estimator, the config rules, TRL's GRPO and SFT trainers on tiny random models with a stopped and resumed run, the evaluation cache and the Harbor task verifier. `FLAB_CODE=starter` runs them against the starter, where the pieces marked TODO fail as intended.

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

Not measured yet: Tier 1 and Tier 2, apart from the trace lengths under step 11 (`step11_trace_lengths.json`, measured on my M5 Pro on 31 December 2026).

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
- Countdown data (TinyZero): https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4
- TinyZero: https://github.com/Jiayi-Pan/TinyZero
- Qwen3-8B (step 11's teacher): https://huggingface.co/Qwen/Qwen3-8B
- TRL 1.20.0's GRPO trainer, the version the code was checked against: https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_trainer.py
