# Lab 08 · Make a non-reasoning model think, then train it to

Course chapter 17, "Thinking loops without training", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `thinking`.

This lab builds an answer verifier, then compares thinking loops that need no training (chain of thought, self-consistency, best-of-N, self-refinement and budget forcing) on one fixed set of 200 maths problems, plotting accuracy against tokens spent. On a rented H100 it trains a small model to reason with GRPO and with distillation, and compares all the routes on accuracy per GPU-hour.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Tier 0 steps 1 to 5 ran on my M1 Pro (16 GB) with the numbers below. Step 6 (the recursive loop) ran on 29 December 2026 on my new Mac (M5 Pro, 48 GB) with `claude-haiku-5-5`, for $0.19. Tier 1 (steps 7 to 12) ran on 31 December 2026 on one rented A100 40 GB: 4.61 machine-hours, about $10.17 on spot (`results/gpu_runs.json`). Only 2 of the 44,800 replies its GRPO runs sampled earned the format reward, so they were in effect trained on correctness alone; the Tier 1 section says why. Tier 2 (steps 13 to 15) ran on 2 January 2027 (UTC) on Qwen3-0.6B, the model of Tier 0's chart, on two rented A100 40 GB machines: 6.25 machine-hours, about $13.77 on spot, and step 13's scores were also measured on my M5 Pro with Tier 0's MLX code. In short: step 13's length penalty either cut tokens on easy problems by 23% at the same overall accuracy, with 64 of the 68 easy problems right against 65 for the control run (α = 0.2, MLX), or by 55% with 57 of them right (α = 0.4), so the brief's aim of a third without losing accuracy was not met; step 14's trained merge step scored 0.590 against 0.570 for self-consistency at the same token count, a gap inside the noise; and step 15's reward-guided beam search scored below best-of-N at matched compute at every N, by margins inside the noise.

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

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine. I ran Tier 1 on one A100 40 GB rather than an H100, with LoRA instead of full fine-tuning; the Tier 1 section says why. Tier 2 also ran on A100 40 GB machines, on Qwen3-0.6B, in 6.25 machine-hours rather than 20 to 40 H100-hours; the Tier 2 section says why.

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

Tier 1 runs on a rented Linux machine with an NVIDIA GPU, in its own environments (`tier1/` and, for Harbor, `tier1-bench/`), which `./run.sh` uses for steps 7 to 12; the Tier 1 section lists their versions. The course pins Tier 1 to trl 1.20.0, vllm 0.35.0, datasets 5.2.0 and harbor 0.31.0, and the first two and the last can't share one environment (NOTES.md). Tier 2 (steps 13 to 15) runs on the same kind of machine, in the `tier1/` environment, with its settings in `tier2.toml`; step 13's `--mlx` part runs on a Mac in the main environment.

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

Tier 1 ran on 31 December 2026 on one rented A100 40 GB. Every number in this section comes from a file in `results/`; settings come from `tier1.toml`, and every result file records the config it ran with. Machine time and cost are in `results/gpu_runs.json`: 4.61 hours on one `a2-highgpu-1g` spot machine in us-central1-a, about $10.17 at the spot list price ($2.204 an hour, read on 29 December 2026; the invoice may differ), with no preemption. My estimate before the run was 5 to 7 hours.

The biggest surprise: **the format reward was almost never earned.** Only 2 of the 44,800 replies sampled during GRPO, across all four runs, passed the format check, which needs a `</think>`; none of the 288 replies saved in `results/step8_samples.json` contains one. The cause is in the base model (`./run.sh think-token`, `results/step7_think_token.json`). Qwen3-1.7B-Base ties its input and output embeddings, and its row for `</think>` is exactly equal to the rows of 25 other tokens of its tokenizer (mostly unused special tokens such as `<|im_start|>`, and `<think>`, the token every prompt here ends with). Equal rows give equal logits for every hidden state, so whatever the model learns, it gives `</think>` a probability of at most 1/26. The same vector also fills 68 rows past the tokenizer's vocabulary (ids 151669 to 151736), which no text can produce, so the row was never trained. LoRA leaves the embedding matrix as it is, so training couldn't change any of this. What the model writes in that place instead varies: in the saved replies, the last token before `<answer>` is never one of these rows (0 of 215 replies with an answer block); in the Countdown run it is most often ":", in step 9's run " **", and stray non-ASCII tokens (Thai, Hangul, emoji and others) make up most of them only in the distilled model's run and in the GSM8K run from step 96 on. GRPO was therefore trained on correctness alone, which is half of what the brief asks. The answer tags are ordinary text, so correctness, and everything measured from it, is unaffected. The hand-made reward check passed because my hand-made replies contain a literal `</think>`. If I ran it again I would either write the tags as text the tokenizer splits into ordinary tokens or train the embedding and output rows too (NOTES.md).

**Machine.** The brief asks for one H100 for about 15 hours. I ran Tier 1 on one A100 40 GB (`a2-highgpu-1g`, $2.20 an hour on spot, $3.67 on demand; prices in `gpu/README.md`). My Google Cloud project has no quota for the A100 80 GB, and a one-GPU H100 machine is sold only as spot, at $6.59 an hour. To fit in 40 GB, every training run is LoRA (rank 32, alpha 64, on every linear layer) with the base weights in bf16, not full fine-tuning: vLLM holds 35% of the GPU during GRPO, and full fine-tuning of a 1.7B model with fp32 weights, gradients and AdamW state needs about 27 GB by my arithmetic (1.7 billion parameters at 16 bytes each) before activations. PyTorch's peak memory in the GRPO runs was about 18 GB (in each run's record), next to vLLM's share. I kept the brief's model, Qwen3-1.7B-Base.

**What I chose.** The brief gives no batch sizes or training lengths. Mine, all in `tier1.toml`: each GRPO rollout is 32 prompts with 8 replies each (256 replies of up to 1,024 tokens), split into 4 optimizer steps of 64 replies. The Countdown and GSM8K runs are 200 optimizer steps each (50 rollouts), step 9's rerun is 200 steps, and step 11's GRPO is the brief's 100. Learning rates are 2e-5 for GRPO and 1e-4 for SFT; I chose them and did not tune them. Every model is scored on Tier 0's 200 problems.

**Running it.** From the repo root on my machine:

```bash
TERMINATION_ACTION=STOP gpu/gcp.sh create lab08 a2-highgpu-1g us-central1-a
gpu/gcp.sh setup lab08                           # copies the committed code, installs uv
                                                 # (if it reboots the machine, run it again)
gpu/gcp.sh docker lab08                          # installs Docker if missing (step 12's Harbor)
gpu/gcp.sh run lab08 08-thinking tier1-smoke     # every step on tiny models, with vLLM
gpu/gcp.sh log lab08 08-thinking                 # wait until it prints step 12's lines
gpu/gcp.sh run lab08 08-thinking tier1           # steps 7 to 11, step 8 again, step 12
gpu/gcp.sh log lab08 08-thinking
gpu/gcp.sh fetch lab08 08-thinking               # copies results/ back
gpu/gcp.sh delete lab08
```

No step needs a Hugging Face token: the models and datasets are not gated (I checked each repo's page through the Hub's API on 31 December 2026).

`./run.sh tier1-smoke` runs steps 7 to 12 on tiny random models (`tiny.py`) with a few made-up problems, on the GPU, in the Tier 1 environment, so vLLM's colocate mode, its offline engine and its server, and Harbor, are exercised before the long run. Its files go to `outputs/`, not `results/`. `./run.sh tier1` is the real run.

How the run went (details in `results/gpu_runs.json`): the first smoke run failed because vLLM started its engine as a forked process after the parent had already used CUDA; `run.sh` now sets `VLLM_WORKER_MULTIPROC_METHOD=spawn`, and the second smoke run passed. The first full run did steps 7 to 10 and stopped in step 11, because only 899 of the teacher's 3,000 replies passed the filters and I had asked for at least 1,000. I lowered that minimum to 800, and the second full run skipped the finished training runs and saved evaluations and did steps 11, 8 and 12.

On a spot machine created with `TERMINATION_ACTION=STOP`, a reclaimed machine stops and keeps its disk. `gpu/gcp.sh start lab08` brings it back, and running `tier1` again resumes: a finished training run is skipped, an interrupted one resumes from its last checkpoint (every 20 optimizer steps for GRPO, 50 for SFT), an evaluation already made with the same settings is reused, the teacher's traces are made once, and a Harbor job with a result for every task is not run again.

Every Tier 1 step also runs on a laptop CPU with tiny random models: `./run.sh step7 --smoke`, then `step8` to `step12` with `--smoke`. That uses the lab's main environment and transformers' `generate` in place of vLLM, and step 12 checks its task set without Docker. It tests the plumbing, not the methods: a random model scores 0 everywhere.

Two environments: `tier1/` has torch 2.14.0, vLLM 0.35.0, transformers 5.25.1, TRL 1.20.0, PEFT 0.22.0, accelerate 1.16.0, datasets 5.2.0 and sympy 1.14.0 (TRL 1.20.0 supports vLLM up to 0.35.x, and vLLM 0.35.0 pins torch 2.14.0). `tier1-bench/` has Harbor 0.31.0, which can't share an environment with vLLM 0.35.0 (they need different fastapi versions; NOTES.md), so step 12 runs Harbor from there and Harbor's agent talks to the vLLM server over HTTP.

#### Step 7 · Reproduce R1-Zero in miniature

Status: ran on 31 December 2026 on one A100 40 GB. Needs: one NVIDIA GPU with 40 GB, on Linux. Run: `./run.sh step7` (`--stage countdown` or `--stage gsm8k` runs one of the two)

Check: The Countdown data used by TinyZero is on Hugging Face as Jiayi-Pan/Countdown-Tasks-3to4. Mean reward should start near zero and rise; if it is flat, check the reward function on a few hand-made answers first.

- **Prompt.** Every prompt, in training and in evaluation, is R1-Zero's plain-text template ("A conversation between User and Assistant. ... User: {question} Assistant:"), ending with `<think>` so the reply starts inside the reasoning. The base model gets no chat template. vLLM stops a reply at `</answer>` or at the end-of-text token.
- **Rewards.** Only the two the brief allows. Correctness is 1 or 0: for Countdown, the text in the last `<answer>` block must use each given number exactly once, only + - * / and parentheses, and equal the target (it is evaluated by walking Python's syntax tree, never with `eval`); for GSM8K, the Tier 0 verifier compares it with the reference number. Format is 1 or 0, weighted 0.1: one reasoning part closed by `</think>`, then one non-empty answer block, then nothing. As above, the format reward was almost never earned. Since the run, GRPO's reward function prints a warning when the first five rollouts have no well-formed reply; it warns and does not stop the run (the run above had no such check).
- **The reward check, first.** Before training, the step scores 15 hand-made replies (`HAND_MADE` in `solution/step7.py`: right and wrong equations, a reused number, a number that isn't given, an attempt to call Python, text after the answer, a missing reasoning part) and stops unless each gets the score written next to it. All 15 did (`results/step7_reward_check.json`).
- **Training.** TRL 1.20.0's `GRPOTrainer` with vLLM 0.35.0 in colocate mode, LoRA, a constant learning rate of 2e-5, temperature 1, no KL penalty, and R1-Zero's objective: each reply's loss averaged over its own tokens, rewards divided by their group's standard deviation, clipping at 0.2 on both sides. TRL's own default loss is already DAPO's, so the step sets these explicitly (NOTES.md). countdown trains on a seeded sample of 10,000 rows of TinyZero's data; gsm8k on GSM8K's train split (7,473 rows), again from the base model. The gsm8k run is the "RL model" of steps 10 to 12, and its adapters were also saved at step 100 for step 11.

Results (`results/step7_countdown.json`, `step7_gsm8k.json`; each value is the mean over the first or the last three rollouts of 256 replies, sampled at temperature 1 from prompts the model trains on):

| Run | Mean reward, start | Mean reward, end | Mean length, start | Mean length, end | GPU-hours |
|---|---|---|---|---|---|
| countdown | 0.007 | 0.495 | 393 tokens | 627 tokens | 0.88 |
| gsm8k | 0.163 | 0.846 | 290 tokens | 174 tokens | 0.68 |

Check met for Countdown: the mean reward started near zero (0.004 in the first rollout) and rose, slowly for about 60 steps and then steadily, to between 0.42 and 0.62 in the last five rollouts. GSM8K started at 0.105 in the first rollout, since the base model answers some questions with this prompt already, and first passed 0.8 at step 68. GPU-hours are the time inside optimizer steps, generation included.

#### Step 8 · Watch three curves

Status: ran on 31 December 2026 (on the GPU machine, from steps 7, 9 and 11's records). Needs: step 7's outputs only (no GPU). Run: `./run.sh step8` (again after steps 9 and 11 to add their runs; `tier1` runs it after step 7 and after step 11)

Check: Save raw samples, not just counts, so you can show the behaviour shift with real outputs later.

- **The curves** come from GRPO's own reward function, which writes one line per rollout as it scores it: mean reward, mean reply length in tokens (up to and including `</answer>` or the end-of-text token), and the share of replies with a self-check. A self-check is one of a fixed list of words and phrases (`SELF_CHECKS` in `solution/tasks.py`): "wait", "let me check", "let me verify", "let's check", "double-check", "recheck", "verify" and its forms. It counts words, so a reply that says "verify" without checking anything counts.
- **Raw samples.** Every reply of the first rollout (the model before training) and of each rollout that crosses a multiple of 50 steps is saved on the machine; `results/step8_samples.json` has the first 16 replies of each of those rollouts (two prompts, all 8 replies each), in full. Check met.

![Reward, length and self-check share per rollout, one row per GRPO run](results/step8_curves.png)

What the curves show (`results/step8_curves.json`):

- **Countdown** looks most like R1-Zero. Replies grew from 353 tokens in the first rollout to a peak of 785 at step 116, then fell back to 571 by the end, while the reward kept rising. The share of replies with a self-check rose from 0.03 to a peak of 0.22 at step 76 and fell back to 0.04. Up to 59% of replies in a rollout hit the 1,024-token limit (step 120; 40% in the last rollout). So longer replies and more "wait"s came with the first gains and then gave way to shorter replies that try combinations in order.
- **GSM8K** went the other way: replies got shorter (from 323 tokens at step 8 to between 143 and 204 after step 100), self-checks stayed near zero (at most 0.027 of a rollout), and the reward rose fast. GSM8K's problems are easy enough for this model that the reward favoured short, direct solutions.
- **Distillation plus RL** (step 11) starts from the SFT model, whose own replies are in the teacher's style (the SFT data were Qwen3-8B's thinking traces): 943 tokens on average, 61% cut off at the limit, and a self-check in every reply (I take that habit to come from the traces, but I didn't count self-checks in the traces themselves). GRPO shortened them to 589 tokens in 100 steps and cut the share hitting the limit to 5%, while nearly every reply kept a self-check.

Sample replies, the end of each, from `results/step8_samples.json` (a language model picked these excerpts from the file; the text is the model's own):

- Countdown, step 0, numbers [48, 86, 38, 45] for 31: "... the system is retrained relative trains in cluster each acquire a batch of batch the supervision questions ..." (641 tokens, no answer). Another reply to the same prompt wrote an equation and then a new "User:" turn of its own.
- Countdown, step 96, numbers [1, 30, 49] for 78: "... How about: 30 + 1 + 49 - 10 = 78. Wait, 10 isn't among the given numbers. Let's try another combination: 49 - 30 + 1 = 18. Still not 78. ... How about: 49 - 1 + 30 = 78. Yes! That works. So, the equation is: <answer> 49 - 1 + 30 = 78 </answer>." (right, with a self-check)
- GSM8K, step 0: "... 9 pfennigs - 2 pfennigs = 7 pfennigs. 5. Answer: ⚃ 7 <answer> </answer>" (the right number, outside the tags: wrong). A stray token (⚃) sits where `</think>` belongs.
- GSM8K, step 196: "... 6. Nickels Ray has left: \( \frac{20}{5} = 4 \) nickels. aunque <answer> 4 </answer>" (right, 179 tokens; " aunque" in place of `</think>`).
- Distillation plus RL, step 0: "... I think that's it. So the answer should be 7 pfennigs. **Final Answer** Gerald will have \boxed{7} pfennigs left after buying the pie. โรงเรียน <answer> 7 </answer>" (right, 959 tokens; Thai in place of `</think>`).

#### Step 9 · Apply the fixes

Status: ran on 31 December 2026 on one A100 40 GB. Needs: the GPU machine, after step 7. Run: `./run.sh step9`

Step 7's GSM8K run again, from the base model, with three settings changed and nothing else (`tier1_config.check` refuses any other difference):

- Dr. GRPO's loss normalization: `loss_type` "grpo" to "dr_grpo" (each reply's token losses are summed and divided by a constant, 1,024, instead of the reply's own length, which removes the bias toward short right answers and long wrong ones) and `scale_rewards` "group" to "none" (advantages are no longer divided by the group's standard deviation).
- DAPO's clip-higher: `epsilon_high` 0.2 to 0.28, so a token's probability ratio may rise to 1.28 before it is clipped.

Clip-higher only does something when a rollout feeds more than one optimizer step; with one, TRL 1.20.0 doesn't keep the rollout's log-probabilities and the ratio is always 1 (NOTES.md). That is why every GRPO run here splits each rollout into 4 optimizer steps.

Results (`results/step9_fixes.json`, `step9_fixes.png`; start and end are the means of the first and last three rollouts):

| | GRPO (step 7) | Dr. GRPO loss + clip-higher |
|---|---|---|
| Mean reward, start / end | 0.163 / 0.846 | 0.151 / 0.855 |
| Mean length, start / end | 290 / 174 tokens | 259 / 219 tokens |
| Length slope over the run | -68 tokens per 100 steps | -19 tokens per 100 steps |
| Mean change in reward between rollouts | 0.050 | 0.048 |
| Share of tokens clipped (mean) | 0.36% | 0.15% |
| Gradient norm, mean / largest | 0.153 / 0.413 | 0.011 / 0.025 |
| GPU-hours | 0.68 | 0.67 |

![Reward, length and self-check share, GRPO against Dr. GRPO with clip-higher](results/step9_fixes.png)

What changed: replies shrank much less under Dr. GRPO's normalization (by 40 tokens rather than 117, and in the second half of the run they grew again, from 159 tokens at step 100 to 219 in the last rollout), which fits the length bias it removes: averaging each reply's loss over its own tokens rewards short right answers more. Reward rose at the same speed and ended at the same level, and the reward curves were equally jumpy, so I see no difference in stability at this size. The gradient norm was about 14 times smaller on average, as expected from dividing by 1,024 and dropping the division by the standard deviation, yet learning was not slower: AdamW scales each update by the gradient's running size. I had warned in my notes before the run that dr_grpo's updates would be smaller; that was wrong for AdamW. Clip-higher had little to act on: fewer than 0.4% of tokens were clipped in either run. Each run had one seed, so these differences could be noise; I didn't repeat them.

#### Step 10 · Test the sharpening claim

Status: ran on 31 December 2026 on one A100 40 GB. Needs: the GPU machine, after step 7. Run: `./run.sh step10`

Check: Use enough samples per problem for k = 64 (at least 64), and the unbiased pass@k estimator, so the large-k end is not noise.

The base model and step 7's GSM8K model (after 200 steps) each wrote 64 replies to every one of the 200 problems, at temperature 0.6 and top-p 0.95 (my choice), with step 7's prompt. pass@k uses the unbiased estimator 1 - C(n - c, k) / C(n, k), where c of n = 64 replies are right, averaged over problems (`metrics.pass_at_k`; a test checks it against counting every subset of a few samples). Check met.

| k | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| base model | 0.146 | 0.257 | 0.412 | 0.580 | 0.716 | 0.806 | 0.870 |
| after GRPO | 0.637 | 0.726 | 0.792 | 0.845 | 0.886 | 0.911 | 0.925 |

![pass@k for k from 1 to 64, base model and after GRPO](results/step10_passk.png)

The verdict the step wrote (`results/step10_passk.json`): "RL expanded the model: RL minus base is +49.0 points (95% interval +44.8 to +53.2) at pass@1 and +5.5 points (95% interval +1.5 to +10.0) at pass@64." The base model never caught up at any k up to 64. This is not what Yue et al. report, but I am not confident it means RL taught the model new maths. At k = 64 the gap comes from a few problems: in 64 tries, RL solved 15 problems the base model never solved, and the base model solved 4 that RL never did (11 neither solved). Only 64.7% of the base model's replies had an answer the reward can read (in the answer tags), against 94.1% after GRPO; the base model often reasons to the right number and then leaves the tags empty or puts it outside them (the step 0 sample above). That format failure could explain those 15 problems only if it clusters on particular problems, so that all 64 of the base model's tries at them fail the format; the result files don't save a per-problem parse rate, so I can't tell. A base model scored with a prompt it can follow, or with a lenient extractor, might catch up.

Self-consistency from the same samples (majority vote over each problem's first N replies, every reply's tokens counted):

| N | 4 | 8 | 16 | 64 |
|---|---|---|---|---|
| base model | 0.275 | 0.270 | 0.315 | 0.340 |
| after GRPO | 0.660 | 0.690 | 0.730 | 0.725 |

#### Step 11 · Distill instead

Status: ran on 31 December 2026 on one A100 40 GB, with 899 traces (the brief asks for 1,000 to 2,000). Needs: the GPU machine, after step 7 (step 10 adds the self-consistency rows). Run: `./run.sh step11`

Check: S1K-1.1 is on Hugging Face as simplescaling/s1K-1.1. Keep the 100 GRPO steps identical to Tier 1's settings so only the starting point differs.

- **Why not s1K-1.1 or OpenThoughts3.** Their traces are far longer than this tier's budget of 1,024 reply tokens. I measured them on my laptop with the Qwen3 tokenizer (`./run.sh trace-lengths`, `results/step11_trace_lengths.json`): s1K-1.1's DeepSeek-R1 thinking traces have a median of 8,979 tokens, and 2 of its 1,000 fit in 1,024 (143 fit in 4,096). In one of OpenThoughts3's 120 files (10,000 math rows), the median reply is 16,701 tokens and none fits in 1,024 (8 fit in 4,096). The dataset in the check is there; I measured it and did not use it.
- **traces.** Instead, Qwen3-8B (a stronger open model with the same tokenizer), in thinking mode with Qwen3's recommended sampling (temperature 0.6, top-p 0.95, top-k 20), answered 3,000 GSM8K train questions once each, in 1,138 seconds of generation. A reply is kept if its thinking closed, its final part has a `\boxed{}` answer, the answer is right by the Tier 0 verifier, and the SFT reply built from it ("{thinking} `</think>` `<answer>` {answer} `</answer>`", step 7's format) has at most 1,024 tokens. Before generating, the step checked that its prompt string is exactly what Qwen3-8B's own chat template makes.
- **distill.** LoRA SFT of Qwen3-1.7B-Base on the traces (same adapter shape as GRPO), 3 epochs (171 optimizer steps), learning rate 1e-4 with a cosine schedule, 16 sequences per step, loss on the replies only.
- **distill_rl.** 100 GRPO steps from the distilled model with step 7's GSM8K settings; only the starting point and the number of steps differ (`tier1_config.check`). The seed and data are the same, so it saw the same prompts in the same order as the first 100 steps of step 7's GSM8K run, whose adapters were saved at step 100 for this comparison.

How the traces were filtered (`results/step11_traces.json`):

| Teacher replies | Thinking closed within 1,536 tokens | Final part has a `\boxed{}` answer | Answer right | SFT reply fits in 1,024 tokens |
|---|---|---|---|---|
| 3,000 | 1,804 | 1,320 | 1,314 | 899 |

The teacher was almost always right when it finished (1,314 of 1,320 boxed answers), but 40% of its replies were still thinking at the 1,536-token limit, and of the 1,314 right ones, a third were too long to fit in 1,024 tokens. The 899 kept traces have a median of 806 reply tokens. I had required at least 1,000 and lowered that to 800 after this run (NOTES.md). The SFT loss fell from 0.85 to 0.36 over the three epochs (`results/step11_distill.json`).

The table (`results/step11_table.json`). Every model answers the 200 problems greedily (one reply each, up to 1,024 tokens) with the same prompt and extraction, except the self-consistency rows, which vote over step 10's samples. Training GPU-hours count from the base model, including the teacher's 0.32 hours of generation for both distillation rows; answering GPU-hours are the time to generate the 200 replies.

| Method | Accuracy | 95% interval | Tokens per answer | Training GPU-hours | Answering GPU-hours |
|---|---|---|---|---|---|
| base model, greedy chain of thought | 0.175 | 0.129 to 0.234 | 530 | 0 | 0.003 |
| base model, self-consistency, N = 16 | 0.315 | 0.255 to 0.382 | 4,664 | 0 | 0.025 |
| base model, self-consistency, N = 64 | 0.340 | 0.278 to 0.408 | 18,626 | 0 | 0.100 |
| RL (GRPO from base), 100 steps | 0.645 | 0.577 to 0.708 | 265 | 0.34 | 0.002 |
| RL (GRPO from base), 200 steps | 0.635 | 0.566 to 0.699 | 305 | 0.68 | 0.002 |
| distillation (SFT on teacher traces) | 0.070 | 0.042 to 0.114 | 1,008 | 0.42 | 0.005 |
| distillation + RL (100 GRPO steps) | 0.515 | 0.446 to 0.583 | 774 | 0.88 | 0.004 |

The self-consistency rows' answering time is the 64-sample run's time scaled by N/64, not measured on its own; the file also has N = 4 and 8 and a column of accuracy points gained per GPU-hour, which I leave out here because it divides by an answering time of a few seconds for the inference rows and so isn't comparable with the training rows.

What it shows:

- **RL from the base model was the most accurate route here, and the cheapest of the trained ones.** 100 GRPO steps (0.34 GPU-hours) took greedy accuracy from 0.175 to 0.645; 100 more steps added nothing (0.635). Self-consistency on the base model needs no training and reached 0.340 at 64 samples per problem, for about 35 times the tokens of one greedy answer and 0.10 GPU-hours of answering the 200 problems.
- **Distillation alone made things worse**: 0.070, below the base model. The distilled model's greedy answers average 1,008 tokens, close to the 1,024 limit, and when GRPO first sampled it (temperature 1, on GSM8K train questions) 61% of replies hit the limit and 36% were right (the first rollout in `results/step11_distill_rl.json`). So it copied the teacher's long, self-checking style without finishing within the budget; I suspect greedy decoding made it loop even more, but the greedy replies weren't kept, so I can't check. It also can't write `</think>` (above), which is where the teacher's traces end their thinking. 899 traces, LoRA and three epochs may simply be too little for a 1.7B model to learn this style properly.
- **Distillation plus RL, at the same 100 GRPO steps, reached 0.515**, against 0.645 for RL from the base model, and cost 0.88 GPU-hours against 0.34. Only the starting point differed, as the check asks. My reading is that the distilled start was a handicap: much of GRPO's 100 steps went into shortening replies (from 943 to 589 tokens on average) that the base model never made long.
- Half the problems are MATH-500, which neither route trained on, and the 95% intervals are about 13 points wide, so only the large gaps (base against RL, distillation against everything) are clear.

#### Step 12 · Score it in Harbor

Status: ran on 31 December 2026 on the GPU machine, with Docker. Needs: the GPU machine with Docker, after step 11. Run: `./run.sh step12` (`--local` checks the task set without Docker; that is not a Harbor run)

The brief asks for "the same Harbor scoreboard as the post-training topic", but the post-training lab's brief has no Harbor scoreboard: it scores GSM8K, MATH-500 and IFEval in its own harness (NOTES.md). So this step builds a Harbor task set from the 200 problems:

- **Tasks** (`solution/harbor_math.py`): one folder per problem. The instruction is the question; the agent's reply goes to `/app/reply.txt`; the task's verifier scores it with a copy of the Tier 0 verifier and the same answer extraction as the rest of Tier 1 (a test checks it gives the same score as the GRPO reward on hand-made replies). The container is `python:3.12-slim` with sympy 1.14.0. Each task's `solution/solve.sh` writes the right answer, so `harbor run -a oracle` checks the task set itself.
- **Agent** (`solution/harbor_agent.py`): Harbor's process calls the model; nothing runs in the container. It adds step 7's prompt to the question, asks the vLLM server's completions endpoint for one greedy reply with step 11's settings, and uploads the reply to `/app/reply.txt`.
- **Run.** The best checkpoint is the trained model with the highest greedy accuracy in step 11's table: GRPO from the base model after 100 steps. For the base model and then that checkpoint, the step started `vllm serve`, ran `harbor run` with 8 trials at a time, and stopped the server.

Results (`results/step12_harbor.json`):

| Model | Harbor accuracy | Step 11's greedy accuracy | Same verdict on |
|---|---|---|---|
| base model | 0.170 | 0.175 | 181 of 200 problems |
| RL, 100 steps (the best checkpoint) | 0.650 | 0.645 | 189 of 200 problems |

No trial errored, and every prompt Harbor's agent built matched step 11's. The totals agree within one problem, but individual problems disagree more than I expected for greedy decoding with the same prompt and settings: 19 for the base model (9 right only in Harbor, 10 right only in step 11) and 11 for the RL model (6 and 5). The two runs use different vLLM engines (the offline engine with all 200 prompts in one batch, and the server with up to 8 requests at a time), and in bf16 a different batch can change a greedy reply a few hundred tokens in; that is my guess, and I can't confirm it because the replies of both runs stayed on the machine. The best checkpoint was chosen on the same 200 problems it is scored on, so its score is a little flattering.

#### What Tier 1 doesn't do, and what isn't tested

- The format reward was earned by 2 of 44,800 replies (above), so this is in effect GRPO with a correctness reward only.
- LoRA, not full fine-tuning, for every run. A full fine-tune might learn faster or differently, and it would also train the `</think>` row; I haven't compared them here (the course's post-training lab, step 7, is where that comparison belongs).
- One seed and one learning rate per method, chosen and not tuned. On 200 problems the 95% intervals are about 13 points wide, so smaller differences between rows may be noise.
- 899 traces for distillation, not the brief's 1,000 to 2,000, from my own teacher run rather than s1K or OpenThoughts.
- The step 10 verdict is confounded with the base model's trouble with the answer format.
- The greedy replies behind steps 11 and 12 and the Harbor job folders were not copied back, so the per-problem differences in step 12 can't be inspected.
- Tier 0 ran Qwen3-0.6B on MLX with chat prompts; Tier 1 runs Qwen3-1.7B-Base with R1-Zero's prompt. They share the 200 problems and the verifier, not the model, so Tier 1's rows don't belong in Tier 0's table or chart.
- The self-check share counts words, not actual checking.

### Tier 2 · Stretch

Tier 2 ran on 2 January 2027 (UTC) on two rented A100 40 GB machines at once, one for step 13 and one for steps 14 and 15. Every number in this section comes from a file in `results/`; settings come from `tier2.toml`, and every result file records the config it ran with. Machine time and cost are in `results/gpu_runs.json`: 6.25 machine-hours on two `a2-highgpu-1g` spot machines in us-central1-b (2.20 hours for step 13, 4.05 hours for the GPU smoke run and steps 14 and 15), about $13.77 at the spot list price ($2.204 an hour), with no preemption. My estimate before the runs was 4 to 5 machine-hours in all; the merge step's training, with its long prompts, and step 15's labels took longer than I guessed. gcloud's login expired during the runs, so I copied the results back with scp and the Compute Engine ssh key and stopped each machine from inside (`sync`, then `sudo poweroff`); the hours end there.

**Which model.** The brief asks for the new point of step 13 on the Tier 0 curve, and steps 14 and 15 compare with self-consistency and best-of-N, which are Tier 0's methods. Tier 0's curve is Qwen3-0.6B with a chat prompt; Tier 1's models are Qwen3-1.7B-Base with R1-Zero's prompt, and (as the Tier 1 section says) their rows don't belong on Tier 0's chart. So all of Tier 2 uses Qwen3-0.6B at Tier 0's pinned commit, with Tier 0's prompt (the chat template with thinking off), Tier 0's sampling (temperature 0.7, top-p 0.95, at most 768 new tokens) and Tier 0's verifier. What Tier 2 takes from Tier 1 is the code: TRL's GRPO trainer with vLLM in colocate mode, LoRA (rank 32 on every linear layer), the resumable checkpoints and the GPU clock (`solution/train.py`), and the Tier 1 environment (`tier1/`). Tier 1's trained models were not kept when its machine was deleted, and they are the wrong model for these comparisons anyway.

**What "thinking" means here.** Step 13 shortens the visible chain of thought of the non-thinking mode, the reply Tier 0's greedy point measures. Qwen3-0.6B's thinking mode (Tier 0's step 4) mostly did not close its thoughts within 1,024 tokens, so GRPO on it would have been trained mostly on cut-off replies.

**Machine and size.** The brief budgets one H100 for 20 to 40 hours. My cap for Tier 2 was $80, and I kept to A100 40 GB machines, a third of an H100's spot price (`a2-highgpu-1g`, $2.204 an hour on spot). A 0.6B model makes every run small: each GRPO run is 200 optimizer steps (50 rollouts of 32 prompts x 8 replies), as in Tier 1.

**Running it.** From the repo root:

```bash
TERMINATION_ACTION=STOP MAX_RUN=8h gpu/gcp.sh create lab08t2 a2-highgpu-1g us-central1-b
gpu/gcp.sh setup lab08t2
gpu/gcp.sh run lab08t2 08-thinking tier2-smoke   # steps 13 to 15 on tiny random models, with vLLM
gpu/gcp.sh run lab08t2 08-thinking tier2         # steps 13, 14 and 15 (I split them over two machines)
gpu/gcp.sh fetch lab08t2 08-thinking
gpu/gcp.sh delete lab08t2
```

Then, for step 13's MLX scores, copy each run's LoRA adapters (about 80 MB each) from `outputs/solution/tier2/models/step13-alpha-*/adapter` on the machine into the same place here, and run `./run.sh step13 --mlx` on a Mac. Every Tier 2 step also runs on a laptop CPU with tiny random models: `./run.sh step13 --smoke` (and `step14`, `step15`).

**Checked against the pinned versions.** The Tier 2 code relies on these behaviours, which I read in the pinned source: vLLM 0.35.0 loads no generation config with `generation_config="vllm"`, so Qwen3-0.6B's own sampling defaults don't leak in ([`vllm/config/model.py`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/model.py)); a reply's `stop_reason` is the stop string or stop token id that ended it, or None when it ended with the end-of-text token ([`vllm/outputs.py`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/outputs.py)), which is how step 15 tells a finished beam from a finished step; TRL 1.20.0 passes every reward function `completion_ids` and `trainer_state` (`_calculate_rewards`), which step 13's penalty and the rollout record use, and its `dr_grpo` loss divides the summed token losses by the number of replies times `max_completion_length`, a constant (`_compute_loss`), both in [`trl/trainer/grpo_trainer.py`](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_trainer.py).

#### Step 13 · Shorten thinking

Status: ran on 2 January 2027 on one A100 40 GB (training and vLLM scores), then on my M5 Pro (MLX scores). Needs: one NVIDIA GPU with 40 GB, on Linux; then a Mac for `--mlx`. Run: `./run.sh step13` on the GPU machine, then `./run.sh step13 --mlx` on a Mac after copying the adapters back (`--plot` redraws the chart from the result files).

Brief's aim: cut tokens on easy problems by a third without losing accuracy, and show the new point on the Tier 0 curve.

- **The penalty.** A right reply's reward is 1 − α · sigmoid((length − mean) / std), where the mean and standard deviation are over the right replies to the same prompt in the rollout; a wrong reply gets 0 whatever its length. This is the reward of [Arora and Zanette (2025)](https://arxiv.org/abs/2502.04463) (their equations 4 and 5, checked in the paper's HTML version). A right answer always beats a wrong one, and among right answers the shorter ones earn more. The paper tried α up to 0.4; I ran α = 0.2 and 0.4.
- **A control run.** GRPO changes length on its own (Tier 1's GSM8K run, step 7, got 40% shorter with no penalty at all). So a third run, α = 0, trains on correctness alone with everything else the same, and every run uses Dr. GRPO's loss, which has no length bias of its own (Tier 1's step 9). The three runs see the same prompts in the same order.
- **Training.** From Qwen3-0.6B, LoRA, 200 optimizer steps each, on GSM8K's and MATH's train splits (14,898 questions after dropping duplicates; MATH-500's problems are from MATH's test split, and no training question equals one of the 200).
- **Easy problems**, fixed before training from Tier 0's own samples of this model (`results/step3_samples.json`): the 68 of the 200 where at least 12 of the 16 samples were right (38 GSM8K, 30 MATH-500). The untrained model gets 67 of them right greedily.
- **Scoring.** Every model answers the 200 problems greedily, at most 768 tokens, scored by Tier 0's verifier, twice: with vLLM on the GPU machine (`results/step13_length.json`), and with Tier 0's own MLX code on my Mac (`results/step13_mlx.json`), so the new points sit on Tier 0's curve measured the way everything else on it was. I reran the untrained model on the Mac too, to see how far a rerun of the same code moves: 0.505 instead of Tier 0's 0.520, with the same verdict on 179 of 200 problems (the M1 Pro and the M5 Pro don't give identical greedy replies).

![Tier 0's curve with step 13's greedy points](results/step13_curve.png)

Results, MLX (Tier 0's harness; `results/step13_mlx.json`). "Cut" is the drop in mean tokens on the 68 easy problems against Tier 0's greedy run:

| Model | Accuracy | 95% interval | Tokens per answer | Easy: tokens | Easy: cut | Easy: right | Cut off at 768 |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B (Tier 0's greedy point) | 0.520 | 0.451 to 0.588 | 419 | 285 | | 67 of 68 | 33 |
| Qwen3-0.6B, rerun on my M5 Pro | 0.505 | 0.436 to 0.574 | 427 | 294 | | 67 of 68 | 34 |
| GRPO, correctness only (α = 0) | 0.515 | 0.446 to 0.583 | 448 | 282 | 1% | 65 of 68 | 44 |
| GRPO + length penalty, α = 0.2 | 0.520 | 0.451 to 0.588 | 362 | 221 | 23% | 64 of 68 | 37 |
| GRPO + length penalty, α = 0.4 | 0.470 | 0.402 to 0.539 | 264 | 127 | 55% | 57 of 68 | 19 |

Tier 0's greedy run was on the M1 Pro and the trained models were scored on the M5 Pro, so the rerun on the M5 Pro is the like-for-like reference. Against it (`results/tier2_comparisons.json`), the cut on easy problems is 4% for α = 0, 25% for α = 0.2 and 57% for α = 0.4, and overall accuracy moves by +1.0 points (95% interval −4.0 to +6.5), +1.5 (−4.5 to +7.5) and −3.5 (−9.5 to +2.5).

The same models scored with vLLM on the GPU machine (`results/step13_length.json`; the cut is against the untrained model scored the same way):

| Model | Accuracy | 95% interval | Tokens per answer | Easy: tokens | Easy: cut | Easy: right | Cut off at 768 |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 0.495 | 0.426 to 0.564 | 426 | 297 | | 67 of 68 | 34 |
| GRPO, correctness only (α = 0) | 0.490 | 0.422 to 0.559 | 457 | 284 | 4% | 66 of 68 | 46 |
| GRPO + length penalty, α = 0.2 | 0.520 | 0.451 to 0.588 | 360 | 211 | 29% | 66 of 68 | 35 |
| GRPO + length penalty, α = 0.4 | 0.500 | 0.431 to 0.569 | 254 | 128 | 57% | 56 of 68 | 15 |

What it shows:

- **The penalty shortens, and the control shows it is the penalty.** On correctness alone, replies did not get shorter (the right replies in a rollout averaged 322 tokens in the first three rollouts and 325 in the last three). With α = 0.2 they fell to 220 and with α = 0.4 to 157 (`runs.*.rollouts` in `step13_length.json`), and the greedy answers on easy problems shrank by 23% and 55% (MLX).
- **The brief's aim was not met by either run.** On the easy problems the fair reference for accuracy is the control run (α = 0), not the untrained model: the easy set was picked from the untrained model's own samples, so its 67 of 68 is flattered by that choice. α = 0.2 kept overall accuracy (0.520, against 0.515 for the control and 0.520 for Tier 0's point) and got 64 of the 68 easy problems right against the control's 65 (vLLM: 66 and 66), but it cut only 23% of the tokens on easy problems by MLX (25% against the same-Mac rerun) and 29% by vLLM, short of a third. α = 0.4 cut more than half, but it got 57 of the easy problems right against the control's 65 (vLLM: 56 against 66). Overall it scored 0.470 by MLX, −3.5 points against the untrained model rerun on the same Mac (95% interval −9.5 to +2.5) and −5.0 against Tier 0's point (−11.0 to +1.0), and 0.500 against 0.495 by vLLM (+0.5, −6.0 to +7.0). It also ran into the 768-token limit less often (19 cut-off replies against 33 by MLX, 15 against 34 by vLLM), which may be part of why its overall accuracy held up better than its accuracy on easy problems; I did not test that. So by the step's written rule (at least a third fewer tokens on easy problems, overall accuracy not below the untrained model's) α = 0.4 passes on vLLM and fails on MLX, and by both scorers it did worse on easy problems than the control. I read that as "not met": somewhere between α = 0.2 and 0.4 there is probably a setting that cuts a third and keeps easy problems right, but I did not search for it on the 200 problems, which would tune on the test set.
- **What the short answers lose.** I read four of the twelve easy problems the α = 0.4 model lost under vLLM: each reply is a third to a half as long as the untrained model's and writes out less of the working; two compute something other than what was asked, and one is a plain addition slip. The slip from GSM8K (problem 424, answer 570): "4 buses × 60 = 240 employees, 6 minibuses × 30 = 180 employees, 10 minivans × 15 = 150 employees. Total = 240 + 180 + 150 = **670 employees**" (98 tokens; the untrained model wrote 281 and got it right). The replies themselves are not committed (they are in `outputs/`, copied from the machine); the per-problem scores and lengths are in `per_problem` of the result files.
- On the chart, α = 0.2 sits to the left of Tier 0's greedy point at the same accuracy: the cheapest way to 0.52 on this chart. Its vLLM diamond is hidden under its MLX star (0.520 at 360 and 362 tokens).
- GPU time, inside optimizer steps (generation included): 0.65, 0.64 and 0.61 hours for α = 0, 0.2 and 0.4 (`runs.*.record.gpu_hours`). With model loading and saving, each run's process took 0.68, 0.66 and 0.63 hours.

#### Step 14 · Think in parallel

Status: ran on 2 January 2027 on one A100 40 GB. Needs: one NVIDIA GPU with 40 GB, on Linux. Run: `./run.sh step14`

Brief's task: generate four paths with a shared prompt, train a merge step that reads all four and answers, and compare with self-consistency at the same token count.

- **Paths.** Qwen3-0.6B writes four paths per question with Tier 0's prompt and sampling. The four come from one vLLM request with n = 4, so the prompt is read once and its cache is shared.
- **The merge step** is Qwen3-0.6B trained with GRPO (LoRA, 200 optimizer steps) to read the question and four paths and give a final answer; its reward is 1 for a right answer (Tier 0's verifier) and 0 otherwise. Its prompt (`MERGE` in `solution/step14.py`) says some attempts may be wrong or unfinished and asks it to compare them, explain briefly and box the answer. It trained on the paths of 2,400 training questions, generated once before training (55% of those paths were right; on 868 of the 2,400 questions the four paths disagreed on being right). Its replies were capped at 384 tokens.
- **The comparison**, on the 200 problems: the model sampled 16 replies per problem (these are also step 15's best-of-N candidates), and the first four are the paths. The trained merge step answers greedily over them, and so does the untrained model with the same prompt, to show what the training added. Self-consistency votes over the first N of the same 16 samples, for N = 1 to 16. Cost is generated tokens, as on Tier 0's chart: the four paths plus the merge step's reply. The merge step also reads its whole prompt (the chat template, the instruction, the question and the four paths), 1,817 tokens per problem on average; that is prompt processing, not generation, and the comparison leaves it out. "The same token count" is the smallest N whose self-consistency generates at least as many tokens.

Results (`results/step14_parallel.json`):

| Method | Accuracy | 95% interval | Generated tokens per problem |
|---|---|---|---|
| one sample (the first path) | 0.465 | 0.397 to 0.534 | 420 |
| self-consistency, N = 4 (the same four paths) | 0.550 | 0.481 to 0.617 | 1,668 |
| **four paths + trained merge step** | **0.590** | 0.521 to 0.656 | 1,831 (1,668 + 163) |
| four paths + untrained merge step | 0.515 | 0.446 to 0.583 | 1,962 (1,668 + 294) |
| self-consistency, N = 5 (the same token count) | 0.570 | 0.501 to 0.637 | 2,075 |
| self-consistency, N = 6 | 0.585 | 0.516 to 0.651 | 2,488 |
| self-consistency, N = 16 | 0.625 | 0.556 to 0.689 | 6,660 |
| pass@4 over the four paths (ceiling for choosing) | 0.700 | | 1,668 |

![Self-consistency for N = 1 to 16 and the merge step](results/step14_parallel.png)

What it shows:

- **The trained merge step beat self-consistency at the same token count, by a margin inside the noise.** 0.590 against 0.570 for self-consistency with N = 5: +2.0 points, 95% interval −3.0 to +7.0 (from resampling the problems). Against voting over the same four paths it is +4.0 (−0.5 to +8.5). It matched self-consistency with six samples (0.585) for three quarters of the tokens. One seed and 200 problems can't separate these.
- **Training helped.** The trained merge step beat the untrained one, reading the same four paths, by 7.5 points (0.590 against 0.515; paired 95% interval +2.5 to +12.5, `results/tier2_comparisons.json`). Untrained, it scored below a plain vote over the same paths, and 75 of its 200 replies ran into the 384-token limit (it tends to solve the problem again). Trained, it cut off 7, wrote 163 tokens on average, and on the training questions its reward rose from 0.56 to 0.76 over the run (means of the first and last three rollouts).
- **How it differs from a vote.** Against the majority of the same four paths, the trained merge step was right on 16 problems where the vote was wrong and wrong on 8 where the vote was right. It solved one problem none of the four paths solved. pass@4 is 0.700: on 140 problems at least one path was right, and the merge step got 117 of them, so on 23 it missed a right path.
- Self-consistency from vLLM's samples agrees with Tier 0's (MLX) at N = 4 (0.550 against 0.545) and differs by a few points elsewhere (0.625 against 0.595 at N = 16); the intervals overlap.
- GPU time: 1.81 hours inside optimizer steps for the merge step's training, plus 82 seconds to sample the 16 replies per problem (`merge_run.record.gpu_hours`, `samples_seconds`). The merge step's prompts are about 1,800 tokens long, which makes each optimizer step slower than step 13's. 2 of the 2,400 training prompts were longer than the 3,712-token limit and were dropped.

#### Step 15 · Guide a search

Status: ran on 2 January 2027 on one A100 40 GB. Needs: one NVIDIA GPU with 40 GB, on Linux, after step 14 (it uses step 14's 16 samples per problem). Run: `./run.sh step15` (`--stage labels`, `prm` or `search` runs one part)

Brief's task: train a small process reward model (PRM) on step labels from the lab's verifier, then run reward-guided beam search, and compare with best-of-N at matched compute.

- **Steps.** A step is a stretch of a reply up to and including a blank line. Qwen3-0.6B writes its solutions in short paragraphs and headings, so this splits its replies into about 14 steps on average (at most 16; later ones are joined into the last).
- **Step labels, from the verifier** (Math-Shepherd's method, `solution/prm.py`). The model answered 1,000 training questions (GSM8K and MATH train, none of step 14's), 4 replies each. From each reply cut after each of its steps, it wrote 4 completions, and the step's label is the share of them that Tier 0's verifier marks right; the last step's label is whether the reply itself is right. That made 57,771 labelled steps from 215,084 completions (57 million generated tokens, 1.04 hours on the A100; `results/step15_labels.json`). 57% of the 4,000 replies were right.
- **The PRM** is Qwen3-0.6B with one linear output on its last hidden layer, read at the last token of each step, fully fine-tuned (not LoRA) with binary cross-entropy against the labels: 2 epochs, 224 optimizer steps, 3 minutes of GPU time, on the replies of 900 questions. On the 100 held-out questions (400 replies), its score at the last step separates right replies from wrong ones with an AUC of 0.91 (mean score 0.74 for right replies, 0.21 for wrong ones), and its score at earlier steps predicts whether any completion from there was right with an AUC of 0.86 (`results/step15_prm.json`).
- **Best-of-N** picks, among the first N of step 14's 16 samples per problem, the reply whose last step the PRM scores highest. For reference the file also has the lowest step score as the pick, a vote weighted by the PRM's scores, and the plain majority vote, all over the same samples.
- **Beam search** (`prm.beam_search`) grows N candidates per problem at each step: the first step is sampled N times, the PRM scores every candidate, the best N / 4 are kept, and each is extended by 4 sampled next steps (vLLM stops a step at a blank line). Finished candidates are set aside, the search ends once N / 4 have finished, and the answer is the finished candidate with the highest PRM score. Sampling is Tier 0's (temperature 0.7, top-p 0.95), and a path is at most 768 tokens.
- **Matched compute** is generated tokens per problem, the measure of Tier 0's chart, with every pruned candidate counted. Each iteration of beam search generates N candidates per problem, as many as best-of-N has paths, so the same N is roughly the same cost; the table gives both measured. The PRM's own reading is not in that count and is much larger for beam search, which scores every prefix again at each step (about 30,000 tokens read per problem at N = 4 and 106,000 at N = 16, against 524 per sample for best-of-N).

Results (`results/step15_search.json`; the best-of-N rows are the same in both runs, since they score fixed samples):

| N | Best-of-N, PRM last step | Tokens | Beam search (run 2) | Tokens | Beam minus best-of-N (95% interval) | Beam search (run 1) |
|---|---|---|---|---|---|---|
| 4 | 0.590 | 1,668 | 0.540 | 1,583 | −5.0 (−11.5 to +1.0) | 0.520 |
| 8 | 0.610 | 3,322 | 0.585 | 3,127 | −2.5 (−8.5 to +3.5) | 0.530 |
| 16 | 0.590 | 6,660 | 0.535 | 6,035 | −5.5 (−12.0 to +1.0) | 0.520 |

Over the same samples (`best_of_n` in the same file):

| N | Majority vote | PRM-weighted vote | Best-of-N, lowest step score |
|---|---|---|---|
| 4 | 0.550 | 0.585 | 0.565 |
| 8 | 0.610 | 0.645 | 0.540 |
| 16 | 0.625 | 0.645 | 0.540 |

![Beam search and best-of-N against generated tokens](results/step15_search.png)

What it shows:

- **Beam search scored below best-of-N at matched compute, by margins inside the noise**, at every N and in both runs: by 2.5 to 5.5 points in the second run, with beam search spending 5 to 9% fewer tokens. All three 95% intervals include 0, and the rerun moved beam search by up to 5.5 points; what the six comparisons share is their direction. More candidates did not help beam search either: N = 16 was no better than N = 4.
- **Beam search is noisy from run to run.** I ran the search twice: the first run's comparison table came out empty because of a bug in how it matched the two methods (fixed in bc08ada; its other numbers are in `results/step15_search_first_run.json`), and the rerun with the same PRM and settings gave 0.540, 0.585 and 0.535 where the first gave 0.520, 0.530 and 0.520. vLLM's sampling in beam search was not seeded per request, so the two runs sampled different steps. Differences of 5 points between two runs of the same method mean the table above says little about any single N.
- **The PRM is useful as a judge of finished replies, less so as a guide.** Picking by its last-step score beat the majority vote at N = 4 (0.590 against 0.550), tied it at N = 8 and fell behind it at N = 16 (0.590 against 0.625); weighting the vote by the PRM's scores scored highest here at N = 8 and 16 (0.645, against 0.610 and 0.625 for the plain vote: +3.5 points, 95% interval +0.5 to +7.0, and +2.0, −1.0 to +5.0; `results/tier2_comparisons.json`). Those gaps are 7 and 4 problems, and they are two of many comparisons in this step, so I don't claim it is the best method. Picking by the lowest step score was worse than picking by the last, which suggests the early-step scores are noisier than the final one; beam search relies on exactly those early scores. I did not test that reading further.
- About 20 iterations per problem, and in 5 to 10 problems per setting no candidate finished within the 40-iteration limit (the answer is then the best unfinished beam).
- GPU time: 1.04 hours for the labels, 0.05 for the PRM, and about 0.24 for the search (best-of-N scoring and the three beam searches of one run, from `seconds` in the file).

#### What Tier 2 doesn't do, and what isn't tested

- Every Tier 2 model is Qwen3-0.6B, not Tier 1's Qwen3-1.7B-Base, and every training run is LoRA except the PRM (a full fine-tune).
- One seed per run, and no setting tuned on the 200 problems: α, the learning rate, the merge prompt, the beam width and the step split are my choices. I did not search for a penalty weight between 0.2 and 0.4 that might meet step 13's aim.
- The merge step and the PRM were trained on paths from the untrained model; neither was retrained on the outputs of step 13's shorter models.
- Step 14's cost leaves out the merge step's reading of its prompt, which holds the four paths (about 1,800 tokens per problem), and step 15's leaves out the PRM's reading, which is much larger for beam search than for best-of-N.
- Beam search ran twice and moved by up to 5.5 points between runs; best-of-N was not resampled, so its run-to-run spread is not measured.
- The replies behind steps 14 and 15 stayed on the GPU machines (I copied a few files to `outputs/`, not committed); the result files keep per-problem scores, lengths and one example each.

## Lab checks

The course's success criteria for the whole lab. All four are met at the sizes I ran, with the caveats under each step.

- [x] One accuracy-versus-tokens chart with at least five methods on the same 200 problems. You can name the best method at each budget (see Results).
- [x] A GRPO run where reward rises and length changes, with sample outputs that show the behaviour shift (step 7's Countdown run: reward from 0.007 to 0.495, replies from 393 to 627 tokens, samples under step 8). Its reward was in effect correctness only, since the format reward was almost never earned.
- [x] Base and RL pass@k curves, and a one-sentence verdict on whether RL expanded or sharpened your model (step 10: "expanded" by the step's rule, but much of the gap may be the base model failing the answer format).
- [x] A results table of inference loops, distillation, RL and distillation plus RL, with accuracy, tokens per answer and GPU-hours (step 11, all on Qwen3-1.7B-Base; the inference loops are greedy chain of thought and self-consistency).

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. It runs 167 tests: the verifier, the loops with a scripted model (no model download), the problem set, the long-document task and the fairness check, and Tier 1's code (`tests/test_tier1.py`): the rewards and the hand-made reward check, the self-check counter, the pass@k estimator, the config rules, TRL's GRPO and SFT trainers on tiny random models with a stopped and resumed run, the evaluation cache and the Harbor task verifier; Tier 2's code (`tests/test_tier2.py`): the length penalty, the config rules, the merge prompt and the matched-token rule, steps and their Math-Shepherd labels, the AUC, beam search with a scripted model, GRPO with the penalty on a tiny model (stopped and resumed) and the reward model's training and scoring on a tiny model; and checks on the committed result files (no home folder or user name, the reward check passed, at least 64 samples in step 10, the GPU cost adds up, step 13's easy-problem numbers follow from its per-problem table, step 14's costs add up and its matched N is the smallest, the paired comparisons follow from step 13's per-problem table). `FLAB_CODE=starter` runs them against the starter, where the pieces marked TODO fail as intended.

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

Tier 1's results are under its steps above. In short, on Qwen3-1.7B-Base and the same 200 problems, greedy: the base model 0.175, after 100 GRPO steps 0.645, after 200 steps 0.635, distillation alone 0.070 and distillation plus 100 GRPO steps 0.515; self-consistency on the base model reached 0.340 with 64 samples. These are not comparable with the Tier 0 table above (a different model, prompt and machine). Tier 1 ran on one A100 40 GB (Linux, Python 3.12.3, torch 2.14.0, vLLM 0.35.0, TRL 1.20.0, transformers 5.25.1, PEFT 0.22.0), except `step11_trace_lengths.json` and `step7_think_token.json`, which I measured on my M5 Pro.

Tier 2's results are under its steps above, all on Qwen3-0.6B and the same 200 problems, so they belong on Tier 0's chart. Step 13, greedy, scored with Tier 0's MLX code: GRPO on correctness alone 0.515 at 448 tokens per answer, with a length penalty of α = 0.2 0.520 at 362 tokens, and with α = 0.4 0.470 at 264 tokens (Tier 0's greedy point is 0.520 at 419). Step 14: four paths and a trained merge step 0.590 at 1,831 tokens, against 0.570 for self-consistency at 2,075. Step 15: best-of-N picked by the PRM 0.590, 0.610 and 0.590 at N = 4, 8 and 16, and PRM-guided beam search 0.540, 0.585 and 0.535 at about the same tokens. Steps 13 to 15 trained and sampled on A100 40 GB machines (Linux, Python 3.12.3, torch 2.14.0, vLLM 0.35.0, TRL 1.20.0, transformers 5.25.1, PEFT 0.22.0); `step13_mlx.json` was measured on my M5 Pro (macOS, mlx-lm 0.32.2).

The result files are `step1_setup.json`, `step2_verifier.json`, `step3_loops.json`, `step3_samples.json` (raw samples), `step4_budget.json`, `step4_rows.json`, `step5_curve.json` and `step5_curve.png`, and `step6_longdoc.json`. Tier 1's are `step7_reward_check.json`, `step7_countdown.json`, `step7_gsm8k.json`, `step7_think_token.json`, `step8_curves.json` and `.png`, `step8_samples.json` (raw replies), `step9_gsm8k_fixed.json`, `step9_fixes.json` and `.png`, `step10_passk.json` and `.png`, `step11_trace_lengths.json`, `step11_traces.json`, `step11_distill.json`, `step11_distill_rl.json`, `step11_table.json`, `step12_harbor.json` and `gpu_runs.json`. Tier 2's are `step13_length.json`, `step13_mlx.json`, `step13_curve.png`, `step14_parallel.json` and `.png`, `step15_labels.json`, `step15_prm.json`, `step15_search.json` and `.png`, `step15_search_first_run.json` (the first search run, whose comparison table is empty because of the bug fixed in bc08ada), and `tier2_comparisons.json` (paired comparisons from those files, `./run.sh tier2-compare`).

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
