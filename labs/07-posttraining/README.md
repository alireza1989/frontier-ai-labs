# Lab 07 · One base model, four post-training methods, one scoreboard

Course chapter 14, "Post-training: from text predictor to assistant", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `posttraining`.

This lab writes GRPO and DPO by hand, checks the DPO loss against TRL, and runs a LoRA fine-tune on a laptop. On a rented H100 it takes one small base model through SFT, DPO, GRPO and on-policy distillation, and scores every stage on the same benchmarks with the GPU-hours each one cost.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

- Tier 0 (steps 1 to 3) is written and ran on my Mac (M1 Pro, 16 GB) on 25 December 2026. Every check passed. The results are in `results/` and below.
- Step 1 runs only on a Mac. The brief's other route, TRL's SFTTrainer with LoRA on a free Colab GPU, is not written.
- Tier 1 (steps 4 to 7) is written and ran on 31 December 2026 on one rented NVIDIA H100 80 GB (Google Cloud spot): 3.09 machine-hours, about $20.35 (`results/gpu_runs.json`). I wrote it for an A100 80 GB, but my project has no quota for one. Every step finished and both of step 4's checks passed. Each method ran once, with one seed and learning rates I didn't tune; the results and their limits are under each step.
- Tier 2 (steps 8 to 10) is not written yet. It needs a Tinker account or an 8×H100 node.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A Mac with Apple silicon for step 1 (mlx-lm). Steps 2 and 3 run on MPS or any CPU. | $0, about 8 h |
| Tier 1 | One rented NVIDIA GPU with 80 GB, on Linux. Written for an A100 80 GB; ran on an H100 80 GB. | 8–12 GPU-hours, $20–45 |
| Tier 2 | A Tinker account or an 8×H100 node. | not given |

The time estimates in the table are the course's, for a reader writing the code. How long my runs took, and how much memory they used, is under each step. All three steps train small LoRA adapters rather than whole models, so they fit on a 16 GB Mac. Step 1's training peaked at 7.3 GB, as mlx measures it; in steps 2 and 3, MPS held at most 4.2 GB and 4.7 GB, read after each training step. I didn't measure the CPU check at the end of step 3.

## Setup

```bash
cd labs/07-posttraining
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: torch 2.16.0, trl 1.20.0, peft 0.22.0, transformers 5.27.1, datasets 5.2.0, mlx-lm 0.32.2 (macOS only), matplotlib 3.11.2. Each lab also installs `flab`, the shared helpers in `common/`.

On Linux, `uv sync` installs the CPU-only build of torch from PyTorch's own index, so Tier 0 doesn't download several GB of CUDA libraries; on a Linux machine with an NVIDIA GPU, Tier 1's own environment in `tier1/` installs the CUDA build of torch.

Each step downloads what it needs the first time it runs, pinned to a commit, so it needs a network connection:

- Step 1: [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) (1.2 GB) and the two files of [no_robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots) (11 MB). no_robots is licensed CC BY-NC 4.0; the step writes the examples it trains on to `outputs/`, which git ignores.
- Steps 2 and 3: [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) (724 MB). Step 3 also downloads the test split of [UltraFeedback, binarized by TRL](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized) (2.1 MB).

They go to the usual Hugging Face cache (`~/.cache/huggingface`), so a second run downloads nothing.

Tier 1 runs on a Linux machine with an NVIDIA GPU, in its own environment in `tier1/`, because vLLM needs the CUDA build of torch and pins its own version of it. `tier1/pyproject.toml` pins vllm 0.35.0, torch 2.14.0 (what vLLM 0.35.0 requires), trl 1.20.0, peft 0.22.0, transformers 5.25.1, accelerate 1.16.0, datasets 5.2.0, lm-eval 0.4.13 (with its `ifeval` extra), math-verify 0.9.0 and matplotlib 3.11.2, and `./run.sh step4` to `step7` run in it with `uv run --project tier1`. The transformers version differs from Tier 0's 5.27.1: TRL 1.20.0 supports vLLM only up to 0.35.x, and vLLM 0.35.0 needs transformers below 5.26 (NOTES.md has the details). To rent the machine, copy the repo there, run the steps and copy the results back, see `gpu/README.md` and `gpu/gcp.sh`. The lab's main environment also has math-verify 0.9.0, so Tier 1's smoke runs and tests work on a laptop.

Tier 1 downloads, at pinned revisions and with no login (every repo is public; I checked with the Hugging Face API on 31 December 2026 that none is gated): [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) (about 4 GB) and [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) (about 16 GB); the 1M-row split of [OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2), streamed until enough rows are read; [Tulu 3's instruction-following SFT set](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following) and [its preference pairs](https://huggingface.co/datasets/allenai/tulu-3-pref-personas-instruction-following); [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) and [IFEval](https://huggingface.co/datasets/google/IFEval). Every revision is in `tier1.toml`. I have not checked each dataset's license beyond its card's tags: OpenMathInstruct-2 is CC BY 4.0 and the Tulu 3 SFT set ODC-BY; the Tulu 3 preference set's card has no license tag.

Tier 2's packages (tinker 0.43.0 and tinker-cookbook) are not set up yet.

## Starter and solution

There are two copies of the code. `solution/` is complete. `starter/` is the same code with the core logic of each function replaced by `raise NotImplementedError("TODO: ...")`; each function's docstring says what to write. The starter imports and runs, and each step stops at the first TODO it reaches.

| File | What it holds | Functions left as TODO in the starter |
|---|---|---|
| `sft_data.py` | Step 1: downloads no_robots and writes it in the chat format mlx-lm reads | `to_record`, `write_dataset` |
| `instructions.py` | Step 1: the checks that score answers to the fixed prompts in `prompts.json` | none |
| `grpo.py` | Step 2: the string-reversal task, its reward, group advantages and GRPO's clipped loss | `reversal_reward`, `group_advantages`, `grpo_loss` |
| `dpo.py` | Step 3: tokenizing preference pairs the way TRL does, the log-probability of each answer, and the DPO loss | `sequence_logps`, `dpo_loss` |
| `lm.py` | Steps 2 and 3: loads SmolLM2-360M-Instruct, adds LoRA adapters, and computes token log-probabilities | none |
| `step1.py`, `step2.py`, `step3.py` | Run a step: train, print a table, check it, write the result files | none |
| `answers.py` | Tier 1: finding the final answer in a reply, GSM8K's exact match (also GRPO's reward), MATH-500's check with math-verify, and step 4's format check | `extract_boxed`, `gsm8k_correct`, `format_report` |
| `train.py` | Tier 1: the five TRL trainers, checkpoints and resuming, the GPU-hour clock, snapshots, bf16 export, and step 6's tokenizer check | `same_tokenizer` |
| `scoreboard.py` | Tier 1: generating replies (vLLM on a GPU, transformers on a CPU), scoring the three benchmarks, reusing saved scores, the table, and the GPU-hours to reach a score | `hours_to_reach` |
| `tier1_data.py` | Tier 1: the one prompt format, the SFT mix, the preference pairs, GSM8K, MATH-500 and IFEval, and made-up data for smoke runs | none |
| `config.py`, `tiny.py` | Tier 1: loads and checks `tier1.toml`; makes the tiny random models for smoke runs | none |
| `step4.py` to `step7.py` | Run a Tier 1 step | none |

`grpo.py` is 113 lines with its docstrings, close to the "about 100 lines" the brief expects.

`./run.sh <step>` and `./run.sh test` use `solution/`. Put `FLAB_CODE=starter` in front to use your code in `starter/` instead:

```bash
FLAB_CODE=starter ./run.sh step2   # runs starter/step2.py until it reaches a TODO
FLAB_CODE=starter ./run.sh test    # runs the same tests against your code
```

Runs of the starter write to `outputs/starter/`, which git ignores, so they never overwrite the committed results. Step 1's training data and adapters go to `outputs/step1/` for both, so a starter run of step 1 replaces the solution's adapters there; they are not committed either.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own; the tests in `tests/` turn them into asserts where they can.

### Tier 0 · Laptop

#### Step 1 · SFT with LoRA

Status: ran on 25 December 2026 on an M1 Pro with mlx-lm, three times: the default in 22 minutes, and two comparison runs with adapters on the linear layers only, in 19 and 18 minutes. Needs a Mac with Apple silicon. Run: `./run.sh step1` (add `--linear-only` to leave the embedding without an adapter, as mlx-lm does by default, and `--learning-rate` to change the rate)

Check: `mlx_lm.lora --train --data <dir>` expects `train.jsonl` and `valid.jsonl` in that folder. Pick the instruction-following prompts before training and keep them fixed.

What it does:

- Data. `solution/sft_data.py` downloads no_robots, about 10,000 instructions with answers written by people. It takes 2,000 examples at random from the training split and 200 from the test split, leaving out any longer than 3,000 characters or not ending in an answer. It writes them as `train.jsonl` and `valid.jsonl` in mlx-lm's chat format, one `{"messages": [...]}` per line.
- Prompts. I wrote the 10 prompts in `prompts.json` before any training. Each asks for something a script can check, such as only lowercase letters, exactly three bullets, or a JSON object with two given keys; `solution/instructions.py` has the checks. Each result records the file's SHA-256, and a test checks that it still matches, so the prompts can't be changed after seeing the answers.
- Training. Qwen3-0.6B-Base gets mlx-lm's LoRA with its own defaults: rank 8 and scale 20 on every linear layer of the last 16 of its 28 blocks, trained with Adam at 1e-5. By default step 1 also puts an adapter on the token embedding, for the reason below. Training is one pass over the 2,000 examples in batches of 4 (500 iterations), with the loss on the answers only (`--mask-prompt`). In this template an answer starts with an empty `<think>\n\n</think>\n\n` block and ends with `<|im_end|>`, and mlx-lm counts both as part of the answer, so they are in the loss too. The validation loss over all 200 validation examples is measured every 100 iterations; mlx-lm takes the last one just before the 500th update. Step 1 runs mlx-lm's own training code with arguments parsed by mlx-lm's own parser, and prints the `mlx_lm.lora` command that does the same. It calls the code from Python rather than running the command only to record the losses (NOTES.md says why).
- Answers. Before and after training, the model answers each prompt greedily, through the chat template with thinking turned off, for up to 300 tokens. An answer counts as following its instruction if it passes its check and also ends by itself, with `<|im_end|>` or `<|endoftext|>`, before the 300 tokens run out.

Result (`results/step1_sft_lora.json` and the two `step1_sft_lora_linear_only_*.json`). The two linear-only runs come from an earlier version of `step1.py`, before it had the embedding option. Their settings are the ones the commands below give, but their files lack the fields added since: the embedding row lengths, the trainable parameter count, and the count of answers that both pass and end, which the table below works out from each answer's recorded fields.

| Run | Adapters on | Learning rate | Validation loss before, after | Peak memory |
|---|---|---|---|---|
| `./run.sh step1` | linear layers and embedding | 1e-5 | 2.734, 2.255 | 7.3 GB |
| `./run.sh step1 --linear-only` | linear layers only | 1e-5 | 2.734, 2.376 | 4.2 GB |
| `./run.sh step1 --linear-only --learning-rate 1e-4` | linear layers only | 1e-4 | 2.734, 2.477 | 4.2 GB |

| Run | Answers that pass their check, before → after | Answers that end by themselves | Both |
|---|---|---|---|
| `./run.sh step1` | 1 → 5 | 2 → 8 | 0 → 5 |
| `./run.sh step1 --linear-only` | 1 → 2 | 2 → 0 | 0 → 0 |
| `./run.sh step1 --linear-only --learning-rate 1e-4` | 1 → 5 | 2 → 0 | 0 → 0 |

The default run, prompt by prompt:

| Prompt | Check | Before: passes, tokens | After: passes, tokens |
|---|---|---|---|
| lowercase | `all_lowercase` | no, 300 (ran out) | no, 16 |
| bullets | `bullet_count` | no, 77 | yes, 41 |
| short | `max_words` | no, 300 (ran out) | yes, 26 |
| json | `json_keys` | no, 15 | yes, 18 |
| no_commas | `no_commas` | yes, 300 (ran out) | yes, 54 |
| ending | `ends_with` | no, 300 (ran out) | no, 300 (ran out) |
| paragraphs | `paragraph_count` | no, 300 (ran out) | no, 300 (ran out) |
| title | `angle_title` | no, 300 (ran out) | no, 10 |
| uppercase | `all_uppercase` | no, 300 (ran out) | no, 8 |
| keyword | `keyword_count` | no, 300 (ran out) | yes, 43 |

Asked to explain a black hole in fewer than 50 words, the base model wrote `⚙ ⚙ ⚙ ⚙ ...` until it ran out of tokens. After training it wrote "A black hole is a region in space where gravity is so strong that nothing, not even light, can escape from it." and stopped. Asked for the capital of France in capital letters, it now writes "France is the capital of France."

The check passed in all three runs: mlx-lm read 2,000 examples from `train.jsonl` and 200 from `valid.jsonl`, and the validation loss fell. A test also reads both files with mlx-lm's own loader. In mlx-lm 0.32.2 only `train.jsonl` is strictly required; without `valid.jsonl` it warns and trains without validation (NOTES.md).

What this shows: my first run used mlx-lm's defaults, with adapters on the linear layers only. The model learned to write fluent answers on the right topic, but it never ended a turn: every answer ran to 300 tokens, often repeating itself. The cause is in the base model. Step 1 measures the length of each row of the embedding matrix:

| Tokens | Row length |
|---|---|
| Ordinary tokens (median) | 0.968 |
| `<\|endoftext\|>` | 1.104 |
| `<\|im_start\|>`, `<\|im_end\|>`, `<think>`, `</think>` | 0.350, the same for all four |

The chat template's tokens all have exactly the same short length: pretraining never updated them. Qwen3-0.6B uses its embedding matrix as its output layer too, so the row that would make the model write `<|im_end|>` is untrained, and adapters on the linear layers can't change it. The same untrained tokens fill the prompt, which is why the base model answers with junk before training.

A higher learning rate doesn't fix it. At 1e-4 the validation loss was worse, and still no answer ended. That run passed 5 checks, but on text cut off at 300 tokens. Its "ending" answer is "Keep going." repeated until the cut happened to fall after a full stop, and its bakery name is the placeholder `<<name>>`. Counting a check only when the answer also ends makes that run 0 out of 10. An adapter on the embedding does fix it. It adds 1.2 million parameters (151,936 rows × rank 8, plus 8 × 1,024) to the 2.9 million on the linear layers; the default run records 4.1 million trainable parameters in all. With it, 8 of the 10 answers end by themselves, 5 follow their instruction, and the validation loss is the lowest of the three. Peak memory rises from 4.2 to 7.3 GB, most likely because the adapter adds a second vocabulary-sized product at the output layer. The other answers still miss: the haiku starts with capitals, the bakery name has single angle brackets, and the two longest answers repeat themselves until they run out. That is a 0.6B model after one pass over 2,000 examples.

What surprised me:

- A base model's chat tokens can be untrained. Fine-tuning a base model on a chat template is the usual first step of post-training, including this lab's Tier 1 with Qwen3-1.7B-Base, so it's worth checking the template tokens' embedding rows before training.
- mlx-lm's LoRA multiplies the adapters' output by 20, ten times peft's usual `lora_alpha / r` of 2. Its default learning rate of 1e-5 looks like a full-fine-tuning rate but isn't one; 1e-4 was too high here.
- A pass rate can flatter a model that doesn't stop. Without the requirement that an answer ends, the 1e-4 run would have looked as good as the default.

What it leaves out: the brief's route without a Mac (TRL's SFTTrainer with LoRA on Colab) isn't written. Each configuration ran once, with one seed. Ten prompts with one greedy answer each are a small sample, and my checks are simpler than IFEval's. I haven't compared LoRA with full fine-tuning here; that is step 7, on a GPU.

#### Step 2 · GRPO by hand

Status: ran on 25 December 2026 on an M1 Pro, on MPS, in 37 minutes. Not run at full size on the CPU or on CUDA. Run: `./run.sh step2` (it uses CUDA or MPS when there is one; add `--device cpu`, `mps` or `cuda` to choose)

Check: With 8 samples per prompt, group advantages are each reward minus the group mean, divided by the group standard deviation. Groups where every sample gets the same reward give zero gradient. If mean reward stays flat, test the reward on a few hand-written answers first.

What it does: the task is to reverse 3 to 6 random lowercase letters written with spaces, so `c a t` should become `t a c`. `solution/grpo.py` has the reward, the group advantages and GRPO's clipped loss. The reward is the share of positions where the answer matches the reversed letters, over the longer of the two lengths; only an exact answer scores 1. Partial credit keeps groups of 8 from all scoring 0 at the start, when the model gets few strings exactly right (NOTES.md has why I chose it).

The model is SmolLM2-360M-Instruct with LoRA adapters of rank 16 on every linear layer (8.7 million trainable parameters). Each of 200 steps samples 8 answers at temperature 1 to each of 8 new prompts, turns the rewards into advantages within each group of 8, and takes 2 AdamW steps (learning rate 2e-5) on the clipped loss with ε = 0.2. The second update is the one where clipping can act, because the policy has moved since sampling. There is no KL penalty, as in TRL's default (`beta=0`). The loss averages each answer's tokens and then averages over answers, as in the GRPO paper (TRL's `loss_type="grpo"`). Every 25 steps the model answers 128 held-out strings greedily, the same ones each time, and the step counts how many it reverses exactly.

Before training, the step scores 10 answers I wrote by hand (`HAND_WRITTEN` in `step2.py`) and checks that sampling uses the model's own probabilities, with no top-k or top-p cut. GRPO's ratio compares new and old probabilities of the sampled tokens, which is only right if the tokens were sampled from those probabilities.

Result (`results/step2_grpo_mps.json`, `results/step2_grpo_mps.png`):

![GRPO reward and held-out exact answers over 200 steps](results/step2_grpo_mps.png)

| Step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 |
|---|---|---|---|---|---|---|---|---|---|
| Held-out strings reversed exactly | 15.6% | 41.4% | 59.4% | 75.0% | 83.6% | 87.5% | 89.1% | 91.4% | 95.3% |
| Held-out mean reward | 0.456 | 0.681 | 0.801 | 0.897 | 0.937 | 0.956 | 0.960 | 0.969 | 0.985 |

| Steps | 1–25 | 26–50 | 51–75 | 76–100 | 101–125 | 126–150 | 151–175 | 176–200 |
|---|---|---|---|---|---|---|---|---|
| Groups whose 8 rewards were all equal | 2.0% | 14.5% | 48.0% | 58.5% | 71.0% | 76.5% | 77.0% | 79.0% |

All three checks passed. The 10 hand-written answers got the rewards I expected, sampling was unmodified, and every group whose 8 rewards were equal got an advantage of exactly 0. The tests check the advantage formula by hand and against TRL's, and that equal rewards give a zero gradient. The step's own check, that the mean training reward rose, passed too: from 0.359 over the first 20 steps to 0.963 over the last 20. A step took 11.0 seconds on average, and MPS held 4.2 GB.

What this shows: 200 steps of GRPO on 8.7 million adapter parameters take the model from 16% to 95% on 128 held-out strings, which are drawn with their own seeds rather than from the training stream. The second table shows GRPO's signal running out as the model learns. A group whose 8 answers all score the same has zero advantage, so it adds nothing to the gradient, and by the end about 4 groups in 5 were like that. Near the end, each step learned from one or two of its eight prompts. DAPO's dynamic sampling exists for this: it drops such groups and samples more prompts to fill the batch. Clipping hardly ever acted. In the second update of each step, the only one where it can, it clipped 0.46% of tokens on average and 3.3% at most. At this learning rate the policy barely moves between sampling and the second update.

What surprised me:

- Sampling in transformers 5.27.1 cuts to the 50 most likely tokens unless told otherwise. `GenerationConfig` leaves `top_k` unset, but `generate()` fills it in with 50. That would quietly break GRPO's ratio, so step 2 passes `top_k=0` and checks the sampling scores against the logits.
- A group whose 8 rewards are equal doesn't always get an advantage of exactly 0 with TRL's formula. In float32 the mean of eight rewards of 1/3 isn't exactly 1/3, and dividing the leftover by a standard deviation that is just as small gives about 3e-4. With a 0/1 reward this can't happen; with partial credit it can. My `group_advantages` sets such groups to 0 explicitly, and a test shows TRL's formula doesn't.
- Memory, more than compute, decided what fits on a 16 GB Mac. A full log-softmax over SmolLM2's 49,152-token vocabulary, for every position of 64 answers at once, needed more memory than my Mac had free. Step 2 now computes log-probabilities only for the answer tokens, 8 answers at a time.
- On MPS, every new tensor shape compiles new GPU code. Before I padded every batch to the same shape, steps were much slower than the 11 seconds they take now.

What it leaves out: one seed and one learning rate. I tried 2e-5 in a 40-step trial before the full run and tried no other. The adapters are LoRA, not the whole model, and there is no KL term. The task is a toy: the model already got 16% right before training, and reversing letters says nothing about reasoning. At full size the step has run only on MPS. `scripts/run_all.sh` runs 3 steps of it on the CPU.

#### Step 3 · DPO by hand

Status: ran on 25 December 2026 on an M1 Pro, in 5.6 minutes: training on MPS, the check on the CPU. Not run at full size on the CPU alone or on CUDA. Run: `./run.sh step3` (training uses CUDA or MPS when there is one; add `--device cpu`, `mps` or `cuda` to choose; the check always runs on the CPU in float32)

Check: On the same batch, same reference model and same beta, your loss should match TRL's `DPOTrainer` to within floating-point noise.

What it does: `solution/dpo.py` has three parts:

- Tokenizing a preference pair the way DPOTrainer does. Chat-format pairs go through the chat template. Plain-text pairs get the end-of-sequence token appended to each answer. The prompt ends where the tokenized prompt stops matching both tokenized prompt-plus-answer sequences.
- The log-probability of each answer under a model: the sum of its tokens' log-probabilities.
- The DPO loss from the paper: −log σ(β × ((log π(chosen) − log π_ref(chosen)) − (log π(rejected) − log π_ref(rejected)))), averaged over pairs.

Step 3 uses the test split of UltraFeedback as binarized by TRL (1,000 pairs in chat format). It keeps the 333 pairs whose prompt plus longer answer is 384 tokens or fewer: the first 4 for the check, the next 64 held out, the next 256 for training.

1. Train. SmolLM2-360M-Instruct gets LoRA adapters of rank 16 on every linear layer. The reference model is the same model with its adapters switched off, as TRL does for a LoRA model. Training is one pass over the 256 pairs, 4 pairs per step (64 steps), with AdamW at learning rate 5e-5 and β = 0.1. Each pair goes through the model on its own and the gradients of a step's 4 pairs are added up, which keeps memory down. Every batch is padded to 384 tokens, so that MPS compiles its GPU code once.
2. Check. The adapters are merged into the weights, so the policy is a plain model that differs from a freshly loaded reference. My code and DPOTrainer each compute the loss and its gradient on the 4 check pairs, with the same policy, reference and β, on the CPU in float32. To keep TRL's run small, only the last 2 layers and the final norm are trainable (19 tensors). The step compares the token ids, the losses and every gradient.

Training first matters for the check. If the policy equals the reference, every margin is 0 and the loss is log 2 whatever the code does with the margin, so a wrong sign would still match. The step also checks that the loss differs from log 2.

Result (`results/step3_dpo.json`):

| On the 64 held-out pairs | Before training | After 64 steps |
|---|---|---|
| DPO loss | 0.6931 (log 2) | 0.6880 |
| Pairs where the chosen answer gets the higher implicit reward | none: every margin is 0 | 58% (37 of 64) |
| Mean implicit reward β × log(π / π_ref), chosen answers | 0 | −0.029 |
| Mean implicit reward, rejected answers | 0 | −0.044 |

On the training pairs, measured on each step's 4 pairs before its update, the chosen answer had the larger reward 48.4%, 53.1%, 62.5% and 68.8% of the time in the four quarters of training. A tie counts as a loss, and in the first step every pair ties, because the policy starts out equal to the reference.

| Check on 4 held-out pairs | Value |
|---|---|
| My loss | 0.72139299 |
| TRL's loss | 0.72139311 |
| Difference | 1.2e-7 |
| Token ids | the same |
| Largest relative difference between gradients (19 tensors) | 5.9e-6 |

The check passed: the two losses differ by 1.2e-7 and the gradients by at most 6 parts in a million, which is float32 rounding. The loss, 0.721, is not log 2, so the policy and the reference really differ. The tests run the same comparison on a tiny model, for plain-text and chat-format pairs, and compare every gradient. A training step took 4.0 seconds on average, and MPS held 4.7 GB at most.

What this shows: matching TRL depends much more on tokenization than on the loss formula, which is one line. `tokenize_pair` has to follow two of TRL's rules: TRL appends the end-of-sequence token to plain-text answers, and it ends the prompt at the shared prefix of the token ids, which can fall inside a token the tokenizer merged across the prompt and the answer. The short training run moves the model only a little, as expected from 256 pairs at a small learning rate. The held-out loss fell from 0.6931 to 0.6880, and the chosen answer now wins on 58% of held-out pairs. Both implicit rewards went down, the rejected answers' more than the chosen ones'. DPO only asks for the gap to grow, and here it grew mostly by making both answers less likely, a known feature of DPO.

What surprised me: my first full run gave every batch its own length. On MPS each new shape compiles new GPU code and caches more memory, so the run grew until my Mac was swapping, and stalled. Padding every batch to 384 tokens fixed it, and a test checks that the padding changes no log-probability.

What it leaves out: one seed, one learning rate and one β. 256 training pairs make a check of the code, not a useful preference-tuned model. The step compares against TRL with a plain model (adapters merged) and a separate reference, not TRL's own handling of a LoRA model with its adapters switched off.

### Tier 1 · One rented GPU with 80 GB

Tier 1 ran on 31 December 2026 on one NVIDIA H100 80 GB, a Google Cloud spot machine (`a3-highgpu-1g`, us-central1-a). The machine ran for 3.10 hours, which cost about $20.35 at the spot list price of $6.59 an hour (`results/gpu_runs.json`). That includes setup, a first `tier1-smoke` run that failed within minutes, the smoke run that passed, and the full run. The machine was not preempted. All result files of steps 4 to 7 come from commit d56f3df.

**Machine.** I wrote Tier 1 for one A100 80 GB (`a2-ultragpu-1g`, $3.04 an hour on spot), because these steps need 80 GB of memory, not a Hopper GPU: step 6 holds the 8B teacher in bf16 (about 16 GB), the 1.7B student with fp32 weights, gradients and AdamW state (about 27 GB) and vLLM's share of the GPU at the same time. My Google Cloud project has no A100 80 GB quota, so it ran on an H100 80 GB instead, at about twice the hourly price. The code didn't need any change for that. A 40 GB GPU is too small for step 6 as configured.

**The failed first smoke run.** It stopped with "Cannot re-initialize CUDA in forked subprocess": step 4's format check runs in a process that has already used CUDA, and vLLM started its engine by forking that process. `run.sh` now sets `VLLM_WORKER_MULTIPROC_METHOD=spawn`, so vLLM starts its engine in a fresh process.

**What I kept and what I chose.** I kept the brief's models: Qwen3-1.7B-Base is the student and Qwen3-8B the teacher. The brief gives no data sizes or training lengths; mine are in `tier1.toml` and under each step. Every result file records the whole config it ran with.

**Time.** Before the run I estimated 6 to 9 hours of machine time on an A100. On the H100 the whole thing took 3.09 machine-hours, and the five training stages together spent 1.25 GPU-hours inside optimizer steps (the sum of the stage hours in step 5's table). I can't say how much of the gap is the faster GPU and how much is my estimate, since nothing ran on an A100.

**Running it.** From the repo root on my machine (with A100 80 GB quota, `a2-ultragpu-1g` in place of `a3-highgpu-1g` is the cheaper choice):

```bash
DISK_GB=300 TERMINATION_ACTION=STOP gpu/gcp.sh create lab07 a3-highgpu-1g us-central1-a
gpu/gcp.sh setup lab07                               # copies the committed code, installs uv
                                                     # (if it reboots the machine, run it again)
gpu/gcp.sh run lab07 07-posttraining tier1-smoke     # every step on tiny models, with vLLM
gpu/gcp.sh log lab07 07-posttraining                 # wait until it prints step 5's table
gpu/gcp.sh run lab07 07-posttraining tier1           # steps 4, 5, 6 and 7, then step 5 again
gpu/gcp.sh log lab07 07-posttraining
gpu/gcp.sh fetch lab07 07-posttraining               # copies results/ back
gpu/gcp.sh delete lab07
```

`./run.sh tier1-smoke` runs steps 4 to 7 on tiny random models (`tiny.py`) with a few made-up examples, on the GPU, in the Tier 1 environment, so vLLM's colocate mode, vLLM's scoring and lm-eval's IFEval checkers are exercised in minutes before the long run. Its files go to `outputs/`, not `results/`. `./run.sh tier1` is the real run. It needs about 300 GB of disk rather than `gcp.sh`'s default 200 GB: each full checkpoint of the 1.7B model is about 20 GB, and steps 4 and 6 keep 8 bf16 snapshots of 3.4 GB each for step 6's curves.

On a spot machine created with `TERMINATION_ACTION=STOP`, a reclaimed machine stops and keeps its disk. `gpu/gcp.sh start lab07` brings it back, and running `tier1` again resumes: a finished stage is skipped, an interrupted one resumes from its last checkpoint (every 50 optimizer steps for GRPO and distillation, 100 for SFT, 50 for DPO), and a benchmark already scored with the same settings is not scored again.

Every Tier 1 step also runs on a laptop CPU with tiny random models: `./run.sh step4 --smoke`, then `step5`, `step6` and `step7` with `--smoke`. That uses the lab's main environment and transformers' `generate` in place of vLLM. It tests the plumbing, not the methods: a random model scores 0 everywhere.

#### Step 4 · The pipeline

Status: ran on 31 December 2026 on one H100 80 GB. Needs: one NVIDIA GPU with 80 GB, on Linux. Run: `./run.sh step4` (`--stage sft`, `format-check`, `dpo` or `grpo` runs one stage)

Check: After SFT, check that the model emits your reasoning format and a final answer the reward can parse, before you spend GPU-hours on GRPO.

Three stages with TRL 1.20.0, each a full fine-tune that starts from the one before, each in its own process so the next one starts with the whole GPU free:

- **One prompt format.** Every prompt, in training and in evaluation, is one user turn in Qwen3's chat format with thinking switched off, ending in an empty `<think></think>` block; math prompts end with a fixed line asking for the final answer in `\boxed{}`. Before SFT, the step checks that this string is exactly what the base model's own chat template makes. The prompts reach TRL as plain text, so TRL never applies a template of its own and every stage sees the same prompt text.
- **SFT** on 12,000 examples: 8,000 math solutions that end in `\boxed{}` from OpenMathInstruct-2 (half on GSM8K-style problems, half on MATH-style ones) and 4,000 instruction-following chats from Tulu 3. 2 epochs, learning rate 1e-5 with a cosine schedule, 32 sequences per step, loss on the replies only. Replies end with `<|im_end|>`, which SFT sets as the end-of-sequence token.
- **The format check.** The SFT model answers 64 GSM8K train prompts the way GRPO will sample them (temperature 1, up to 512 tokens). The step reports the share of replies with a `\boxed{}` answer, the share whose answer is a plain number, the share that stopped on their own and the mean reward, and it stops the pipeline unless at least 80% have a `\boxed{}` answer (`--skip-format-check` overrides). It checks the SFT model only. The DPO model, which GRPO starts from, is not format-checked, although step 5 shows that 99.5% of its GSM8K replies contain a `\boxed{}` answer.
- **DPO** on 5,000 instruction-following preference pairs from Tulu 3, β = 0.1, learning rate 5e-7, one epoch. TRL loads a frozen copy of the SFT model as the reference.
- **GRPO** on GSM8K's train split: 200 optimizer steps of 16 prompts with 8 samples each, up to 512 tokens, temperature 1, learning rate 1e-6, no KL penalty and TRL's default loss (`"dapo"`). The reward is 1 if the reply's last `\boxed{}` holds the reference number and 0 otherwise (`answers.gsm8k_reward`). vLLM runs in colocate mode with 30% of the GPU's memory.

Training keeps fp32 weights and optimizer state and computes in bf16. With bf16 weights, updates at a learning rate of 1e-6 would be rounded away: such an update is about 1e-4 of a typical weight, below bf16's resolution of about 4e-3. Finished models are saved in bf16 under `outputs/`, which git ignores. Writes `results/step4_sft.json` (with both checks), `step4_dpo.json` and `step4_grpo.json`, each with the training log, the GPU-hours and the config.

Result (GPU-hours are the time inside optimizer steps; peak memory is what PyTorch reports for the training process):

| Stage | Optimizer steps | GPU-hours | Peak memory (GiB) | What the training log shows |
|---|---|---|---|---|
| SFT | 750 | 0.20 | 30.6 | loss 0.79 at step 10, 0.42 over the last three logged steps |
| DPO | 157 | 0.10 | 37.1 | the share of pairs where the chosen reply gets the higher implicit reward: 0.43 over the first three logged steps (5 to 15), 0.80 over steps 145 to 155; the last log, at step 157, says 0.88 |
| GRPO | 200 | 0.27 | 53.0 | mean reward of the sampled replies 0.82 over the first five logged steps, 0.86 over the last five |

Both checks passed. The prompt string matched the base model's chat template exactly. In the format check, all 64 sampled replies had a `\boxed{}` answer holding a plain number and stopped on their own, and their mean reward was 0.77. The SFT model was right on about three quarters of GSM8K train prompts even when sampled at temperature 1.

That last number probably explains most of what GRPO did (I haven't tested it). TRL logs the share of prompts whose 8 samples all got the same reward; such a group has zero advantage and adds nothing to the gradient. It was 0.54 over the first five logged steps and 0.68 over the last five. So from the start, about half of each batch taught the model nothing, and by the end about two thirds. The training reward still rose by 4 points, but step 5 shows that the test score barely moved.

#### Step 5 · One scoreboard

Status: ran on 31 December 2026 on one H100 80 GB (first after step 4, and again after steps 6 and 7). Needs: the GPU machine, after step 4. Run: `./run.sh step5`

Check: Use the same prompts, decoding settings and answer extraction after every stage. `lm-eval` has `gsm8k` and `ifeval` tasks; load MATH-500 from its dataset page.

Rows: the base model and every stage that has finished (SFT, DPO, GRPO, and after steps 6 and 7 the distilled and the LoRA GRPO models). Each row answers every item of GSM8K's test split (1,319), MATH-500 (500) and IFEval (541) greedily, with at most 1,024 new tokens, stopping at `<|im_end|>` or `<|endoftext|>`, through vLLM:

- GSM8K: right if the last `\boxed{}` holds the reference number.
- MATH-500: right if the last `\boxed{}` equals the reference answer by math-verify. The brief says a subset; I use all 500, since vLLM makes them cheap and MATH-500 is already a subset of MATH.
- IFEval: scored with lm-eval 0.4.13's own IFEval checkers. The headline is prompt-level strict accuracy (the share of prompts whose every instruction is followed); the file also has the instruction-level and loose scores.

I don't use lm-eval's `gsm8k` task: it builds its own few-shot prompts and reads the number after `####`, which isn't the format the stages are trained on, so it would conflict with the check's same-prompt rule (NOTES.md). Each benchmark's settings (prompt hash, decoding, extraction) are saved with its scores, and the table refuses to put two rows scored with different settings side by side.

GPU-hours per row are the training time of that stage alone and summed from the base model, counted as the seconds inside optimizer steps (vLLM's generation included; loading models and saving checkpoints not) on one GPU. Evaluation time is listed separately. Writes `results/step5_scoreboard.json`.

The base row uses the chat prompt too, which a base model was never trained on, so its scores show the base model under this prompt, not its best.

Result (`results/step5_scoreboard.json`). Scores in %, with a 95% Wilson interval in brackets, computed from the counts in the file with `scoreboard.wilson_interval` (the committed file predates that function; later runs of step 5 write the intervals too). GSM8K and MATH-500 are accuracy; IFEval is prompt-level strict accuracy. GPU-hours are training only.

| Stage | Starts from | GSM8K (1,319) | MATH-500 (500) | IFEval (541) | Stage GPU-hours | GPU-hours from base |
|---|---|---|---|---|---|---|
| base | | 72.6 [70.2, 75.0] | 52.8 [48.4, 57.1] | 17.6 [14.6, 21.0] | 0 | 0 |
| SFT | base | 80.7 [78.4, 82.7] | 53.0 [48.6, 57.3] | 54.0 [49.8, 58.1] | 0.20 | 0.20 |
| DPO | SFT | 82.1 [79.9, 84.1] | 53.0 [48.6, 57.3] | 60.1 [55.9, 64.1] | 0.10 | 0.30 |
| GRPO | DPO | 82.6 [80.4, 84.5] | 56.6 [52.2, 60.9] | 60.4 [56.3, 64.5] | 0.27 | 0.57 |
| GRPO with LoRA (step 7) | DPO | 83.1 [81.0, 85.0] | 56.4 [52.0, 60.7] | 60.1 [55.9, 64.1] | 0.35 | 0.65 |
| Distillation (step 6) | SFT | 83.9 [81.8, 85.7] | 62.2 [57.9, 66.3] | 48.2 [44.1, 52.5] | 0.33 | 0.53 |

Scoring one model on all three benchmarks took 24 to 40 seconds of generation and scoring (0.007 to 0.011 GPU-hours per row, `eval_gpu_hours` in the file), not counting loading the model into vLLM.

What the table shows, stage by stage. An interval describes how much a score could move with a different sample of similar questions. Overlapping intervals are not a test of a difference, so for the changes that matter below I give an unpaired two-proportion z (|z| above about 2 is the usual 5% line). A paired test on the same items would be sharper, but the replies stayed on the deleted machine.

- **Base.** 72.6% on GSM8K under a chat prompt it was never trained on surprised me. 90% of its GSM8K replies already contained a `\boxed{}` answer, so Qwen3's pretraining data probably contains a lot of text in this format; I haven't checked what it contains. On IFEval it is poor (17.6%), and only 31% of its replies stopped on their own; the rest ran to the 1,024-token limit.
- **SFT** gave the two clear gains: GSM8K up 8.0 points and IFEval up 36.4 points, both with intervals far apart. MATH-500 didn't move (53.0 against 52.8), although half of the math SFT data was MATH-style. The SFT model now stops on its own on 94% of IFEval prompts.
- **DPO** on instruction-following pairs raised IFEval by 6.1 points (54.0 to 60.1), z about 2.0: borderline, so with one run I can't rule out noise. It is the direction DPO's data points to, and the DPO log shows the model learning to prefer the chosen replies. GSM8K moved by 1.4 points, inside the noise.
- **GRPO** made no measurable GSM8K gain: 0.5 points, 6 more problems right out of 1,319 (z about 0.3). MATH-500 rose by 3.6 points, also inside the noise, and IFEval stayed where it was. The training reward did rise (step 4), so GRPO fitted its training prompts, but with most groups giving zero advantage and only 3,200 prompts seen (200 steps of 16, under half of GSM8K's 7,473 train problems), it changed little that the test sets can see. This is the result I expected least.
- **Distillation** from the SFT model has the best GSM8K (83.9) and the best MATH-500: 62.2, 9.2 points above SFT (z about 2.9), the one clear gain on MATH-500 in the table. Its IFEval was 5.7 points below SFT's (z about 1.9): borderline, like DPO's gain, so with one run I can't rule out noise. It trained only on GSM8K prompts and never saw DPO's instruction-following data, so I expected it to keep SFT's instruction following at best; if the drop is real, I don't know its cause, and I haven't looked at its IFEval replies. Its replies also got longer during training (187 tokens on average over the first five logged steps, 292 over the last five), and on MATH-500 only 83% stopped on their own within 1,024 tokens, against 91% for SFT.
- **GRPO with LoRA** matched full GRPO within half a point on every benchmark (step 7).

#### Step 6 · On-policy distillation

Status: ran on 31 December 2026 on one H100 80 GB. Needs: the GPU machine, after step 4. Run: `./run.sh step6`

Check: TRL's `DistillationTrainer` generates from the student and matches the teacher's token distribution. The teacher and student must share a tokenizer, and Qwen3-8B and Qwen3-1.7B do.

- **The tokenizer check.** Before training, the step compares the student's and the teacher's vocabularies (token to id) and the ids they give a test string, and stops if they differ. TRL 1.20.0 itself compares only the two vocabulary sizes.
- **Training.** TRL's `DistillationTrainer` from the SFT model: 200 optimizer steps of 64 GSM8K train prompts, one completion each, sampled from the student by vLLM in colocate mode with GRPO's length and temperature, then trained to match Qwen3-8B's next-token distribution on those tokens. β = 1, which TRL documents as the reverse KL. Full fine-tuning at GRPO's learning rate, 1e-6, so the GPU-hours compare the training signal rather than the step size. The teacher runs in bf16.
- **The curves and the ratio.** Both this run and step 4's GRPO run save a bf16 snapshot every 25 steps with the GPU-hours so far. The step scores GSM8K on every snapshot and plots accuracy against GPU-hours for both. The target is GRPO's last snapshot's score; each method's cost is the GPU-hours at its first snapshot that reaches it. If distillation never reaches it, the step says so and gives no ratio.

The two runs don't start from the same model: GRPO starts from the DPO model, as the brief's pipeline has it, and distillation from the SFT model, as step 6 asks. GRPO's hours don't include DPO's; the result file has DPO's hours too. Writes `results/step6_distill.json` and `step6_curves.png`.

Result (`results/step6_distill.json`). The tokenizer check passed. Distillation trained for 200 steps in 0.33 GPU-hours, with a peak of 60.2 GiB, and its loss fell from 0.80 to 0.15 (means of the first and last five logged steps). GSM8K accuracy (%) of each snapshot:

| Step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 |
|---|---|---|---|---|---|---|---|---|---|
| GRPO, from DPO | 82.1 | 81.4 | 80.4 | 81.6 | 81.7 | 82.9 | 82.6 | 83.5 | 82.6 |
| Distillation, from SFT | 80.7 | 81.5 | 84.8 | 82.1 | 83.5 | 82.6 | 82.7 | 83.5 | 83.6 |

![GSM8K accuracy against GPU-hours for GRPO and on-policy distillation](results/step6_curves.png)

| | GPU-hours to reach GRPO's final 82.6% | Reached at step |
|---|---|---|
| GRPO | 0.17 | 125 |
| Distillation | 0.08 | 50 |

The step's rule outputs a ratio of 0.45 (distillation's 0.08 GPU-hours over GRPO's 0.17). These curves don't support a compute ratio, though. The target, 82.6%, lies inside the 95% interval of both starting models (SFT 80.7 [78.4, 82.7], DPO 82.1 [79.9, 84.1]), and GRPO's whole rise from 82.1 to 82.6 is 6 problems out of 1,319. Both runs start within noise of the target, so the snapshot at which each first crosses it says little about how much compute each method needs. A fair ratio would need a target clearly above both starting points, or several runs per method.

The curves themselves are noisy too. Neighbouring snapshots of one run differ by up to 3.3 points (distillation: 81.5 at step 25, 84.8 at step 50, then 82.1 at step 75), more than the 95% interval of one GSM8K score (about 2 points either way). Even the same step, saved twice and scored twice, differed: distillation's step 200 snapshot scored 83.6, and the final model, saved separately from the same step, 83.9 in step 5, three problems apart. I haven't checked whether the two saved copies are bit-identical, so this is either vLLM's batching or a difference in the copies. What the data does support is step 5's comparison: distillation's MATH-500 gain over its SFT start, and no measurable GSM8K gain from GRPO. A step of distillation cost more than a step of GRPO (0.0016 against 0.0013 GPU-hours, though it sampled 64 replies against GRPO's 128); the teacher's forward pass is the obvious difference, but I didn't profile it.

#### Step 7 · LoRA vs full fine-tuning

Status: ran on 31 December 2026 on one H100 80 GB. Needs: the GPU machine, after step 4. Run: `./run.sh step7`

Check: Give LoRA a higher learning rate than full fine-tuning; at the same learning rate it will look worse for the wrong reason.

Step 4's GRPO run again from the DPO model, with LoRA adapters of rank 32 and alpha 64 on every linear layer, at a learning rate of 1e-5, ten times full fine-tuning's 1e-6. `config.check` refuses a config where LoRA's learning rate isn't higher than full fine-tuning's, or where the two runs differ in anything else (prompts, steps, batch, samples, sampling, seed). The frozen weights stay in bf16 and the adapters in fp32. The step compares the mean reward per step from both training logs (TRL logs it every 5 steps), the mean of the last five logged rewards, the GPU-hours and peak memory of both runs, and both final models on step 5's three benchmarks. Writes `results/step7_lora_vs_full.json` and `step7_reward_curves.png`.

Result (`results/step7_lora_vs_full.json`; scores in %, from step 5's scoring):

| GRPO run | Learning rate | GPU-hours | Peak memory (GiB) | Mean reward, last five logged steps | GSM8K | MATH-500 | IFEval |
|---|---|---|---|---|---|---|---|
| Full fine-tuning | 1e-6 | 0.27 | 53.0 | 0.864 | 82.6 | 56.6 | 60.4 |
| LoRA, rank 32 | 1e-5 | 0.35 | 28.6 | 0.849 | 83.1 | 56.4 | 60.1 |

![GRPO reward per logged step, LoRA against full fine-tuning](results/step7_reward_curves.png)

The two reward curves almost overlap, and the final scores differ by half a point or less, inside the noise. Both runs drew the same prompts in the same order (same seed), so most of the rise and fall from one logged step to the next comes from which prompts were drawn, not from the method. The full run's curve sits slightly above LoRA's from about step 165, and its mean over the last five logged steps is 1.5 points higher; with one run each I can't tell whether that is real. LoRA used about half the peak memory, as expected with frozen bf16 weights and no optimizer state for them, but it took 32% longer. I didn't profile why. My guess, untested, is the work of merging the adapters into the weights each time they are sent to vLLM. I ran LoRA only at the higher learning rate, so this run doesn't show the course's point that LoRA at full fine-tuning's rate looks worse; it shows that at ten times the rate, LoRA matched full fine-tuning on this task.

#### What Tier 1 doesn't do, and what isn't tested

- Every run ran once, with one seed, so I don't know how much the results would move between runs; the intervals above cover only the sampling of benchmark questions. Each method had one learning rate and one length, which I chose and didn't tune. A longer GRPO run, or one on harder prompts where fewer groups are all correct, might well look different.
- It ran on an H100, not the A100 80 GB the code was written for, so the GPU-hours are H100 hours.
- I didn't score the teacher, Qwen3-8B, on any benchmark, so I can't say how close distillation came to it.
- The replies to the benchmarks stayed in `outputs/` on the deleted machine. Only the scores and three sample replies from the format check are committed, so I can't look at the IFEval replies behind distillation's drop or run paired tests.
- Training data is removed when its question matches a benchmark question exactly, after lowercasing and collapsing whitespace; paraphrases are not caught.
- GPU-hours count the time inside optimizer steps only. Loading models, saving checkpoints and snapshots, and the evaluations are not part of a stage's hours; the machine time in `results/gpu_runs.json` includes everything.
- Peak memory is what PyTorch reports for the training process; I haven't checked that it includes all of vLLM's memory.
- Forgetting on a general benchmark is Tier 2's step 10, not done.
- The brief's other route for step 1 (TRL's SFTTrainer with LoRA on Colab) is still not written; Tier 1's SFT is a full fine-tune of a different model.

### Tier 2 · Stretch on Tinker or one 8×H100 node

#### Step 8 · Reproduce a cookbook recipe

Status: not run yet. Needs: Tinker account or one 8×H100 node. Run: `./run.sh step8`

#### Step 9 · Self-distillation

Status: not run yet. Needs: Tinker account or one 8×H100 node. Run: `./run.sh step9`

Check: TRL has an experimental `SDPOTrainer` (self-distillation policy optimization, in `trl.experimental.sdpo`) to check your version against.

#### Step 10 · Forgetting

Status: not run yet. Needs: Tinker account or one 8×H100 node. Run: `./run.sh step10`

Check: Measure the same general benchmark at every checkpoint with identical settings, so a drop is the method and not the harness.

## Lab checks

The course's success criteria for the whole lab. All four are about the Tier 1 and Tier 2 pipeline, so Tier 0 meets none of them.

- [x] One table: stage, GSM8K, MATH-500, IFEval and GPU-hours, with every number reproducible from a config file. Step 5's table; every setting is in `tier1.toml` and every model and dataset is pinned to a revision. I ran it once, so "reproducible" means the same config, not that I have checked the numbers come out the same twice (the same step, saved twice and scored twice, differed by three problems, step 6).
- [x] You can explain each gain or regression by the method that caused it. Under step 5: SFT's gains on GSM8K and IFEval, distillation's gain on MATH-500, and GRPO's lack of a measurable GSM8K gain (my explanation, that most groups had all-equal rewards, is untested). DPO's IFEval gain and distillation's IFEval drop are each borderline (z about 2.0 and 1.9); the drop, if real, is unexplained.
- [ ] You can state the compute ratio between on-policy distillation and GRPO for the same score, with your own numbers. Step 6 runs the comparison and its rule gives 0.45, but both runs start within noise of the target score, so my numbers don't support a ratio.
- [ ] Tier 2: forgetting is measured, not assumed.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are 111, and they take a few seconds. They download nothing: the DPO tests and the Tier 1 tests build tiny tokenizers and models on the spot. Two tests use mlx-lm, so they run only on a Mac and are skipped on Linux. Against the starter, the 52 that test the TODO functions, or train with them, fail until you write them. They check:

- Step 1: that a no_robots row keeps only roles and contents, and that rows that can't be learned from are dropped; that the files land where mlx-lm looks and mlx-lm's own loader reads both; that the sample of examples is the same every time; each of the 10 answer checks, on answers that pass and answers that fail; that an empty think block is ignored; that every prompt names a known check; that `prompts.json` still has the hash recorded in each step 1 result, so the prompts can't change after the runs; and that step 1's config file gives a LoRA adapter to exactly the layers mlx-lm picks by default plus the embedding, with mlx-lm's own rank, scale and dropout.
- Step 2: the reward on 9 hand-written answers; the advantages by hand and against TRL's formula; that equal rewards give zero advantage and zero gradient, also when float32 rounds the group mean; that the loss is minus the mean advantage when the policy hasn't moved; that clipping stops the gradient where it should; that padding is ignored and each answer is averaged over its own tokens; that a group of one is refused; and that log-probabilities of the last few tokens match a full log-softmax.
- Step 3: the loss formula; log 2 when the policy equals the reference; a finite loss for huge margins; that only answer tokens are summed; that padding to a fixed width changes nothing; and that the token ids, the loss and every gradient match DPOTrainer on a tiny model, for plain-text and chat-format pairs, including a prompt that ends inside a merged token.
- Tier 1's answers: `\boxed{}` extraction (the last box, nested braces, unclosed and empty boxes), number normalization, the exact-match reward in the form TRL calls it, MATH answers through math-verify, and step 4's format check on hand-written replies.
- Tier 1's prompt format, written out in full; GSM8K's reference number; that downloaded data is built once and then read from disk.
- The rules in `tier1.toml`: that the committed config loads, that LoRA's learning rate is higher than full fine-tuning's (step 7's check), and that a config is refused if LoRA's learning rate equals full fine-tuning's or if the two GRPO runs, or distillation and GRPO, differ in their sampling or length, or if the LoRA run has a setting the full run lacks.
- Step 6's tokenizer check, on equal and unequal tokenizers; the GPU-hours to reach a score on a made-up curve; the Wilson interval on two worked cases; and that the scoreboard refuses rows scored with different settings (step 5's check).
- That the GPU-hour clock resumes from a checkpoint's saved time and refuses a checkpoint that lacks it.
- All five TRL trainers on tiny random models with made-up data: that an SFT run stopped after one step resumes from its checkpoint with its clock and its log carried over; that finished stages are kept, their checkpoints removed and not run again; that SFT makes `<|im_end|>` the end-of-sequence token of the saved model; that finished models and snapshots are saved in bf16; that GRPO saves a snapshot every step with growing GPU time and logs the reward step 7 plots; that the LoRA model is saved with its adapters merged; that distillation trains from the SFT model; and that a saved evaluation is reused, not generated again, and the table adds up GPU-hours along the chain of stages.
- That no result file contains a home folder path, or the user or machine name of the computer running the tests (names of five letters or more, as whole words), and that every starter module imports.

## Results

Every file in `results/` comes from a real run and records the date, hardware, OS, Python version and package versions, except `gpu_runs.json`, which I wrote by hand from the command log.

| File | From |
|---|---|
| `step1_sft_lora.json` | Step 1, the default: adapters on the linear layers and the embedding |
| `step1_sft_lora_linear_only_lr1e-05.json` | Step 1 with `--linear-only` |
| `step1_sft_lora_linear_only_lr0.0001.json` | Step 1 with `--linear-only --learning-rate 1e-4` |
| `step2_grpo_mps.json`, `step2_grpo_mps.png` | Step 2 on MPS |
| `step3_dpo.json` | Step 3 |
| `step4_sft.json`, `step4_dpo.json`, `step4_grpo.json` | Step 4's three stages, on one H100 (`step4_sft.json` also has the prompt-format and format checks) |
| `step5_scoreboard.json` | Step 5, after steps 6 and 7 |
| `step6_distill.json`, `step6_curves.png` | Step 6 |
| `step7_lora_vs_full.json`, `step7_reward_curves.png` | Step 7 |
| `gpu_runs.json` | The rented machine behind steps 4 to 7: hours and cost, written by hand |

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 14
- mlx-lm: https://github.com/ml-explore/mlx-lm
- TRL: https://huggingface.co/docs/trl
- PEFT: https://huggingface.co/docs/peft
- DPO paper, Rafailov et al. (2023), "Direct Preference Optimization": https://arxiv.org/abs/2305.18290
- GRPO, from Shao et al. (2024), "DeepSeekMath": https://arxiv.org/abs/2402.03300
- Qwen3-0.6B-Base: https://huggingface.co/Qwen/Qwen3-0.6B-Base
- SmolLM2-360M-Instruct: https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct
- no_robots: https://huggingface.co/datasets/HuggingFaceH4/no_robots
- UltraFeedback, binarized by TRL: https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized
- vLLM: https://github.com/vllm-project/vllm
- GSM8K: https://huggingface.co/datasets/openai/gsm8k
- MATH-500: https://huggingface.co/datasets/HuggingFaceH4/MATH-500
- IFEval: https://huggingface.co/datasets/google/IFEval
- Qwen3-8B: https://huggingface.co/Qwen/Qwen3-8B
- Qwen3-1.7B-Base: https://huggingface.co/Qwen/Qwen3-1.7B-Base
- Qwen3-1.7B: https://huggingface.co/Qwen/Qwen3-1.7B
- TRL's distillation trainer: https://huggingface.co/docs/trl/distillation_trainer
- OpenMathInstruct-2: https://huggingface.co/datasets/nvidia/OpenMathInstruct-2
- Tulu 3 instruction-following SFT data: https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following
- Tulu 3 instruction-following preference pairs: https://huggingface.co/datasets/allenai/tulu-3-pref-personas-instruction-following
- lm-evaluation-harness (IFEval's checkers): https://github.com/EleutherAI/lm-evaluation-harness
- Math-Verify: https://github.com/huggingface/Math-Verify
- Tinker: https://thinkingmachines.ai/tinker/
- SmolLM3-3B-Base: https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base
- OpenThoughts3: https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M
- DeepMath: https://huggingface.co/datasets/zwhe99/DeepMath-103K
- distillation trainer: https://huggingface.co/docs/trl/distillation_trainer
- cookbook recipe: https://github.com/thinking-machines-lab/tinker-cookbook
