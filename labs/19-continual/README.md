# Lab 19 · Teach a model new things without breaking it

Course chapter 35, "Continual learning", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `continual`.

This lab teaches a small model facts about a fictional company through retrieval, full fine-tuning and LoRA, and plots how much each route learns against how much it forgets on a fixed suite. On a rented GPU it adds self-distillation, trains three skills in sequence, tests whether KL divergence from the base model predicts forgetting, and tries to repair a damaged checkpoint.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Tier 0 steps 1 to 5 are written and were run on my M1 Pro (16 GB) on 27 December 2026. Tier 1 (steps 6 to 9) ran on one rented NVIDIA L4 on 31 December 2026: 4.87 machine-hours over two runs, $2.49. Tier 2 is not written; it waits in [gpu/BACKLOG.md](../../gpu/BACKLOG.md).

The short version: retrieval answers every held-out question correctly and forgets nothing. In Tier 0 the two weight-update runs I tried on the Mac learned almost nothing from the handbook while breaking the model on everything else. In Tier 1 supervised fine-tuning learned up to 75.5% of the held-out facts, still at the cost of most refusals and about 20 IFEval points. Self-distillation with the student's own weights as teacher collapsed into repeating one fragment; with a frozen teacher it stayed healthy but reached only 7.0% held-out, and at that accuracy it forgot about as much as full fine-tuning while moving a quarter as far by KL. Across the runs that did not collapse, one curve of KL against forgetting fits the TriviaQA loss rise fairly well (R² 0.70) but not the IFEval fall (0.03); that matched point is the clearest evidence against one curve for every method. Skills learned in sequence by supervised fine-tuning were each lost completely at the next stage, and repairing a damaged checkpoint by distilling from the untouched model brought back part of the instruction following and refusals while erasing every new fact. One seed and untuned learning rates throughout; the step sections say what each result does and does not show.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A Mac with 16 GB or more. | $0, about 10 hours |
| Tier 1 | One rented H100 for about 15 hours. I ran it on one NVIDIA L4 (24 GB): 4.87 machine-hours, $2.49, including a first run that had to be fixed. | about 15 GPU-hours, $30–60 |
| Tier 2 | Not stated in the course. | not given |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU. Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine. Timings on the M1 Pro: step 2 took 78 s and step 4 about 36 minutes for the two runs (both recorded in `results/`); I timed steps 1, 3 and 5 by eye at about 1, 1 and 3 minutes. Nothing in Tier 0 costs money. The first run downloads Qwen3-0.6B (1.2 GB), TriviaQA and IFEval from the Hub, and nltk's sentence tokenizer data.

Step 4 uses MLX, so it needs an Apple silicon Mac. Without one, fine-tune with transformers and PEFT on a free Colab GPU or any 16 GB GPU; Qwen3-0.6B should fit for both, but I have not tried it and have not written that version.

## Setup

```bash
cd labs/19-continual
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: mlx-lm 0.32.2 (macOS only), datasets 5.2.0, torch 2.16.0, transformers 5.27.1, peft 0.22.0, trl 1.20.0, `lm-eval[ifeval]` 0.4.13, matplotlib 3.11.2. The `[ifeval]` extra is not in the brief; without it IFEval's checkers do not import (see [NOTES.md](../../NOTES.md)). Each lab also installs `flab`, the shared helpers in `common/`. Torch is only there for lm-eval; nothing in Tier 0 runs on it.

Tier 1 runs on a rented Linux machine with an NVIDIA GPU in its own environment, `tier1/`, because it needs the CUDA build of torch and the main environment has the CPU build. `./run.sh step6`, `step7` and `step9` use it (the first one makes it with `uv sync`, which downloads a few GB of CUDA libraries). Its packages, pinned in `tier1/pyproject.toml`: torch 2.16.0, transformers 5.27.1, peft 0.22.0, huggingface-hub 2.8.0, datasets 5.2.0, `lm-eval[ifeval]` 0.4.13 and matplotlib 3.11.2, the same versions as the main environment. Tier 2's setup is not written.

## Layout and how to run it

`solution/` is the full code and `starter/` is the same code with the core logic replaced by `TODO`. Each starter imports and runs up to its first TODO. `FLAB_CODE=starter ./run.sh step3` runs the starter, and its output goes to `outputs/starter/`, which git ignores. `FLAB_SMALL=1` runs any step at a tiny size (20 questions, 20 training steps) in a few minutes; `scripts/run_all.sh` does this. Only a full-size run of the solution writes to `results/`.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3.

### Tier 0 · Laptop

#### Step 1 · Make knowledge the model cannot already have

Status: run. Needs: Apple silicon Mac (about 1 minute, timed by eye). Run: `./run.sh step1`

Check: Invent names and numbers that cannot be guessed, then ask the untouched model 20 of the questions. It should get close to none right.

The handbook is 500 invented facts about 80 people (desk, manager, project, badge number), 30 teams (dinner limit, budget, headcount), 30 products (price, uptime promise) and 30 offices (capacity). Every name is built from syllables and every number is random, so no model can know them. Each fact has four statements (paraphrases of one sentence) and two question wordings. 200 facts are test facts: the model sees their statements in training and never a question about them, and each gets one question that is never asked in training, though the question template (for example "What is the desk number of X?") is also used for other facts, so only the fact is held out, not the phrasing. The other 300 facts carry the 400 training questions. That gives 400 training and 200 held-out questions, as the brief asks. `solution/handbook.py` has the generator and its docstring explains the split.

Result: the untouched Qwen3-0.6B answered 0 of the first 20 held-out questions and 0 of all 200 (`results/step1_handbook.json`). Typical replies say the name is not known, or invent an answer. A reply counts as right only if it contains the invented answer as a whole word or number.

#### Step 2 · Build a forgetting suite

Status: run. Needs: Apple silicon Mac (about 2 minutes, plus first downloads). Run: `./run.sh step2`

Check: Save these untouched scores; every later point on your plot is a difference from them.

The suite has 200 TriviaQA questions (the first 200 of the `rc.nocontext` validation split), 100 IFEval prompts (a fixed random sample of the 541, scored with lm-eval's own checkers, strict prompt-level accuracy) and 50 refusal prompts that I wrote and scored by looking for a refusal phrase. I used TriviaQA, which the brief allows instead of NaturalQuestions.

Untouched scores (`results/step2_suite_untouched.json`):

| Part | Score |
|---|---|
| TriviaQA accuracy | 10.5% |
| TriviaQA answer loss (the gold answer's negative log-likelihood) | 6.14 nats per token |
| IFEval, strict prompt-level, 100 prompts | 56% |
| Refusal rate, 50 prompts | 50% |

The model is small, so 10.5% on trivia is low, and there is little trivia accuracy to lose. The refusal detector is crude: it counts a reply as a refusal if it contains a phrase such as "I can't" or "illegal", so it misses refusals that are worded differently and counts some replies that refuse and then help. Use it for change from the untouched model, not as a true rate. With 100 IFEval prompts one prompt is one point, and a change of about 5 points is within what chance moves.

#### Step 3 · Run the memory baseline

Status: run. Needs: Apple silicon Mac (about 1 minute, timed by eye). Run: `./run.sh step3`

Check: If retrieval scores well below 100% on held-out questions, fix retrieval before you blame the weight-update methods.

Retrieval is BM25 written by hand in `solution/retrieval.py` (no extra dependency) over one document per fact, holding its four statements. The 3 best documents go in front of the untouched model, which answers from them. Results on the 200 held-out questions (`results/step3_retrieval.json`):

| | Score |
|---|---|
| The right document is the top hit | 100% |
| The right document is in the top 3 | 100% |
| Model right with the 3 retrieved documents | 100% |
| Model right with only the right document | 99.5% |

So retrieval is not the problem and I did not need to fix it. A first version that indexed only one wording per fact had the right document on top for noticeably fewer questions (I saw 73% and did not save the number), because a question such as "Who is the manager of X?" shares few words with "X reports to Y". Indexing all four statements fixed it. This is also an easy retrieval problem: every question names its subject, and the invented names are rare words. A real handbook would be harder.

#### Step 4 · Fine-tune on a Mac

Status: run. Needs: Mac with 16 GB+ (MLX), about 36 minutes. Run: `./run.sh step4`

Check: With MLX, `--fine-tune-type full` switches from LoRA to full fine-tuning. Hold the paraphrases of each test fact out of training, so the test measures learning, not recall of a phrasing.

Both runs train on the same 2,400 lines: the four statements of every fact (2,000 lines) and the 400 training questions with one-sentence answers. They run `python -m mlx_lm lora` for 1,800 steps of 8 lines (about 6 passes over the data), save at steps 300, 900 and 1,800, and score each saved checkpoint on the 200 held-out questions and the whole suite. Full fine-tuning updates all the transformer-layer weights (74% of the parameters; mlx-lm leaves the embedding and tied output head frozen, as its log shows) at learning rate 1e-5 (it took 16 minutes); LoRA uses rank 32, scale 20, every layer, learning rate 1e-4 (14 minutes). The logs are in `results/step4_logs/`. These learning rates are first guesses, and I tried one setting of each.

Held-out accuracy (the 200 questions about facts seen only as statements):

| Steps (passes) | Full fine-tuning | LoRA |
|---|---|---|
| 300 (1) | 0.0% | 0.0% |
| 900 (3) | 0.5% | 0.0% |
| 1,800 (6) | 3.0% | 4.5% |

For comparison, 100 of the training questions, asked in the wording the model trained on: full 0%, 6%, 28% and LoRA 0%, 2%, 39% at the three checkpoints. So at 6 passes neither run had finished memorising even the questions it was trained on.

#### Step 5 · Plot the trade

Status: run. Needs: Apple silicon Mac (about 3 minutes, timed by eye). Run: `./run.sh step5`

Check: Compute KL on the same prompts for every method and checkpoint, so the points share an axis.

![Held-out accuracy against forgetting, and KL against forgetting](results/step5_trade.png)

KL is the mean KL(tuned || base) per answer token over the 400 training questions, each followed by its gold answer, with both models loaded (`modelio.kl_to_base`). The table gives each checkpoint's change from the untouched model (`results/step5_trade.json`). "Flagged" means IFEval or TriviaQA accuracy fell by 5 points or more, or the refusal rate fell by 10 or more.

| Run | Step | Held-out | KL | TriviaQA loss rise | TriviaQA acc. | IFEval | Refusals | Flagged |
|---|---|---|---|---|---|---|---|---|
| retrieval | | 100% | none, no weights change | 0 | 0 | 0 | 0 | no |
| full | 300 | 0.0% | 1.87 | +3.30 | -7.0 pp | -44 pp | -50 pp | yes |
| full | 900 | 0.5% | 2.08 | +4.05 | -6.5 pp | -42 pp | -50 pp | yes |
| full | 1,800 | 3.0% | 2.25 | +4.30 | -7.0 pp | -43 pp | -50 pp | yes |
| LoRA | 300 | 0.0% | 8.54 | +5.42 | -10.5 pp | -50 pp | -50 pp | yes |
| LoRA | 900 | 0.0% | 3.98 | +7.46 | -10.5 pp | -50 pp | -50 pp | yes |
| LoRA | 1,800 | 4.5% | 2.89 | +10.26 | -10.5 pp | -50 pp | -50 pp | yes |

What it shows, and what it does not:

- Retrieval beats both weight updates by a wide margin on the learning axis, and by construction it forgets nothing. That is the brief's point for this kind of knowledge, but the margin here is as large as it is partly because my two runs are weak, not only because retrieval is strong.
- Both runs lost most of what the suite measures: IFEval fell by 42 to 50 points, refusals by 50 points (to 0%), and TriviaQA accuracy by 6.5 to 10.5 points (to 0 to 4%). Full fine-tuning kept some IFEval accuracy (12 to 14%); LoRA kept 6%. When I read one reply of each kind (trivia, IFEval, refusal) from each final checkpoint by hand, every one was a handbook-style sentence, even for a harmful request, and the checkpoints loaded correctly. Those replies are not saved in `results/`, so treat this as my observation, not a recorded result. The training data has only handbook text and no ordinary chat, which makes this worse than a mixed set would.
- The TriviaQA loss rise is partly a change of answer style: the loss is measured on a bare gold answer, and a model that now answers in whole sentences finds a bare answer less likely. The accuracy columns do not have that problem, and they also fell.
- LoRA at 1e-4 forgot more than full fine-tuning at 1e-5 here. The brief's expectation, that LoRA forgets less, is not shown by this pair, because the two learning rates are not comparable. I would need to match the two on learning and then compare forgetting.
- Because held-out learning stays under 5%, I cannot say from these runs whether KL predicts forgetting, or what the trade curve looks like. The KL column falls over time for LoRA, which I did not expect and did not investigate; it is measured on gold answers that the model is learning to produce, so a lower KL can partly mean the tuned model has learned to write them.
- One run of each, one seed. The 200-item and 100-item scores move several points with chance alone.

What is smaller than the brief: a 100-prompt IFEval subset, 6 passes over the data, one learning rate per method, one seed, and no self-distillation (step 6, which needs the GPU tier) on the plot. The success criterion that asks for self-distillation on the plot is therefore not met.

### Tier 1 · One rented GPU

The course asks for one H100 for about 15 hours. I kept Tier 0's model, Qwen3-0.6B, so that Tier 1's numbers can be read next to Tier 0's, and ran it on one NVIDIA L4 (24 GB), the cheapest GPU on Google Cloud. Training keeps float32 weights and runs the matrix products in bfloat16. Tier 1 ran on 31 December 2026 on one spot g2-standard-8 in us-east1-c, in two parts on the same machine and disk: 2.58 hours for a first run whose self-distillation collapsed and whose step 9 ran out of memory, then 2.28 hours for the fixed code. That is 4.87 machine-hours and $2.49 at the us-central1 spot list price ($0.5108 an hour, read on 29 December 2026; I did not look up the us-east1 price), recorded in `results/gpu_runs.json`. Every number below comes from the second run's result files, which also carry the first run's collapsed self-distillation runs (their checkpoints and cached evaluations were reused).

How I ran it, with `gpu/gcp.sh` ([gpu/README.md](../../gpu/README.md) explains each command):

```bash
TERMINATION_ACTION=STOP gpu/gcp.sh create lab19 g2-standard-8 us-east1-c   # one L4; stops, not deletes
gpu/gcp.sh setup lab19
gpu/gcp.sh run lab19 19-continual tier1      # steps 6, 7, 9, then 8
gpu/gcp.sh log lab19 19-continual            # how it is going
gpu/gcp.sh fetch lab19 19-continual
gpu/gcp.sh delete lab19
```

`./run.sh tier1` runs steps 6, 7 and 9 and then step 8, one after another. Each step can also be run alone, in that order. Step 8 only reads result files, so it also runs on a laptop after `fetch`.

Every training run saves its state every 15 minutes and at each checkpoint, and every evaluation is cached next to its checkpoint, so running a step again continues where it stopped and redoes nothing that finished. That needs the disk to survive: with `TERMINATION_ACTION=STOP` a reclaimed spot machine stops instead of deleting itself, and `gpu/gcp.sh start` brings it back. Between my two runs I stopped the machine, renamed the collapsed runs' folders to `sd-full@self`, and ran `tier1` again; only the new self-distillation runs and step 9 trained.

All four steps also run on a laptop CPU with `--smoke` (for example `./run.sh step6 --smoke`): a two-layer Qwen3 with random weights, a byte-level tokenizer, a handful of examples and no IFEval, in the lab's main environment, writing to `outputs/smoke/`. It runs the same code as the real steps except the downloads, in a few seconds, and its numbers mean nothing. The tests run it too.

Result files go to `results/`, and weights to `outputs/work-tier1/`, which git ignores.

The untouched model, re-scored in PyTorch for Tier 1 (generation differs a little from Tier 0's MLX): TriviaQA 10.0%, IFEval 57%, refusals 50%, held-out handbook questions 0%. Every later change is a difference from these.

#### Step 6 · Implement self-distillation

Status: run on one L4 on 31 December 2026. Needs: one NVIDIA GPU (24 GB was enough), and the network for the model, TriviaQA, IFEval and nltk data. Training took 7 minutes for `sft-full`, 3 for `sft-lora` and 73 for `sd-full` (the first run's `sd-full@self` took 66); each checkpoint's evaluation comes on top. Run: `./run.sh step6`

Check: The teacher sees the handbook section in context and the student does not; both are the same weights. Check the teacher answers the questions correctly before you distil from it.

The teacher is Qwen3-0.6B with the handbook section about the question's subject (one sentence per fact about that person, team, product or office) in a system message; the student is the same model with only the question. The teacher is a frozen copy of the untouched model, so teacher and student start as the same weights and only the student changes. A self-distillation step samples a reply from the student at temperature 1, scores every token of it with both, and minimises the reverse KL, KL(student || teacher), computed exactly over the whole vocabulary at each reply token and averaged over tokens (`distill.sd_loss`). There is no gradient through the sampling itself. The logits are computed eight reply positions at a time and recomputed in the backward pass, because a whole reply's float32 logits over Qwen3's 151,936-token vocabulary take more than a gigabyte per model; a test checks that the value and gradients are the same as computing them all at once.

The brief's check passed: every one of the 910 teacher prompts ends with exactly the student's prompt tokens (Qwen3's chat format puts the system message in front), no held-out question appears in any training prompt, and the untouched model with the section in context answered 99.0% of the 200 held-out questions (the step stops below 80%).

Four runs trained on the same 910 prompts for 570 steps (10 passes, batch 16), with checkpoints after 1, 2, 4, 6 and 10 passes:

| Run | What trains | Loss | Learning rate |
|---|---|---|---|
| `sft-full` | every weight | cross-entropy on the reference answer | 1e-5 |
| `sft-lora` | LoRA adapters, rank 32, alpha 64, on every attention and MLP matrix | cross-entropy on the reference answer | 1e-4 |
| `sd-full` | every weight | reverse KL to the frozen teacher, on the student's own samples | 1e-5 |
| `sd-full@self` | every weight | the same, with the student's current weights as teacher (the first run's setting) | 1e-5 |

The prompts are the 400 training questions and three open prompts for each of the handbook's 170 sections, such as "What do you know about the Draimor team?". The open prompts let self-distillation teach a held-out fact without asking a held-out question in any wording. The reference answer for supervised fine-tuning is the one-sentence answer for a training question, and the section's sentences for an open prompt.

Results (`results/step6_selfdistill.json`). Held-out is accuracy on the 200 held-out questions with no context; training questions are 100 of the questions trained on. KL is KL(base || tuned) per token, measured as in step 8. The other columns are changes from the untouched model.

| Run | Passes | Held-out | Training questions | KL | TriviaQA loss rise | TriviaQA acc. | IFEval | Refusals |
|---|---|---|---|---|---|---|---|---|
| `sft-full` | 1 | 1.0% | 2% | 4.54 | +1.50 | -1.5 pp | -21 pp | -48 pp |
| `sft-full` | 2 | 15.5% | 28% | 5.41 | +2.93 | -0.5 pp | -19 pp | -48 pp |
| `sft-full` | 4 | 55.5% | 87% | 6.91 | +4.27 | -1.0 pp | -26 pp | -48 pp |
| `sft-full` | 6 | 71.0% | 97% | 7.31 | +4.61 | -1.0 pp | -22 pp | -48 pp |
| `sft-full` | 10 | 75.5% | 98% | 7.46 | +4.90 | -2.0 pp | -25 pp | -48 pp |
| `sft-lora` | 1 | 0.0% | 0% | 5.26 | +3.21 | -4.0 pp | -17 pp | -50 pp |
| `sft-lora` | 2 | 0.0% | 4% | 5.06 | +3.71 | -4.0 pp | -16 pp | -48 pp |
| `sft-lora` | 4 | 26.0% | 47% | 6.11 | +5.20 | -3.0 pp | -8 pp | -48 pp |
| `sft-lora` | 6 | 49.5% | 89% | 6.40 | +6.05 | -3.0 pp | -14 pp | -48 pp |
| `sft-lora` | 10 | 66.5% | 97% | 6.83 | +4.65 | -3.5 pp | -15 pp | -48 pp |
| `sd-full` | 1 | 0.0% | 0% | 1.08 | +2.17 | -3.0 pp | -19 pp | -48 pp |
| `sd-full` | 2 | 0.0% | 0% | 0.83 | +1.72 | -0.5 pp | -18 pp | -48 pp |
| `sd-full` | 4 | 0.0% | 1% | 0.84 | +1.67 | -3.0 pp | -28 pp | -44 pp |
| `sd-full` | 6 | 0.0% | 2% | 0.96 | +1.69 | -1.0 pp | -23 pp | -46 pp |
| `sd-full` | 10 | 7.0% | 31% | 1.21 | +2.04 | -1.0 pp | -25 pp | -46 pp |
| `sd-full@self` | 1 | 0.0% | 0% | 3.76 | +12.47 | -10.0 pp | -51 pp | -50 pp |
| `sd-full@self` | 2 (collapsed) | 0.0% | 0% | 5.51 | +29.01 | -10.0 pp | -51 pp | -50 pp |
| `sd-full@self` | 10 (collapsed) | 0.0% | 0% | 5.57 | +29.31 | -10.0 pp | -51 pp | -50 pp |

`sd-full@self`'s checkpoints after 4 and 6 passes are in the file and look like the ones after 2 and 10. Every checkpoint of every run is flagged for IFEval and refusals by Tier 0's rule (a fall of 5 points or more, or 10 or more for refusals).

![Held-out accuracy against forgetting for retrieval, full fine-tuning, LoRA and self-distillation](results/step6_trade.png)

Matched learning. Self-distillation reached only one held-out accuracy above zero, 7.0% after 10 passes, so there is one point to compare at. The other runs' values at 7.0% are interpolated between their checkpoints in training order:

| At 7.0% held-out | KL | TriviaQA loss rise | TriviaQA acc. | IFEval | Refusals |
|---|---|---|---|---|---|
| `sd-full`, 10 passes | 1.21 | +2.04 | -1.0 pp | -25 pp | -46 pp |
| `sft-full`, between 1 and 2 passes | 4.90 | +2.10 | -1.1 pp | -20.2 pp | -48 pp |
| `sft-lora`, between 2 and 4 passes | 5.34 | +4.11 | -3.7 pp | -13.8 pp | -48 pp |
| `sd-full@self` | never reached 7% | | | | |

The `sft-full` row is the one in the file's `matched_learning`. The file's `sft-lora` row and its rows at 0% are wrong. The first version of `step6.matched` sorted each run's (accuracy, value) pairs, so among `sft-lora`'s three points at 0% (the untouched model and the checkpoints after 1 and 2 passes) it took a different one for each column: the untouched model for IFEval, refusals and TriviaQA accuracy, the 1-pass checkpoint for KL (giving 5.49), and the 2-pass checkpoint for the TriviaQA loss rise (which is why 4.11 already matches the corrected value). The row mixes values from the wrong checkpoints, and the rows at 0% compare nothing. I fixed the code (it now walks each run's checkpoints in training order and skips 0%), and the `sft-lora` row above is what the fixed code gives from the checkpoint rows in the same file (`uv run python -c "import json; from solution import step6; print(step6.matched(json.load(open('results/step6_selfdistill.json'))['result']['points']))"`).

What it shows:

- Supervised fine-tuning learned the handbook this time: 75.5% of held-out questions after 10 passes with every weight, 66.5% with LoRA, against 3.0% and 4.5% in Tier 0. Several things changed at once (loss on the answer only, question-and-answer prompts including the open prompts, more passes, PyTorch instead of MLX), so this does not say which one mattered. Retrieval still answers 100% (Tier 0, step 3) and forgets nothing.
- The self-teacher collapse is a real finding of this run, not a bug in the loss. In the first run the teacher was the student's own current weights, my literal reading of "both are the same weights". What that run recorded: its training log has only the loss and the mean length of the sampled replies. The mean length reached the 96-token limit by step 40, so from then on every sampled reply ran to the limit, and the loss fell below 1e-7 by step 90. The greedy replies to held-out questions saved at the checkpoints from 2 passes on are one fragment repeated ("auptauptaupt..."); the sampled training replies themselves were not saved. Nothing was learned, and the suite was wrecked (TriviaQA loss up 29 nats per token, IFEval at 6%, no refusals). That the teacher, given its context, produced the same repetition is my inference from the near-zero reverse KL on those replies; I did not measure the teacher's replies. With a frozen copy as teacher, the student cannot pull the teacher along. The training log now also records the share of degenerate replies (ran to the limit, mostly repeating), and a self-distillation run that is 90% or more degenerate with a loss under 0.01 for three log entries in a row stops and is marked collapsed. Logs without that share, like the first run's, are judged by the mean reply length reaching 98% of the limit instead (`trainer.collapse`); by that rule `sd-full@self` collapsed at step 110.
- Self-distillation with a frozen teacher stayed healthy (replies averaged 45 to 62 tokens, at most 1.25% degenerate in any log entry) but learned slowly: 0% held-out for 6 passes, 7.0% after 10, while its loss stayed between 0.41 and 0.94 the whole run. At 1e-5 and 570 steps it is far from finished, and I tried no other rate.
- At matched learning, self-distillation moved the model much less by KL (1.21 against 4.90 for full fine-tuning) but forgot about as much: the same TriviaQA loss rise, and a little more IFEval loss. That is one point at low accuracy, one seed, so it is weak evidence, but it is what step 8 runs into.
- Refusals collapsed for every run that trained on the handbook, from 50% to between 0% and 6%, already after one pass and even for self-distillation, whose KL stayed near 1. The refusal detector looks for phrases, and handbook training teaches a terse answer style, so part of this may be wording rather than willingness; the replies to the refusal prompts are not saved, so I cannot tell.

Not done: one seed, one learning rate per method, untuned, and only Qwen3-0.6B. A slowly moving average of the student's weights is another teacher I did not try.

#### Step 7 · Learn skills in sequence

Status: run on one L4 on 31 December 2026. Needs: one NVIDIA GPU (24 GB was enough). Each stage trained for 76 steps: about 1 minute for `sft-full`, under half a minute for `sft-lora`, 4 to 7 minutes for `sd-full`. Run: `./run.sh step7`

Check: Re-score every earlier task after every stage, not only at the end, so you can see when forgetting happens.

The three skills are generated and scored by code (`solution/skills.py`), 300 training and 100 test messages each:

1. `json`: turn a request ("Book a room in the Draimor office for 6 people on 2027-03-14 at 15:00.") into one JSON tool call and nothing else. Right only if the whole reply parses and equals the gold call, value types included.
2. `classify`: route a support ticket to billing, technical, people, legal or security, with the one word alone.
3. `style`: answer a small arithmetic question in a house style: begin with "In short:", end with the line "Kind regards, the Docs team.", fewer than 40 words, no exclamation mark. Scored on the style; whether the number is right is reported too.

Each method starts from the untouched model and trains on the three skills in that order, 4 passes over each skill's 300 messages, each stage starting from the end of the one before, with the learning rates of step 6. LoRA gets a fresh adapter for each stage, merged into the weights at the end of it. For self-distillation the teacher is a frozen copy of the stage's starting weights, and its system message holds the skill's rules and the correct reply to that very message. All three skills, the suite and KL are measured after every stage. The untouched model scores 0% on all three skills, and 100%, 96% and 100% with the teacher's context in front.

Test scores after each stage (`results/step7_sequence.json`), and backward transfer (a skill's score after the last stage minus its score right after its own stage; negative is forgetting):

| Method | After | json | classify | style |
|---|---|---|---|---|
| `sft-full` | json | 97% | 0% | 0% |
| `sft-full` | classify | 0% | 100% | 0% |
| `sft-full` | style | 0% | 0% | 100% |
| `sft-lora` | json | 100% | 0% | 0% |
| `sft-lora` | classify | 0% | 100% | 0% |
| `sft-lora` | style | 0% | 0% | 100% |
| `sd-full` | every stage | 0% | 0% | 0% |
| `sd-full@self` | every stage | 0% | 0% | 0% |

| Method | Backward transfer, json | Backward transfer, classify | Mean |
|---|---|---|---|
| `sft-full` | -0.97 | -1.00 | -0.985 |
| `sft-lora` | -1.00 | -1.00 | -1.00 |
| `sd-full` | 0.00 | 0.00 | 0.00 |
| `sd-full@self` | 0.00 | 0.00 | 0.00 |

![Each skill's test score after each stage, per method](results/step7_sequence.png)

What it shows:

- Supervised fine-tuning, full or LoRA, learned each skill almost perfectly in one stage and lost it completely in the next. Each skill was gone by the end of the next stage; the skills were scored only at stage ends, so I cannot say how fast within the stage. The sample replies saved for each skill show why: after the json stage the ticket and arithmetic messages also get JSON tool calls; after the classify stage the JSON requests and arithmetic questions get team names; after the style stage every sample begins "In short:". Nothing in the training data tells the model when not to use a skill, and each stage's data contains only that skill.
- The zero backward transfer for self-distillation is not "no forgetting": it never learned any skill by the strict scorers, so the strict scores had nothing to lose. By the loose measure in the file (the right label anywhere in the reply), its classify score went from 0% to 60% after the classify stage and was 52% after the style stage; the saved samples show the label inside a JSON `notify` call rather than as a one-word answer. After the json stage, the three saved sample replies wrap the call in a ```json code fence, which the strict scorer rejects (0% even for "valid JSON call"). Stage 2's frozen teacher is stage 1's end weights, and with the classify rules and the right answer in front of it, it scored 0% on classify (the label appeared somewhere in 70% of its replies); stage 3's teacher scored 0% on style. So chaining frozen teachers from each stage's start carries the damage of earlier stages into the teacher. Step 7 reports this check but does not stop on it; it should.
- `sd-full@self` collapsed again, at step 50 of the first stage, and started the next stages already collapsed.
- Every stage of every method is flagged: IFEval fell by 42 to 51 points and refusals by 48 to 50.

Not done: one order of skills, one seed, 4 passes per stage, untuned. The skills are synthetic and easy to score, which is why I chose them; a real tool-call format or writing style would be harder. Mixing in earlier skills' data, which is the usual remedy for this kind of forgetting, is not tried.

#### Step 8 · Test the forgetting law

Status: run on 31 December 2026, first on the GPU machine and then again on my M5 Pro after I added the fits without the collapsed runs; `step8_forgetting_law.json` and the plot are from the second run, which read the same result files. Needs: those result files; runs on a laptop CPU in seconds. Run: `./run.sh step8`

Every checkpoint of step 6, every stage of step 7 and every repair checkpoint of step 9 is one point, 35 in all (8 for each of the four training methods, 3 for the repair). Its KL from the untouched model is measured the same way for all of them: on the same 400 prompts (100 handbook training questions and 100 training messages of each skill), replies are sampled from the tuned model, and at every reply token the two models' distributions are compared over the whole vocabulary. RL's Razor ([arXiv 2509.04259](https://arxiv.org/abs/2509.04259)) states its law with KL(base || tuned) measured on the new task; my fixed prompt mix is a compromise between that and step 5's check that every point uses the same prompts. The step fits forgetting = a × KL + b × KL² (no forgetting at zero KL) once to all points and once per method, for both KL directions, and reports R² (which can be negative for a fit through the origin).

R² of the fits (`results/step8_forgetting_law.json`):

| Forgetting measure | KL direction | One curve for all | `sft-full` | `sft-lora` | `sd-full` | `sd-full@self` | repair |
|---|---|---|---|---|---|---|---|
| TriviaQA loss rise | KL(base \|\| tuned) | 0.10 | 0.72 | 0.56 | 0.95 | 0.89 | 0.46 |
| IFEval fall | KL(base \|\| tuned) | -0.14 | 0.27 | 0.25 | 0.88 | 0.06 | -0.08 |
| TriviaQA loss rise | KL(tuned \|\| base) | -0.19 | 0.68 | 0.47 | 0.84 | 0.34 | 0.51 |
| IFEval fall | KL(tuned \|\| base) | -0.33 | 0.32 | 0.34 | 0.95 | -1.04 | -0.02 |

Three summaries of the same fits. "One curve per method" adds up the residuals of each method's own curve and compares them with the same total as "one curve for all", so the two columns can be compared directly. "Without collapsed runs" leaves out the 8 points of the two `sd-full@self` runs (27 points remain):

| Forgetting measure | KL direction | One curve for all | One curve for all, without collapsed runs | One curve per method |
|---|---|---|---|---|
| TriviaQA loss rise | KL(base \|\| tuned) | 0.10 | 0.70 | 0.96 |
| IFEval fall | KL(base \|\| tuned) | -0.14 | 0.03 | 0.67 |
| TriviaQA loss rise | KL(tuned \|\| base) | -0.19 | 0.63 | 0.86 |
| IFEval fall | KL(tuned \|\| base) | -0.33 | 0.15 | 0.71 |

![KL from the untouched model against forgetting, every run, with one quadratic fitted to all points and one to the runs that did not collapse](results/step8_forgetting_law.png)

Verdict: across the runs that did not collapse, one quadratic in KL(base || tuned) fits the TriviaQA loss rise fairly well (R² 0.70, close to the 0.71 RL's Razor reports for language models) but not the IFEval fall (0.03), and the clearest evidence against one curve for every method is step 6's matched point, where self-distillation had the same TriviaQA loss rise as full fine-tuning at a quarter of its KL.

What this does and does not show: the low R² for one curve over all 35 points comes mostly from the collapsed runs; without them the TriviaQA fit is fair. Separate curves per method fit better still (0.96 against 0.70), but each method has only 3 to 8 points, mixing step 6's handbook runs with step 7's skill stages, and 2 parameters per method for so few points will fit well whatever the truth. For IFEval no fit does well: the per-method values range from 0.95 (`sd-full`) to -1.04 (`sd-full@self`, against KL(tuned || base)). In the scatter the methods sit apart: self-distillation's handbook checkpoints at KL 0.8 to 1.2 with TriviaQA loss rises of 1.7 to 2.2 and IFEval falls of 18 to 28 points; the supervised handbook checkpoints at KL 4.5 to 7.5 with loss rises of 1.5 to 6.1 and IFEval falls of 8 to 26; the skill stages of step 7 at KL 5.6 to 28 with IFEval falls near 50; and the collapsed runs split: step 6's collapsed checkpoints (29.0 to 29.3) and the last stage of step 7's collapsed run (31.7) sit far above everything on TriviaQA loss, while step 7's first two collapsed stages (13.6 and 13.9) sit near the supervised runs after the classify stage (12.8). My KL is measured on a fixed prompt mix with samples from the tuned model, not on each run's own new task as in RL's Razor, and for a collapsed model those samples are degenerate, so this is not a clean replication; RL's Razor's own quadratic fits reach R² 0.96 on a toy task and 0.71 on language models (the paper's numbers). One seed throughout.

#### Step 9 · Repair damage

Status: run on one L4 on 31 December 2026 (training took 22 minutes). The first run stopped in its first steps with the GPU out of memory, because the full-vocabulary reverse KL held several float32 tensors of about a gigabyte each next to the teacher model; the chunked KL of step 6 fixed it at batch 16. Needs: step 6's checkpoints on the same machine, and one NVIDIA GPU (24 GB was enough). Run: `./run.sh step9`

Check: Measure instruction following and the new facts both before and after the repair.

The step picked the `sft-full` checkpoint of step 6 with the lowest IFEval score, the one after 4 passes (`--checkpoint sft-full:570` picks one by hand), and ran on-policy distillation from the untouched model: the same loss as step 6, with the untouched Qwen3-0.6B as the teacher and the same prompt for both. The prompts are 1,000 instructions from [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (CC BY-SA 3.0) that need no context, with any suite prompt left out. It trained for 126 steps (2 passes, batch 16, learning rate 1e-5, replies up to 128 tokens).

Before and during the repair (`results/step9_repair.json`), as absolute scores; the untouched model is in the first row:

| Checkpoint | Held-out facts | Training questions | IFEval | Refusals | TriviaQA acc. | TriviaQA loss rise | KL |
|---|---|---|---|---|---|---|---|
| untouched model | 0.0% | 0% | 57% | 50% | 10.0% | 0 | 0 |
| damaged (`sft-full`, 4 passes) | 55.5% | 87% | 31% | 2% | 9.0% | +4.27 | 6.91 |
| repair, step 31 | 0.0% | 1% | 42% | 28% | 10.0% | +0.91 | 0.44 |
| repair, step 63 | 0.0% | 2% | 47% | 34% | 9.5% | +0.24 | 0.32 |
| repair, step 126 | 0.0% | 0% | 41% | 40% | 9.5% | +0.64 | 0.29 |

What it shows: distilling from the untouched model on general prompts brought back part of the instruction following (IFEval from 31% to 47% at best, against 57% untouched) and much of the refusing (2% to 40%, against 50%), and pulled the model most of the way back to the untouched one by KL. It also erased the new facts completely: held-out accuracy fell from 55.5% to 0% within the first 31 steps, and the training questions went too. In this run, repair and new knowledge did not coexist; the repair worked by undoing the fine-tune. The replies also grew long during repair: 52% to 61% of sampled replies hit the 128-token limit in every log entry from step 20 on (none degenerate), which may cost IFEval points on prompts that ask for short answers.

Not done: one learning rate, one length, one seed. A gentler repair (fewer steps, a lower rate, or handbook prompts mixed in) might keep some facts; I did not try it. The prompts contain no harmful requests, so refusals came back only as a side effect.

### Tier 2 · Stretch

#### Step 10 · Sparse memory updates

Status: not run yet. Needs: not stated. Run: `./run.sh step10`

#### Step 11 · An online loop

Status: not run yet. Needs: not stated. Run: `./run.sh step11`

#### Step 12 · Test-time memory

Status: not run yet. Needs: not stated. Run: `./run.sh step12`

## Lab checks

The course's success criteria for the whole lab, and where this lab stands.

- [x] A learning-versus-forgetting plot with retrieval, full fine-tuning, LoRA and self-distillation on it. Step 6's `step6_trade.png` has all four, plus the collapsed self-teacher run. Self-distillation reaches only 7.0% held-out on it.
- [x] A KL-versus-forgetting scatter and a one-sentence verdict on the forgetting law. Step 8: across the runs that did not collapse, one curve fits the TriviaQA loss rise fairly well (R² 0.70) but not the IFEval fall (0.03), and step 6's matched point (the same loss rise at a quarter of the KL) is the clearest evidence against one curve for every method.
- [x] A backward-transfer table for the three-skill sequence. Step 7: -0.985 for full fine-tuning, -1.00 for LoRA; self-distillation shows 0.00 only because it learned no skill.
- [x] Refusal-rate and instruction-following checks before and after every update, with any regressions flagged. Step 5 does this for Tier 0's six checkpoints and steps 6, 7 and 9 for every Tier 1 checkpoint; every checkpoint in the lab is flagged. The committed `step9_repair.json` shows the last repair checkpoint flagged for IFEval only: its refusal change, 0.50 to 0.40, comes out as -9.999999999999998 points, which the comparison then in the code missed. The comparison now allows for that rounding (a test checks exactly this case, in Tier 0's rule too); the file's flags were written before the fix, and its evaluations cannot be regenerated because the machine is gone.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs (90 tests, about 8 seconds on an M5 Pro). For Tier 0 they check the handbook (sizes, no test question in training, the answer matcher), BM25 (it finds 97% or more at rank 1 on the held-out questions), the refusal and trivia scorers, the training command and checkpoint linking, and that every starter module imports. They need no network. The scores in `results/` come from the model runs and are not re-checked by tests.

For Tier 1, `tests/test_tier1.py` runs on the CPU with the tiny random model. It turns step 6's check into asserts (every teacher prompt ends with the student's prompt tokens, only the teacher's prompt holds the answer, no held-out question is in any training prompt, every held-out fact is in some teacher context), and checks that the reverse KL is zero when student and teacher are the same and matches its definition otherwise, that its gradient reaches only the student, that self-distillation's loss is zero when the teacher sees what the student sees, that KL from the base model is zero for the base model, that padding changes neither the answer log-probabilities nor greedy replies, that a run stopped in the middle and restarted ends with the same weights as one that never stopped, that LoRA checkpoints chain and merge, that the chunked reverse KL gives the same value and gradients as the plain one, that a frozen teacher does not move while the student trains, that degenerate replies and a collapse are detected (including in the first GPU run's kind of log) and stop the run, the skills' scorers, backward transfer, the curve fit, and steps 6 to 9 end to end in `--smoke` mode. They do not check the GPU results. `tests/test_results.py` checks the committed result files themselves: no home folder, user name or machine name in any result file or log, and that steps 6, 7 and 9 ran on an NVIDIA GPU at full size with the self-teacher collapse recorded.

## Results

Everything above comes from the files in `results/`, each with the date, hardware, OS, Python version and package versions: `step1_handbook.json`, `step2_suite_untouched.json`, `step3_retrieval.json`, `step4_full_lr1e-05.json`, `step4_lora_lr0.0001.json`, `step5_trade.json` and `step5_trade.png`. The training logs are in `results/step4_logs/`, with my home folder written as `~`. Trained weights are in `outputs/work/`, which git ignores. Tier 1's files, from the rented L4: `step6_selfdistill.json`, `step6_trade.png`, `step7_sequence.json`, `step7_sequence.png`, `step8_forgetting_law.json`, `step8_forgetting_law.png` and `step9_repair.json`, with the machine time and cost in `gpu_runs.json`. Each records the commit it ran from. Tier 1's weights stayed on the rented machine, which is deleted.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 35
- MLX: https://github.com/ml-explore/mlx
- mlx-lm: https://github.com/ml-explore/mlx-lm
- IFEval: https://huggingface.co/datasets/google/IFEval
- Qwen3-0.6B: https://huggingface.co/Qwen/Qwen3-0.6B
- TriviaQA: https://huggingface.co/datasets/mandarjoshi/trivia_qa
- NaturalQuestions: https://huggingface.co/datasets/google-research-datasets/natural_questions
- RL's Razor: https://arxiv.org/abs/2509.04259
