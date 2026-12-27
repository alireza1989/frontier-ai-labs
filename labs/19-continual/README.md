# Lab 19 · Teach a model new things without breaking it

Course chapter 35, "Continual learning", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `continual`.

This lab teaches a small model facts about a fictional company through retrieval, full fine-tuning and LoRA, and plots how much each route learns against how much it forgets on a fixed suite. On a rented H100 it adds self-distillation, trains skills in sequence, and tests whether KL divergence from the base model predicts forgetting.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Tier 0 steps 1 to 5 are written and were run on my M1 Pro (16 GB) on 27 December 2026. Tier 1 and Tier 2 need a GPU and are not written; they wait in [gpu/BACKLOG.md](../../gpu/BACKLOG.md).

The short version: retrieval answers every held-out question correctly, and the two weight-update runs I tried learn almost nothing from the handbook while breaking the model on everything else. I did not tune either run. The results section says what that does and does not show.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A Mac with 16 GB or more. | $0, about 10 hours |
| Tier 1 | One rented H100 for about 15 hours. | about 15 GPU-hours, $30–60 |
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

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. Their setup is not written.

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

### Tier 1 · One rented H100

#### Step 6 · Implement self-distillation

Status: not run yet. Needs: one H100. Run: `./run.sh step6`

Check: The teacher sees the handbook section in context and the student does not; both are the same weights. Check the teacher answers the questions correctly before you distil from it.

#### Step 7 · Learn skills in sequence

Status: not run yet. Needs: one H100. Run: `./run.sh step7`

Check: Re-score every earlier task after every stage, not only at the end, so you can see when forgetting happens.

#### Step 8 · Test the forgetting law

Status: not run yet. Needs: one H100. Run: `./run.sh step8`

#### Step 9 · Repair damage

Status: not run yet. Needs: one H100. Run: `./run.sh step9`

Check: Measure instruction following and the new facts both before and after the repair.

### Tier 2 · Stretch

#### Step 10 · Sparse memory updates

Status: not run yet. Needs: not stated. Run: `./run.sh step10`

#### Step 11 · An online loop

Status: not run yet. Needs: not stated. Run: `./run.sh step11`

#### Step 12 · Test-time memory

Status: not run yet. Needs: not stated. Run: `./run.sh step12`

## Lab checks

The course's success criteria for the whole lab, and where this lab stands.

- [ ] A learning-versus-forgetting plot with retrieval, full fine-tuning, LoRA and self-distillation on it. The plot has retrieval, full fine-tuning and LoRA; self-distillation is Tier 1.
- [ ] A KL-versus-forgetting scatter and a one-sentence verdict on the forgetting law. The KL against TriviaQA-loss panel is in the plot; I give no verdict, because the runs learned too little to test it, and step 8 is Tier 1.
- [ ] A backward-transfer table for the three-skill sequence. Tier 1.
- [x] Refusal-rate and instruction-following checks before and after every update, with any regressions flagged. Step 5 does this for every checkpoint and flags all six.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs (36 tests, under 5 seconds). They check the handbook (sizes, no test question in training, the answer matcher), BM25 (it finds 97% or more at rank 1 on the held-out questions), the refusal and trivia scorers, the training command and checkpoint linking, and that every starter module imports. They need no model and no network. The scores in `results/` come from the model runs and are not re-checked by tests.

## Results

Everything above comes from the files in `results/`, each with the date, hardware, OS, Python version and package versions: `step1_handbook.json`, `step2_suite_untouched.json`, `step3_retrieval.json`, `step4_full_lr1e-05.json`, `step4_lora_lr0.0001.json`, `step5_trade.json` and `step5_trade.png`. The training logs are in `results/step4_logs/`. Trained weights are in `outputs/work/`, which git ignores.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 35
- MLX: https://github.com/ml-explore/mlx
- mlx-lm: https://github.com/ml-explore/mlx-lm
- IFEval: https://huggingface.co/datasets/google/IFEval
- Qwen3-0.6B: https://huggingface.co/Qwen/Qwen3-0.6B
- TriviaQA: https://huggingface.co/datasets/mandarjoshi/trivia_qa
- NaturalQuestions: https://huggingface.co/datasets/google-research-datasets/natural_questions
- RL's Razor: https://arxiv.org/abs/2509.04259
