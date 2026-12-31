# Lab 19 · Teach a model new things without breaking it

Course chapter 35, "Continual learning", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `continual`.

This lab teaches a small model facts about a fictional company through retrieval, full fine-tuning and LoRA, and plots how much each route learns against how much it forgets on a fixed suite. On a rented GPU it adds self-distillation, trains three skills in sequence, tests whether KL divergence from the base model predicts forgetting, and tries to repair a damaged checkpoint.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Tier 0 steps 1 to 5 are written and were run on my M1 Pro (16 GB) on 27 December 2026. Tier 1 (steps 6 to 9) is written and has not been run: it needs an NVIDIA GPU, and the only thing I have run is its tiny CPU version (`--smoke`), whose numbers mean nothing. Tier 2 is not written. Both wait in [gpu/BACKLOG.md](../../gpu/BACKLOG.md).

The short version: retrieval answers every held-out question correctly, and the two weight-update runs I tried learn almost nothing from the handbook while breaking the model on everything else. I did not tune either run. The results section says what that does and does not show.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A Mac with 16 GB or more. | $0, about 10 hours |
| Tier 1 | One rented H100 for about 15 hours. I wrote it for one NVIDIA L4 (24 GB); see the Tier 1 section. | about 15 GPU-hours, $30–60 |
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

The course asks for one H100 for about 15 hours. I kept Tier 0's model, Qwen3-0.6B, so that Tier 1's numbers can be read next to Tier 0's, and wrote the code for one NVIDIA L4 (24 GB), the cheapest GPU on Google Cloud ($0.51 an hour on spot, $0.85 on demand, see [gpu/README.md](../../gpu/README.md)). Training keeps float32 weights and runs the matrix products in bfloat16; for Qwen3-0.6B the weights, gradients and AdamW state take about 10 GB, by arithmetic. My estimate for the whole tier is about 3 hours on an L4, most of it sampling replies with plain `transformers` generation; that is a guess from the model size, not a timing, and it could be twice that. A larger model (Qwen3-1.7B) would make the comparisons stronger, but full fine-tuning it needs about 20 GB for weights and optimizer state alone, so it would need an A100 40 GB. Switching is a change of `MODEL` and `MODEL_REVISION` in `solution/torchio.py`; I have not tried it.

How I would run it, with `gpu/gcp.sh` ([gpu/README.md](../../gpu/README.md) explains each command):

```bash
gpu/gcp.sh create lab19 g2-standard-8 us-central1-a   # one L4
gpu/gcp.sh setup lab19
gpu/gcp.sh run lab19 19-continual tier1               # steps 6, 7, 9, then 8
gpu/gcp.sh log lab19 19-continual                     # how it is going
gpu/gcp.sh fetch lab19 19-continual
gpu/gcp.sh delete lab19
```

`./run.sh tier1` runs steps 6, 7 and 9 and then step 8, one after another. Each step can also be run alone, in that order. Step 8 only reads result files, so it also runs on a laptop after `fetch`.

Every training run saves its state every 15 minutes and at each checkpoint, and every evaluation is cached next to its checkpoint, so running a step again after it stopped continues where it was and redoes nothing that finished. This helps only if the machine's disk survives. `gpu/gcp.sh` makes spot machines that delete themselves, disk included, when Google takes them back, so after that everything starts again from the beginning on a new machine. For a tier this short I would rather pay the on-demand price than lose a run.

All four steps also run on a laptop CPU with `--smoke` (for example `./run.sh step6 --smoke`): a two-layer Qwen3 with random weights, a byte-level tokenizer, a handful of examples and no IFEval, in the lab's main environment, writing to `outputs/smoke/`. It runs the same code as the real steps except the downloads, in a few seconds, and its numbers mean nothing. The tests run it too.

Outputs: result files go to `results/`, and weights to `outputs/work-tier1/`, which git ignores. Full fine-tuning saves float32 weights at every checkpoint (2.4 GB each), so the tier writes about 50 GB there by my count; `gcp.sh` gives the machine a 200 GB disk.

#### Step 6 · Implement self-distillation

Status: not run yet in its current form. A first run on 31 December 2026 on one L4 finished, and its self-distillation run collapsed (see below); I changed the teacher, and that run has to be repeated. Needs: one NVIDIA GPU (written for an L4, 24 GB), and the network for the model, TriviaQA, IFEval and nltk data. Run: `./run.sh step6`

Check: The teacher sees the handbook section in context and the student does not; both are the same weights. Check the teacher answers the questions correctly before you distil from it.

The teacher is Qwen3-0.6B with the handbook section about the question's subject (one sentence per fact about that person, team, product or office) in a system message; the student is the same model with only the question. The teacher is a frozen copy of the untouched model, so teacher and student start as the same weights and only the student changes. A self-distillation step samples a reply from the student at temperature 1, scores every token of it with both, and minimises the reverse KL, KL(student || teacher), computed exactly over the whole vocabulary at each reply token and averaged over tokens (`distill.sd_loss`). There is no gradient through the sampling itself. The logits are computed eight reply positions at a time and recomputed in the backward pass, because the whole reply's float32 logits over Qwen3's 151,936-token vocabulary take more than a gigabyte per model; the value is the same as computing them all at once (a test checks this).

What happened in the first run: there the teacher was the student's current weights (the same model object, run without gradients), which is the most literal reading of "both are the same weights". Within about 100 of the 570 steps the student learned to repeat one fragment until the 96-token limit, for every prompt ("auptauptaupt..." in the saved replies), and because the teacher was the same weights it did the same whatever its context said. The loss fell to zero, nothing was learned, and the forgetting suite was wrecked. A frozen teacher cannot follow the student there. That run is kept as `sd-full@self`, and the code now watches for this: every training log entry records the mean reply length and the share of degenerate replies (ran to the limit, mostly repeating), and a self-distillation run whose replies are 90% or more degenerate while its loss is under 0.01 for three log entries in a row stops there, with a checkpoint, and is marked collapsed in the result file.

The code checks the brief's check in two ways before it trains. First, every teacher prompt must end with exactly the student's prompt tokens, which is true because Qwen3's chat format puts the system message in front; the step stops if any prompt fails. Second, it scores the untouched model with the section in context on the 200 held-out questions and stops if fewer than 80% are right (`--min-teacher`). In Tier 0 the model got 99.5% of them with only the right sentence in front of it (step 3, with MLX), so I expect this to pass, but I have not run it in PyTorch.

Four runs train on the same 910 prompts for the same number of steps (10 passes, batch 16), with checkpoints after 1, 2, 4, 6 and 10 passes:

| Run | What trains | Loss | Learning rate |
|---|---|---|---|
| `sft-full` | every weight | cross-entropy on the reference answer | 1e-5 |
| `sft-lora` | LoRA adapters, rank 32, alpha 64, on every attention and MLP matrix | cross-entropy on the reference answer | 1e-4 |
| `sd-full` | every weight | reverse KL to the frozen teacher, on the student's own samples | 1e-5 |
| `sd-full@self` | every weight | the same, with the student's current weights as teacher (the first run's setting, which collapsed) | 1e-5 |

The prompts are the 400 training questions and three open prompts for each of the handbook's 170 sections, such as "What do you know about the Draimor team?". The open prompts are how self-distillation can teach a held-out fact: they name a subject without asking about any one fact, so no held-out question is asked in any wording (the step checks this). The reference answer for supervised fine-tuning is the one-sentence answer for a training question, and the section's sentences for an open prompt. This differs from Tier 0, where the model saw held-out facts only as plain statements.

Every checkpoint is scored on the 200 held-out questions with no context, on the forgetting suite of step 2 (re-scored for the untouched model in PyTorch, since generation differs from MLX), and on KL from the untouched model (see step 8). "Matched learning" in `step6_selfdistill.json` compares self-distillation with each SFT run at the same held-out accuracy, by linear interpolation between the SFT run's checkpoints. `step6_trade.png` is the learning-against-forgetting plot with retrieval (Tier 0's step 3 result), full fine-tuning, LoRA and self-distillation on it.

Not done: the learning rates and the 10 passes are guesses, with one seed. A slowly moving average of the student's weights is another teacher I did not try. A frozen teacher can still fail in other ways; the logs show it if replies degenerate. If SFT does not reach the held-out accuracy that self-distillation reaches (or the other way round), the matched comparison has no value at those points and says so.

#### Step 7 · Learn skills in sequence

Status: not run yet in its current form. The first run on 31 December 2026 finished; its supervised runs stand, and its self-distillation method collapsed (see below) and has to be repeated with the frozen teacher. Needs: one NVIDIA GPU (written for an L4, 24 GB). Run: `./run.sh step7`

Check: Re-score every earlier task after every stage, not only at the end, so you can see when forgetting happens.

The three skills are generated and scored by code (`solution/skills.py`), 300 training and 100 test messages each:

1. `json`: turn a request ("Book a room in the Draimor office for 6 people on 2027-03-14 at 15:00.") into one JSON tool call and nothing else. Right only if the whole reply parses and equals the gold call, value types included.
2. `classify`: route a support ticket to billing, technical, people, legal or security, with the one word alone.
3. `style`: answer a small arithmetic question in a house style: begin with "In short:", end with the line "Kind regards, the Docs team.", fewer than 40 words, no exclamation mark. Scored on the style; whether the number is right is reported too.

Each method (`sft-full`, `sft-lora` and `sd-full`, with the learning rates of step 6) starts from the untouched model and trains on the three skills in that order, 4 passes over each skill's 300 messages, each stage starting from the end of the one before. LoRA gets a fresh adapter for each stage, merged into the weights at the end of it. For self-distillation the teacher is a frozen copy of the stage's starting weights, and its system message holds the skill's rules and the correct reply to that very message; the step scores the untouched model that way on each skill's test messages, and each stage's frozen teacher on that stage's skill, before training. In the first run, with the student's own weights as teacher, the first stage collapsed to repeated fragments within about 30 steps and the later stages started from there with a loss of zero from their first step; that method is kept as `sd-full@self`. After every stage, all three skills (including skills not trained yet, so the table also shows where each started), the forgetting suite and KL are measured. `step7_sequence.json` holds the score table and the backward transfer of each method (a skill's score after the last stage minus its score right after its own stage; negative is forgetting), and `step7_sequence.png` plots it.

Not done: one order of skills, one seed, and 4 passes per stage is a guess. The skills are synthetic and easy to score, which is why I chose them; a real tool-call format or writing style would be harder.

#### Step 8 · Test the forgetting law

Status: not run yet. Needs: the results of steps 6 and 7 (and 9, if it ran); runs on a laptop CPU in seconds. Run: `./run.sh step8`

Every checkpoint of step 6, every stage of step 7 and every repair checkpoint of step 9 is one point. Its KL from the untouched model is measured the same way for all of them, so the points share one axis: on the same 400 prompts (100 handbook training questions and 100 training messages of each skill), replies are sampled from the tuned model, and at every reply token the two models' distributions are compared over the whole vocabulary. RL's Razor ([arXiv 2509.04259](https://arxiv.org/abs/2509.04259)) states its law with KL(base || tuned), measured on the new task. My fixed prompt mix is a compromise between that and step 5's check that every point uses the same prompts. The step records both directions and fits both.

The forgetting measures are the rise in TriviaQA answer loss and the fall in IFEval accuracy. For each, the step fits forgetting = a × KL + b × KL² (no forgetting at zero KL) once to all points and once per method, and reports R² for each. If one curve explains every method, the pooled R² should be close to the per-method ones. RL's Razor reports a quadratic fit with R² 0.96 on its toy task and 0.71 on its language-model runs; those are the paper's numbers, not mine. The one-sentence verdict waits for the run. `step8_forgetting_law.png` is the scatter with the pooled curve.

#### Step 9 · Repair damage

Status: not run yet. The first run stopped in its first steps with the GPU out of memory: the full-vocabulary reverse KL held several float32 tensors of a gigabyte each, next to the untouched teacher model. The KL is now computed a few positions at a time (see step 6), and `--batch 8` halves the rest if it still does not fit. Needs: step 6's checkpoints on the same machine, and one NVIDIA GPU (written for an L4, 24 GB). Run: `./run.sh step9`

Check: Measure instruction following and the new facts both before and after the repair.

The step picks the `sft-full` checkpoint of step 6 with the lowest IFEval score (`--checkpoint sft-full:570` picks one by hand) and runs on-policy distillation from the untouched model: the same loss as step 6, with the untouched Qwen3-0.6B as the teacher and the same prompt for both. The prompts are 1,000 instructions from [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (CC BY-SA 3.0) that need no context, with any suite prompt left out; it trains for 2 passes at learning rate 1e-5 and scores IFEval, refusals, TriviaQA and the 200 held-out handbook questions before the repair and at three checkpoints during it (`step9_repair.json`).

Not done: one learning rate, one length, one seed. The prompts contain no harmful requests, so refusals can only come back as a side effect.

### Tier 2 · Stretch

#### Step 10 · Sparse memory updates

Status: not run yet. Needs: not stated. Run: `./run.sh step10`

#### Step 11 · An online loop

Status: not run yet. Needs: not stated. Run: `./run.sh step11`

#### Step 12 · Test-time memory

Status: not run yet. Needs: not stated. Run: `./run.sh step12`

## Lab checks

The course's success criteria for the whole lab, and where this lab stands.

- [ ] A learning-versus-forgetting plot with retrieval, full fine-tuning, LoRA and self-distillation on it. Tier 0's plot has retrieval, full fine-tuning and LoRA. Step 6 draws all four, and has not run.
- [ ] A KL-versus-forgetting scatter and a one-sentence verdict on the forgetting law. The KL against TriviaQA-loss panel is in Tier 0's plot; I give no verdict, because those runs learned too little to test it. Step 8 makes the scatter for every Tier 1 run, and has not run.
- [ ] A backward-transfer table for the three-skill sequence. Step 7 makes it, and has not run.
- [x] Refusal-rate and instruction-following checks before and after every update, with any regressions flagged. Step 5 does this for every checkpoint and flags all six.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs (88 tests, about 7 seconds on an M5 Pro). For Tier 0 they check the handbook (sizes, no test question in training, the answer matcher), BM25 (it finds 97% or more at rank 1 on the held-out questions), the refusal and trivia scorers, the training command and checkpoint linking, and that every starter module imports. They need no network. The scores in `results/` come from the model runs and are not re-checked by tests.

For Tier 1, `tests/test_tier1.py` runs on the CPU with the tiny random model. It turns step 6's check into asserts (every teacher prompt ends with the student's prompt tokens, only the teacher's prompt holds the answer, no held-out question is in any training prompt, every held-out fact is in some teacher context), and checks that the reverse KL is zero when student and teacher are the same and matches its definition otherwise, that its gradient reaches only the student, that self-distillation's loss is zero when the teacher sees what the student sees, that KL from the base model is zero for the base model, that padding changes neither the answer log-probabilities nor greedy replies, that a run stopped in the middle and restarted ends with the same weights as one that never stopped, that LoRA checkpoints chain and merge, that the chunked reverse KL gives the same value and gradients as the plain one, that a frozen teacher does not move while the student trains, that degenerate replies and a collapse are detected (including in the first GPU run's kind of log) and stop the run, the skills' scorers, backward transfer, the curve fit, and steps 6 to 9 end to end in `--smoke` mode. They do not show that any of it works at full size on a GPU.

## Results

Everything above comes from the files in `results/`, each with the date, hardware, OS, Python version and package versions: `step1_handbook.json`, `step2_suite_untouched.json`, `step3_retrieval.json`, `step4_full_lr1e-05.json`, `step4_lora_lr0.0001.json`, `step5_trade.json` and `step5_trade.png`. The training logs are in `results/step4_logs/`. Trained weights are in `outputs/work/`, which git ignores. Tier 1 will add `step6_selfdistill.json`, `step6_trade.png`, `step7_sequence.json`, `step7_sequence.png`, `step8_forgetting_law.json`, `step8_forgetting_law.png` and `step9_repair.json` when it runs; none of them exists yet.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 35
- MLX: https://github.com/ml-explore/mlx
- mlx-lm: https://github.com/ml-explore/mlx-lm
- IFEval: https://huggingface.co/datasets/google/IFEval
- Qwen3-0.6B: https://huggingface.co/Qwen/Qwen3-0.6B
- TriviaQA: https://huggingface.co/datasets/mandarjoshi/trivia_qa
- NaturalQuestions: https://huggingface.co/datasets/google-research-datasets/natural_questions
- RL's Razor: https://arxiv.org/abs/2509.04259
