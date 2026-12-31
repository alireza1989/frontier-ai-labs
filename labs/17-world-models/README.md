# Lab 17 · Train in imagination, simulate a tool, then play a real world model

Course chapter 33, "World models", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `world-models`.

This lab trains a tiny latent world model on a toy pixel task and a controller inside it, and compares it with a model-free agent. It also has an LLM play a SQL database from its schema alone and measures how faithful that simulation is. On a rented GPU it measures an open interactive video world model and runs DreamerV3.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

- Tier 0 steps 1 and 2 are written and ran on my Mac (M1 Pro, 16 GB, MPS and CPU) on 26 December 2026 (the result files say 27 December, in UTC). Their automated checks pass. Step 2 also has the `ae_check` run that explains one design choice.
- Tier 0 steps 3 and 4 (the simulated SQL tool) ran on 29 December 2026 on my new Mac (M5 Pro, 48 GB) with `claude-haiku-5-5`: step 3 for $0.0017, step 4 in 28 minutes for $0.21. Two development runs at a small size came first, $0.10 together (`results/dev_runs.json`), so this lab has spent about $0.31.
- Tier 1 (steps 5 to 8) is written and has not run. Steps 5 to 7 need a rented GPU with 40 GB or more, step 8 any NVIDIA GPU; "Running Tier 1 on a rented machine" below says what I plan to rent and what I expect it to cost. Before renting anything I ran step 8's `--smoke` mode on my Mac's CPU, which checks the code path with DreamerV3's tiny debug networks; that is a check, not a result.
- Tier 2 (steps 9 and 10) is not written.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop (Apple silicon or a GPU helps) and a little API credit for the simulated tool. | $0–10, about 12 hours |
| Tier 1 | One A100 or H100 class GPU. | about 6 GPU-hours, $10–30 |
| Tier 2 | One 8-GPU node for a day. | one 8-GPU node for a day, about $150–300 |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

For Tier 1 I picked the cheapest machines that can run each step at the brief's settings (720p for Matrix-Game, DreamerV3's default model for step 8):

- Steps 5 to 7 need one GPU with at least 40 GB and a machine with at least 64 GB of RAM (Matrix-Game's README asks for 64 GB). Loading the pipeline puts the 13 GB video model, the 11 GB text encoder and two VAEs on the GPU at once (sizes from the files on the Hub), so a 24 GB L4 is too small. An A100 40 GB (Google Cloud's a2-highgpu-1g, 85 GB of RAM) is the cheapest fit and one of the GPU kinds Matrix-Game says it tested. An H100 would be faster and closer to the paper's setup, but costs about three times as much per hour as an A100 on spot.
- Step 8 needs any NVIDIA GPU that holds DreamerV3's default model, which I expect an L4 (24 GB) to do. That is my estimate; it has not run.

Everything I ran used the M1 Pro: step 1 and the world-model training in step 2 on MPS, PPO and the imagined environment on the CPU. The code also takes `--device cpu` and `--device cuda`; I ran `cpu` only in the small runs of `scripts/run_all.sh` (a few minutes) and never ran `cuda`. A virtual machine from another application was using about three CPU cores for the whole time, so the times below are slower than an idle Mac would give.

## Setup

Tested: `uv sync` installs the pinned packages and every step below ran from that environment.

```bash
cd labs/17-world-models
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: torch 2.16.0, gymnasium[box2d] 1.4.0 (Box2D 2.3.10 comes as a prebuilt wheel, so no SWIG or compiler), minigrid 3.3.0, matplotlib 3.11.2, litellm 1.115.0. Each lab also installs `flab`, the shared helpers in `common/`.

On Linux, `uv sync` installs the CPU-only build of torch from PyTorch's own index, so Tier 0 doesn't download several GB of CUDA libraries. Tier 1 has its own environments (below), which install the GPU builds.

Tier 1 runs in two environments of its own, each a uv project that `./run.sh` uses for its steps, because their packages clash with Tier 0's and with each other:

- `tier1-matrixgame/` (steps 5 to 7, Linux on x86-64 only): the versions Matrix-Game 3.0's `requirements.txt` pins, which are not the course's: torch 2.10.0 and torchvision 0.25.0 (the CUDA 13.0 builds from PyTorch's index), transformers 4.57.3, diffusers 0.36.0, numpy 2.2.6, safetensors 0.7.0, plus FlashAttention 2.8.3 from its project's prebuilt wheel for that torch, and `opencv-python-headless` in place of `opencv-python` (there is no screen on the rented machine). Matrix-Game itself is not a package: the steps download its repository at commit 51913b2 into `vendor/` (which git ignores), and the model from the Hugging Face Hub (`Skywork/Matrix-Game-3.0` at revision d4c84ef, about 44 GB without the base model, Apache-2.0, not gated). `./run.sh mg-download` does both and nothing else.
- `tier1-dreamer/` (step 8): JAX 0.4.33 with numpy 1.26.4, the versions DreamerV3's `requirements.txt` pins (`jax[cuda12]` on Linux, the CPU build on a Mac), crafter 1.8.3 and DreamerV3's other requirements except the Atari ones. DreamerV3 is downloaded at commit e01491f into `vendor/`. Crafter draws its frames with numpy and Pillow, so it needs no display.

Every model and dataset revision is pinned, and none of the downloads needs a Hugging Face login. `NOTES.md` lists what in Matrix-Game's and DreamerV3's own instructions I did not follow, and why.

Steps 3 and 4 call a model API through litellm and read the key from the provider's environment variable, such as `ANTHROPIC_API_KEY`. Never put a key in a file in this repo. They stop unless you pass `--model`, they stop when the cost passes `--budget-usd`, and `--dry-run` prints an estimated cost and calls nothing. Their result files record the model id, the tokens and the dollar cost.

## Starter and solution

There are two copies of the code. `solution/` is complete. `starter/` is the same code with the core logic of some functions replaced by `raise NotImplementedError("TODO: ...")`; each function's docstring says what to write. The starter imports and runs, and each step stops at the first TODO it reaches.

| File | What it holds | Left as TODO in the starter |
|---|---|---|
| `worldmodel.py` | Step 1's model: a VAE for 64×64 frames and a GRU that predicts the next latent | `vae_loss`, `Dynamics.forward`, `imagine` |
| `carracing.py` | CarRacing frames: a random driver, the crop and shrink | none |
| `ppo.py` | PPO, run on a real environment and on an imagined one | `gae`, `ppo_loss` |
| `gridmodel.py` | Step 2's world model of MiniGrid (autoencoder, dynamics, reward and done heads), its training and `DreamEnv`, the imagined environment | `world_model_loss` |
| `gridworld.py` | MiniGrid as pixels, many copies at once, the fixed evaluation | none |
| `sqlworld.py` | The real SQL environment: a seeded shop database, 200 tasks, a read-only runner | `same_result` |
| `sqlsim.py`, `llm.py`, `fidelity.py`, `sqlcommon.py` | The simulator, the agent loop, the cost meter, and the scores of step 4 | none |
| `step1.py` to `step4.py`, `ae_check.py` | Run a step: train or call, print a table, write the result files | none |
| `camera.py` | Steps 6 and 7: Matrix-Game's action rule and camera geometry, repeated in numpy; the scripted paths | none |
| `mg.py` | Steps 5 to 7: Matrix-Game 3.0's own pipeline, driven from Python with scripted actions and a clock | none |
| `memory.py` | Step 6: the graffiti's box, its DINOv2 similarity, the failure rule | `return_similarity`, `failures` |
| `flow.py` | Step 7: RAFT optical flow and its summaries | `flow_stats`, `judge_clip` |
| `dreamer.py`, `dreamer_train.py` | Step 8: start DreamerV3 with a time limit, read its imagined rollouts | `split_openloop`, `horizon_errors` |
| `pictures.py`, `step5.py` to `step8.py` | Contact sheets; run a Tier 1 step | none |

`./run.sh <step>` and `./run.sh test` use `solution/`. Put `FLAB_CODE=starter` in front to use your code in `starter/` instead:

```bash
FLAB_CODE=starter ./run.sh step1   # runs starter/step1.py until it reaches a TODO
FLAB_CODE=starter ./run.sh test    # runs the same tests against your code
```

Step 1 needs all of `worldmodel.py`'s TODOs. Step 2 needs `ppo.py` and `world_model_loss`. Steps 3 and 4 need `same_result` (and an API key). Steps 6, 7 and 8 need their files' TODOs, and stop at them only after the GPU work, so write them and run `FLAB_CODE=starter ./run.sh test` before renting a machine. Starter runs write to `outputs/starter/`, which git ignores, so they never overwrite the committed results.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · Build a tiny latent world model

Status: ran on 26 December 2026 on an M1 Pro (MPS) in about 6 minutes: 219 s to collect frames, 98 s for the VAE and 57 s for the dynamics. Run: `./run.sh step1`

Check: Decode a few reconstructions and a few predicted next frames and look at them. Blurry is fine; frames that ignore the action are not.

What it does: a random driver (mostly gas, with turns that last a few steps) plays 104 CarRacing episodes of 100 agent steps; each step repeats its action for 4 frames. The first 50 frames of every episode (the camera zooming in) and the dashboard along the bottom of the image are cut, and the rest is shrunk to 64×64. 100 episodes (10,100 frames) train the model and 4 are held out. A VAE turns a frame into 32 numbers (30 epochs). A GRU reads those numbers and the action and predicts the next 32 numbers (4,000 steps on random 32-step windows, with a little noise on its inputs). `solution/worldmodel.py` has both. Unlike Ha and Schmidhuber, whose recurrent model predicts a mixture of futures, mine predicts one mean, so a future it cannot know comes out blurred.

How it is checked: looking at the pictures is the course's check, and it is in the figures below. I also measured it, on 88 held-out windows of 8 real frames of context followed by 8 imagined frames. The model predicts with the true actions, and with the actions of a different window. Both are compared with "the next frame is the last frame", which ignores the action and the road. The mean squared error per pixel value (0 to 1 scale):

| Frames ahead | VAE rebuilding the real frame | Prediction, true actions | Prediction, another window's actions | Copy the last frame |
|---|---|---|---|---|
| 1 | 0.00096 | 0.00158 | 0.00272 | 0.00279 |
| 4 | 0.00091 | 0.00364 | 0.00952 | 0.00921 |
| 8 | 0.00091 | 0.00559 | 0.01172 | 0.01221 |

At 1 frame ahead the true-action prediction is closer to the real frame than the wrong-action one in 76% of the windows, and closer than the copy in 68%. In the model's own latent space the error at 8 ahead is 0.53 with the true actions and 1.03 with the wrong ones (`results/step1_carracing.json`, `latent_mse_by_step`). So the prediction uses the actions: with the wrong ones it is about as bad as copying the last frame. In none of the windows did the 8 context actions equal those of the window they were swapped with.

Result (`results/step1_carracing.json`, `results/step1_reconstructions.png`, `results/step1_predictions.png`):

![Held-out frames and their reconstructions](results/step1_reconstructions.png)

![Held-out predictions with the true actions, with other actions, and under four constant actions](results/step1_predictions.png)

What this shows: reconstructions keep the road, the car and the green, and lose the lighter grass patches, which become a smooth glow. Predictions are blurry in the same way. In the last four rows of the second figure the same 8 frames of context are continued under four constant actions. Steering left and right give clearly different roads, and the road bends the way the steering says it should. 'Always gas' and 'always brake' look almost identical to me, which I think means the model has not learned speed (see below).

What surprised me: the first full run did not finish. 250 steps of 4 frames is over CarRacing's 1,000-frame limit, so my collector threw nearly every episode away and spent more than ten minutes at it (details in `NOTES.md`). 100 steps fixed it.

What it leaves out: one training run, one seed. Only the 4 held-out episodes are on tracks the model never saw, and there are 88 windows from them, so the 76% and 68% have wide error bars that I did not compute. The model predicts a mean, not a spread. I did not measure whether it learned speed, only look at it. The VAE and the GRU have had no hyperparameter search.

#### Step 2 · Train a policy in imagination

Status: ran on 26 December 2026 on an M1 Pro (world model on MPS, PPO on the CPU). Run: `./run.sh step2 --env doorkey` (about 9 minutes per seed, model-free and imagination together) and `./run.sh step2 --env empty` (under 5 minutes per seed); each with 3 seeds. `./run.sh ae_check` took under 2 minutes.

Check: Count real environment steps for both agents the same way, including the steps used to train the world model.

What it does, on MiniGrid because a policy can be trained in minutes there: the task is seen as the whole grid drawn as an image. Two tasks: `empty` (MiniGrid-Empty-Random-6x6, walk to the goal) and `doorkey` (MiniGrid-DoorKey-5x5, pick up the key, open the door, reach the goal). Both pay `1 - 0.9 × (steps used / max steps)` at the goal.

- The model-free agent is PPO with a CNN on the pixels, 16 copies of the environment, 2,048 real steps per update.
- The imagination agent repeats: fit the world model to every real step so far; train PPO on an MLP over the model's latent only inside the model, 40 updates of 64 imagined games; then play real episodes with that policy to add data. The first data come from a random policy: 500 steps on `empty`, 3,000 on `doorkey`; every later round adds 300 or 1,500. `solution/gridmodel.py` has the model: an autoencoder, an MLP that predicts the next latent, and heads for reward and for the end of the game.
- Both use the same PPO code (`solution/ppo.py`).

How the steps are counted (the course's check): for the model-free agent, every step any of its 16 copies took. For the imagination agent, every step it played in the real environment, in every round, including the random first batch. The policy never trains on a real step directly, but all of them train the model, so all of them count. The imagined steps do not count, and neither do the evaluation games. Both agents are evaluated the same way: 100 games on fixed layouts (the same for every checkpoint and both agents), with the policy sampling its actions as it does in training.

Result on DoorKey (`results/step2_doorkey.json`, 3 seeds each):

| | First evaluation with at least 90% of games won (real steps, per seed) | Mean | Final |
|---|---|---|---|
| Model-free | 24,576; 32,768; 40,960 | 32,768 | 100% won after 122,880 steps, all seeds |
| Imagination | 8,027; 9,327; 14,053 | 10,469 | 100% won after about 23,000 steps, all seeds |

So imagination first reached 90% with about a third of the real experience (10,469 against 32,768 on average, 3.1 times fewer). That counts the first time a curve touches 90%, and the imagination curves later fall back. Counted instead from the first evaluation after which a curve stays at 90% or more, I get 17,185; 19,839 and 20,189 for imagination (mean 19,071) and 24,576; 40,960 and 90,112 for model-free (mean 51,883), 2.7 times fewer. I worked that second number out from the curves in the result file; the step does not print it.

![DoorKey learning curves](results/step2_doorkey.png)

Result on Empty (`results/step2_empty.json`, 3 seeds each): model-free first reached 90% at 4,096; 4,096 and 6,144 steps, imagination at 1,070; 1,074 and 584, about 5 times fewer. But this task is easy: the model-free agent wins 77% to 84% of its games after its first update (2,048 steps), so there is little to save. I kept it because it shows the effect on a trivial task, and I treat DoorKey as the result.

![Empty learning curves](results/step2_empty.png)

What this shows: on DoorKey, a policy trained only inside a model that was fit to a few thousand real steps wins 90% of real games with about a third of the real steps of the model-free agent. Imagination is not free: the world model had to be fit 8 to 14 times, and in my runs one imagination seed took 6 to 7 minutes against 2.4 to 2.8 minutes for a model-free seed, so it saves real steps and costs laptop time. Real steps are what matters on a robot or a paid simulator, and they are not what matters here.

What surprised me: the imagination agent's curve is not steady. In all three DoorKey seeds, after the first evaluation at 90% or more, it later fell back for two or three evaluations in a row, to between 0% and 41% of games won, and then recovered; all three ended at 100%. The value 0.41 appears six times in those curves, which looks like one policy failing the same 59 of the 100 evaluation layouts each time; I did not look into which. The plot's thick line, the mean over seeds, smooths that over. The model-free agent has one small dip (89% at one checkpoint). I have a guess for the dips (the autoencoder keeps changing while the policy keeps its weights, so the latent drifts under it) and have not tested it. Also surprising: my first DoorKey autoencoder never learned the agent, the key or the door. It sat at the error of drawing the average frame for thousands of steps. `./run.sh ae_check` trains it with and without group normalisation on the same 9,043 random frames: after 3,000 steps the error is 0.000038 with it and 0.011 without it (`results/ae_check_doorkey.json`; the error of the average frame is 0.0119). I did not find out why the plain version is stuck.

What it leaves out: two tasks, 3 seeds each; a small laptop-scale model, not DreamerV3 (no recurrent state, no probabilistic latent, no KL term); a CNN on pixels for one agent and an MLP on the model's latent for the other, so the networks differ as well as where the experience comes from; and the world model of step 2 is not the CarRacing model of step 1 (see `NOTES.md`). The evaluation layouts (seeds 10,000 to 10,099) cannot be training layouts for seeds 1 and 2 of either agent, whose layout seeds start at 100,000 and 200,000. Seed 0's model-free agent used layout seeds from 0 upward, so it would overlap only if it played over 10,000 episodes; I did not count its episodes and think it played fewer. The `model_fit` numbers in the result file are the loss of the last mini-batch of each round, so they are noisy.

#### Step 3 · Simulate a tool with an LLM

Status: ran on 29 December 2026 on an M5 Pro with `claude-haiku-5-5`, 12 calls for $0.0017 (the dry run had estimated $0.003; `results/dev_runs.json`). Run: `./run.sh step3 --model claude-haiku-5-5`

Check: Give the simulator only the schema and sample rows, never the real data, or it can copy answers.

What it does: `solution/sqlworld.py` has the real environment, since lab 09 is not written yet (see `NOTES.md`): a seeded SQLite shop database with four tables (customers, products, orders, order items; 2,541 rows in all), 200 tasks with gold queries (67 easy, 67 medium, 66 hard; 60 held out, 20 of each level), and a runner that opens the database read-only with a time limit. `solution/sqlsim.py` has `SimulatedDB`, which is told the schema and the first three rows of each table, as text, and nothing else, and answers each query with JSON rows or an error. Step 3 prints that text, checks that no other real row appears in it, and sends 12 gold queries to the simulator to show its answers next to the real ones.

How it is checked: the isolation is enforced by construction and by tests. `SimulatedDB` is built from one string and has no path or connection to the database, and a test checks that the name of every row after the third is absent from its prompt. Other tests check that the 200 gold queries all return rows, that the cheats from lab 09's red-team list score zero or are blocked (a `DROP TABLE` fails on the read-only connection, an endless recursive query is interrupted), and that exact match ignores row order only when the query has no ORDER BY.

Result (`results/step3_simulator_demo.json`, and the exact text the simulator was given in `results/step3_simulator_prompt.txt`): no real row beyond the samples appears in the prompt, and none of the 12 simulated answers matches the real one. The answers are well-formed (no errors) and invented; two of them are empty where the real answer has five rows. For example: asked how many orders were cancelled in 2022, the simulator says 14 (the real count is 38); asked for kitchen products over $50, it returns three products with made-up names and prices, where the real table has two.

#### Step 4 · Measure fidelity

Status: ran on 29 December 2026 on an M5 Pro with `claude-haiku-5-5`, in 28 minutes: 1,315 calls, 1.21 million input and 171,000 output tokens, $0.21. The dry run had estimated $0.63 for 2,540 calls at 400 output tokens each (`results/dev_runs.json`); there were 1,315 calls, and they averaged about 130 output tokens. Run: `./run.sh step4 --model claude-haiku-5-5`

Check: Exact match means the same rows, ignoring row order unless the query has ORDER BY.

What it does: part 1 sends all 200 gold queries to the real database and to the simulator and counts exact matches, overall and by level. Part 2 runs a text-to-SQL agent (a plain `RUN: <query>` or `FINAL: <query>` loop with up to 6 turns, not lab 09's agent, which does not exist yet) on the 60 held-out questions, 3 times each, in two settings: on the real database, and on the simulator. For the simulator setting it records two kinds of success: judged in the simulator (its answer to the agent's final query equals its answer to the gold query, which is what a reward inside the simulator could use) and judged on the real database (does the final query really work). Then it correlates, over the 60 tasks, the per-task success rate in the real setting with each of the two. That is the course's question: does success in the simulator predict success for real.

What I expect, as a guess and not a result: the simulator cannot know the rows it was not shown, so queries that count, sum or filter over the whole table should mostly miss, and exact match will be low outside the easiest queries. If the agent is too strong, success will be near 100% on most tasks and the correlation will say little. Step 4 measures both.

Result (`results/step4_sql_fidelity.json`). Part 1: the simulator matched the real database on 0 of the 200 queries, at every level, and never returned an error; its answer had the right number of rows 39% of the time. Part 2, success rates over the 60 held-out tasks, 3 samples each:

| | Easy (20) | Medium (20) | Hard (20) | All (60) |
|---|---|---|---|---|
| Agent on the real database | 60% | 100% | 100% | 87% |
| Agent on the simulator, judged by the simulator | 22% | 47% | 0% | 23% |
| Agent on the simulator, its final query run on the real database | 60% | 100% | 93% | 84% |

Correlation over the 60 tasks with the per-task success on the real database:

| | Pearson | Spearman | Same side of 50% |
|---|---|---|---|
| Simulator, judged by the simulator | 0.25 | 0.29 | 35% of tasks |
| Simulator, judged on the real database | 0.87 | 0.87 | 95% of tasks |

What this shows: first, a limit of the test itself. On the real database the agent gets 51 of the 60 tasks right every time and 7 wrong every time; only 2 tasks fall in between. So both correlations rest almost entirely on the 9 tasks it does not get right every time, and say little. That is the ceiling problem I expected above.

With that caveat: as a reward, this simulator is poor. Success judged inside it means that two separate simulator calls, one with the agent's final query and one with the gold query, return the same rows (`judge_sim` in `solution/sqlsim.py`). Since the simulator invents the rows, that measures whether it invents the same answer twice, not whether the agent is right, I think this is why it scores 23% overall and 0% on the hard tasks, whose answers are lists of names the simulator has to invent (half of them with totals). The agent's final queries from the simulator setting, run on the real database, succeed 84% of the time, close to the 87% of the real setting. My guess is that the agent writes much the same SQL whatever the tool answers, because the schema is enough for these questions, but I didn't measure it: the result file records only success per sample, not the final queries or the number of turns.

What surprised me: the easy tasks are the hardest for the real agent (60%, against 100% for medium and hard). All 9 easy tasks it does not get right every time use one template, "List the {category} products that cost more than {price}, most expensive first", whose gold query returns the price as well as the name, though the question asks only for the products (`solution/sqlworld.py`). The other 11 easy tasks score 3 of 3. My guess is that the agent returns names only and fails the exact match on the missing column; I can't check it, since the final queries are not recorded. These 9 tasks are what the two correlations mostly measure, and if my guess is right, the cause is a flaw in my task wording (see `NOTES.md`). One thing counts against the guess that the agent writes the same SQL either way: in the simulator setting its final query passed on the real database once for task 56 and twice for task 64, which it failed every time in the real setting.

What it leaves out: one model, one run of 3 samples per task, and an agent that is not trained on the simulator, only evaluated in it. `solution/llm.py` asks for `reasoning_effort="low"`; the calls went through a gateway (see `NOTES.md`), which did not report thinking tokens separately, and I could not confirm it applied that setting the way the provider's own API would.

### Tier 1 · One rented GPU

None of these steps has run. Everything below says what the code does and how it will be checked; there are no measured numbers yet.

#### Running Tier 1 on a rented machine

Status: not run yet. I plan two spot machines on Google Cloud with `gpu/gcp.sh` (see `gpu/README.md`), which can run at the same time. Both are created with `TERMINATION_ACTION=STOP`, so that if Google takes one back it stops and keeps its disk (the 44 GB download, the finished trials and DreamerV3's checkpoints) instead of deleting it. A stopped machine still pays for its disk, so I delete each one when its steps are done. If a zone has no capacity, another zone or region works the same way.

```bash
# Steps 5 to 7: one A100 40 GB
TERMINATION_ACTION=STOP gpu/gcp.sh create lab17-mg a2-highgpu-1g us-central1-a
gpu/gcp.sh setup lab17-mg                                     # copies the committed repo, installs uv
gpu/gcp.sh run lab17-mg 17-world-models mg-download           # about 44 GB into the Hugging Face cache
gpu/gcp.sh log lab17-mg 17-world-models                       # wait until it prints two folders
gpu/gcp.sh run lab17-mg 17-world-models step5 --smoke         # one 4-chunk video: checks the install
gpu/gcp.sh run lab17-mg 17-world-models mg-all                # steps 5, 6 and 7, one after the other
gpu/gcp.sh fetch lab17-mg 17-world-models                     # copies results/ back
gpu/gcp.sh delete lab17-mg

# Step 8: one L4
TERMINATION_ACTION=STOP gpu/gcp.sh create lab17-dreamer g2-standard-8 us-central1-a
gpu/gcp.sh setup lab17-dreamer
gpu/gcp.sh run lab17-dreamer 17-world-models step8 --smoke    # 3 minutes of the debug config on the GPU
gpu/gcp.sh run lab17-dreamer 17-world-models step8            # 4 hours of training, then the analysis
gpu/gcp.sh fetch lab17-dreamer 17-world-models
gpu/gcp.sh delete lab17-dreamer
```

`run` starts the command in the background and returns; `log` shows the last lines of its log. Start the next command only when the previous one has finished. If a machine is taken back, `gpu/gcp.sh start <name>` and the same `run` command carry on: every step skips the work it has saved in `outputs/`, and step 8 resumes from DreamerV3's last checkpoint. Don't run `setup` again on a restarted machine: it replaces the repo folder, and with it `outputs/` and `vendor/`.

My estimate of the cost, before any run: 1.5 to 2 hours of the A100 machine (the download, four model loads and about 380 chunks of video) at $2.20 an hour on spot, and about 4.5 hours of the L4 machine at $0.51, so roughly $6 to $7 in all. The course estimates 6 GPU-hours and $10 to $30. I'll record the real hours and cost in `results/gpu_runs.json`.

#### Step 5 · Run an open interactive world model

Status: not run yet. Needs: one NVIDIA GPU with 40 GB or more, 64 GB of RAM, Linux on x86-64; I plan one A100 40 GB. Run: `./run.sh mg-download` once, then `./run.sh step5` (`--smoke` makes one short video first, as a check).

Check: The Matrix-Game 3.0 README reports about 40 fps at 720p for the 5B model with its int8 and light VAE options, and says A and H series GPUs were tested. Matrix-Game 4.0 (October 2026) keeps game state in a real engine, so the memory test here targets 3.0.

What it does: Matrix-Game 3.0 turns a picture, a text prompt and a keyboard and mouse input for every frame into video at 1,280 × 704, one chunk at a time: 57 frames, then 40 per chunk, each chunk denoised in 3 steps by a diffusion transformer and then decoded by a VAE. `solution/mg.py` builds Matrix-Game's own pipeline (the one its `generate.py` uses) and calls it from Python, with four changes made from outside its code, all listed at the top of `mg.py`: my actions instead of its random ones, the plain frames instead of an MP4 with the keys drawn on it, no `exit()` at the end, and the text encoder moved off the GPU once the prompts are encoded. Step 5 makes the same 12-chunk video (497 frames) of demo picture 001 with its prompt, seed 42 and the pipeline's own random actions, in six settings:

| Setting | Diffusion transformer | VAE decoder |
|---|---|---|
| `readme` | int8 attention projections | MG-LightVAE, pruned by 50% (the README command's options) |
| `paper_vae` | int8 | MG-LightVAE v2, pruned by 75% (the report's speed table) |
| `no_int8` | bf16 | MG-LightVAE v2 |
| `full_vae` | int8 | the original Wan2.2 VAE |
| `readme_segment1` | int8 | MG-LightVAE, decoding one latent frame at a time instead of four |
| `full_vae_segment1` | int8 | the original Wan2.2 VAE, one latent frame at a time |

The first four decode four latent frames at a time, Matrix-Game's default (its `WAN_VAE_SEGMENT_SIZE`). On the first attempt on an A100 40 GB, `full_vae` ran out of GPU memory while decoding its first chunk. The earlier settings had run in the same process, but the one before it had used less memory than the one before that, so nothing was building up from one setting to the next. The full decoder's own working memory at 720p is what did not fit. The two `segment1` settings show whether it fits when the decoder works on smaller pieces, and what smaller pieces cost the lighter VAE. Since that attempt, each setting runs in its own process, and a setting that runs out of GPU memory is recorded as skipped, with the error, instead of stopping the step. `run.sh` also turns on PyTorch's expandable memory segments for steps 5 to 7, which stops freed memory from fragmenting. The two settings finished in that first attempt (`readme` and `paper_vae`) ran in one process, one after the other, and their records say so (`own_process: false`).

How it is measured: the clock stops after every chunk's decode, with the GPU synchronised, so a chunk's time is everything from the end of one chunk to the end of the next. CUDA events around each call of the diffusion transformer split out its share. Frames per second are counted over chunks 3 to 12: the first chunk is a different size and compiles the int8 kernels, and the VAE decoder is compiled during the second. For latency: the model turns a chunk's actions into all 40 of its frames at once, so the first frame that shows an action appears one chunk time after it. I report that chunk time as the per-frame latency, and the chunk time divided by 40 as the time per frame. The result file also has every chunk's time, the peak GPU memory, the model's load time and its parameter count.

Comparing with the paper: the 40 fps is not a one-GPU number. Matrix-Game's technical report (section 3.4, section 5.2.3 and Table 1 of `assets/pdf/report.pdf` at commit 51913b2) measured it with 8 GPUs running the diffusion transformer and a ninth only decoding, with FlashAttention 3 on H-series GPUs and MG-LightVAE at 75% pruning. Table 1 also gives 27.38 fps without int8, 25.79 without MG-LightVAE and 6.60 without memory retrieval on the GPU. The README does not say how many GPUs it used (see `NOTES.md`). So step 5 compares settings with each other on one GPU, and the README for this step will set them next to the paper's numbers with that difference stated. My guess before running, not a result: a chunk is about 17,000 tokens (19 latent frames of 22 × 40 patches) through a 6.5-billion-parameter transformer 3 times, about 10^15 operations; at half of an A100's bf16 peak that takes 6 to 8 seconds, so 5 to 7 frames per second.

Other differences from the paper's setup: one GPU, so the VAE decodes in turn with the transformer (`--use_async_vae` needs a second GPU); FlashAttention 2, because FlashAttention 3 has no prebuilt wheel for this torch (on A-series GPUs the paper also used 2); and memory retrieval exactly as Matrix-Game's non-interactive pipeline does it, whose camera matrices live on the CPU, so its "GPU" retrieval runs on the CPU there (`NOTES.md`).

What it leaves out: no multi-GPU run, no measure of picture quality, and the base model (50 steps) is not run.

#### Step 6 · Stress its memory

Status: not run yet. Needs: the same machine as step 5, after `mg-download`. Run: `./run.sh step6` (`--smoke` runs one walk and one control).

Check: Use the same object, path and number of steps each time, so failures are comparable.

What it does: the object is the pink graffiti in demo picture 005 (an alley at night), inside the box x 400 to 736, y 0 to 400 of the 1,280 × 704 frame, which I read off the picture. Every trial starts from that picture and its prompt and follows `MEMORY_PATH` in `solution/camera.py`: 8 still frames, a 180 degree turn to the right (120 frames at 1.5 degrees), 48 frames walking away, another 180 degree turn to face the graffiti, and 48 frames walking back. The camera is then exactly where it started, facing the same way, and stays still for the last 33 frames of the 377-frame video (9 chunks). The 20 walk trials differ only in their seed. Five control trials have the same picture, prompt and length, and a camera that never moves. The model setting is step 5's `readme`.

How it is scored: in every frame, the box is compared with the same box of the input picture by the cosine similarity of DINOv2-small embeddings (`facebook/dinov2-small` at revision ed25f3a). A trial's return score is the median similarity over the frames after the camera is back (344 to 376). A walk trial counts as "changed or gone" when its return score is below the lowest return score of the five controls, that is, when the graffiti looks less like itself than it ever did with the camera standing still. I fixed that rule before running anything. The failure rate is failures out of 20. The step also saves a contact sheet (input, before turning, facing away, back) for each trial and a plot of the similarity along the path, so the rule can be checked by eye. If `results/step6_labels.json` exists, with `{"labels": {"walk_000": "same", ...}}` and one of "same", "changed" or "gone" for each walk trial, the step also reports the failure rate by those labels. If I make those labels with a language model's help, I'll say so here.

How the check is met: every walk trial gets the same actions and the same length, and only the seed changes. The tests check that the path returns to the starting pose (to 0.001 units), that the camera faces at least 90 degrees away from the graffiti for 168 frames in between, so it is out of the 90 degree view, and that two walk trials get identical actions. The result file records each trial's frame count and path, and a test checks those once the file exists.

What it leaves out: one object in one scene. Five controls make a rough threshold. DINOv2 similarity can miss a small change (one letter) and can react to a change of light. The box stays fixed in the frame, which is right for the commanded camera, but if the model's picture drifts so that the graffiti sits elsewhere when the camera is back, that counts as a failure; the sheet shows those cases.

#### Step 7 · Check its controls

Status: not run yet. Needs: the same machine as step 5, after `mg-download`. Run: `./run.sh step7` (`--smoke` runs three commands on one picture).

What it does: each of nine commands (still, forward, back, step left, step right, turn left, turn right, look up, look down) is held for a whole 2-chunk video (97 frames), from three demo pictures (001 a cartoon town, 005 the alley, 008 a corridor) with two seeds each, 54 videos in all. Optical flow is measured with RAFT on every fourth pair of consecutive frames from frame 4 on, 23 pairs per video. As in WMEval (`evaluation/modules/flow_utils.py` at commit 923b751), RAFT is torchvision's `raft_large` with the C_T_SKHT_V2 weights. WMEval compares that flow with a reference from a game engine or with a synthetic flow field; Matrix-Game's pictures have no engine behind them, so step 7 checks the direction of the motion. A command passes in one video when more than half of its frame pairs move the expected way: the picture slides left for "turn right" and "step right" and right for their opposites, spreads out from the centre for "forward", closes in for "back", and slides down for "look up" and up for "look down". "Still" passes when its mean flow is under a quarter of the median flow of the moving videos. For the two turns, the step also turns the flow at the centre of the picture into degrees per frame and compares it with the commanded 1.5.

What I found in Matrix-Game's code while writing this: its interactive mode labels the key I (mouse value +0.1 on the first channel) "up", but the camera path it computes from that input tilts the camera down, by its own `get_extrinsics` (`solution/camera.py`, `expected_image_motion`, and a test). The model is given that path as well as the keys. So step 7 judges the look commands both ways, by the key's name and by the computed path, and the result will say which one the pictures follow.

What it leaves out: the sign test says whether the picture moves the right way, not whether objects move correctly within it. The turn rate assumes Matrix-Game's 90 degree field of view. Three pictures and two seeds per command.

#### Step 8 · Watch Dreamer imagine

Status: not run yet. Needs: one NVIDIA GPU, Linux; I plan one L4 for 4 hours of training. Run: `./run.sh step8` (`--hours 2` to change the training time, `--analyze-only` to read what is there). `./run.sh step8 --smoke` trains DreamerV3's debug configuration (tiny networks) for 3 minutes, on the GPU if there is one and otherwise on the CPU.

Check: The DreamerV3 README runs Crafter with `python dreamerv3/main.py --logdir ~/logdir/dreamer/{timestamp} --configs crafter --run.train_ratio 32`.

What it does: it runs that command from DreamerV3 at commit e01491f (whose README gives exactly that command) with two changes. The logdir is fixed (`outputs/dreamer/crafter`) instead of a new timestamped folder, so running the step again resumes from the last checkpoint, which DreamerV3 saves every 15 minutes. And one more logger output saves the open-loop report videos without compression (`solution/dreamer.py`). The training stops after `--hours` of training time, counted over all runs together. The model is DreamerV3's default size, whose numbers are the same as its `size200m` preset. The `crafter` config itself sets a train ratio of 512; the README's command lowers it to 32, which trains 16 times less per environment step.

Every 5 minutes during training, DreamerV3's own `Agent.report` takes 6 replayed sequences of 32 frames, lets the world model watch the first 16, imagines the next 16 from the actions alone, and decodes both. Step 8 takes the real and the imagined frames out of those videos, and for every report measures the error of each imagined frame by how far ahead it is, next to the error of simply repeating the last real frame. It writes the error by horizon early and late in training (`step8_error.png`), real against imagined frames from the last report (`step8_imagined.jpg`), and the training's environment steps, speed and episode scores.

What I checked on my Mac: `./run.sh step8 --smoke` ran on the CPU. DreamerV3 trained with its debug configuration, the time limit stopped it, a second run loaded the checkpoint and continued, and the step wrote its JSON file and figures to `outputs/`. Every report video of that run, rebuilt from the frames that `split_openloop` took out of it, came out byte for byte the same, which checks that the frames are read from the right places. The smoke run's numbers are not results and are not committed.

What it leaves out: one seed and one training run; a train ratio of 32 rather than the paper's 512 for Crafter; episode rewards only, not Crafter's score over its 22 achievements. A pixel error says how close the imagined frames are, not whether the imagined events are right (an imagined tree that is cut down when the real one is not); the sheet of frames is there to look at that.

### Tier 2 · Stretch

#### Step 9 · Train a playable model

Status: not run yet. Needs: one 8-GPU node. Run: `./run.sh step9`

#### Step 10 · Plan in latent space

Status: not run yet. Needs: one 8-GPU node. Run: `./run.sh step10`

## Lab checks

The course's success criteria for the whole lab.

- [x] Learning curves showing how much real experience imagination training saves on your toy task. Step 2: about 3 times fewer real steps to 90% on DoorKey-5x5, about 5 times on the easy Empty maze, 3 seeds each.
- [x] A fidelity report for the simulated SQL tool: exact-match rate, and the correlation between simulated and real agent success. Step 4: 0 of 200 exact matches; Pearson 0.25 between success judged in the simulator and real success, though real success sits at the ceiling on 51 of 60 tasks, so the correlations say little.
- [ ] Matrix-Game numbers: frames per second, latency, object-persistence failure rate and a controllability check. Steps 5 to 7 are written and have not run.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are 95, and they take a few seconds; 3 of them check Tier 1's result files and are skipped until those files exist. They download nothing, call no API and need no trained model. Against the starter, the ones that test the TODO functions fail until you write them. They check:

- PPO (`ppo.py`): generalised advantage estimation against a hand calculation, that it does not look across an episode end, that the policy term is zero when all advantages are equal, that a ratio that moved too far is clipped, and the value term.
- Step 1 (`worldmodel.py`, `carracing.py`): the VAE loss (the KL floor, the reconstruction term and a shifted mean), that the GRU run step by step equals the GRU run on the whole sequence, that `imagine` starts from the prediction after the context and uses only the future actions, that the crop removes the dashboard, that the random driver prefers gas and repeats actions, and the shapes of a collected episode.
- MiniGrid and the grid world model (`gridworld.py`, `gridmodel.py`): that every real step is counted and finished episodes reset, that the evaluation repeats exactly, that the world-model loss ignores padded steps and learns a simple rule, that the imagined environment resets when a game ends and counts imagined steps, and that the buffer's rows line up.
- The SQL environment (`sqlworld.py`, `sqlsim.py`, `fidelity.py`, `llm.py`): the database is the same every time, there are 200 tasks with 60 held out and none with an empty answer, every cheat scores zero or is blocked, exact match and ORDER BY, that the simulator's prompt holds the sample rows and no other row, how replies are parsed, that a fake simulator which cheats scores 100% and one that always says "no rows" scores 0%, the agent loop, the correlations, and that the spending cap stops a run.
- Tier 1 (`camera.py`, `flow.py`, `memory.py`, `dreamer.py`, `mg.py`): that my copy of Matrix-Game's action rule moves and turns the camera as theirs does (including a yaw that lands exactly on 180 degrees), that the memory path ends where it started and faces away from the graffiti in between, that every walk trial gets the same actions, which way each command should move the picture by Matrix-Game's geometry, the flow summaries on made-up flow fields, the pass rule, the memory score and failure rule, hand-label checks, that DreamerV3's report video splits back into the frames it was built from, the error by horizon, the time budget, that step 8 uses the DreamerV3 README's flags, and the frames-per-second summary.
- That no result file contains a home folder path, or the user or machine name of the computer running the tests, and that every starter module imports.

## Results

| File | From |
|---|---|
| `step1_carracing.json`, `step1_reconstructions.png`, `step1_predictions.png` | Step 1 |
| `step2_doorkey.json`, `.png` | Step 2 with `--env doorkey` |
| `step2_empty.json`, `.png` | Step 2 with `--env empty` |
| `ae_check_doorkey.json` | `./run.sh ae_check` |
| `step3_simulator_demo.json`, `step3_simulator_prompt.txt` | Step 3 |
| `step4_sql_fidelity.json` | Step 4 |
| `dev_runs.json` | The cost of the small development runs before steps 3 and 4, copied from their result files |
| `step5_benchmark.json`, `step5_frames.jpg` | Step 5 (not run yet) |
| `step6_memory.json`, `step6_memory.jpg`, `step6_similarity.png` | Step 6 (not run yet) |
| `step7_controls.json`, `step7_controls.jpg` | Step 7 (not run yet) |
| `step8_dreamer.json`, `step8_error.png`, `step8_imagined.jpg` | Step 8 (not run yet) |
| `gpu_runs.json` | The rented machines, hours and cost, written by hand (after Tier 1 runs) |

Each JSON file has two parts: `result`, the numbers the step measured and its settings, and `environment`, the date, hardware, OS, Python version and package versions of the run. The trained models are not saved.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 33
- CarRacing: https://gymnasium.farama.org/environments/box2d/car_racing/
- MiniGrid: https://github.com/Farama-Foundation/Minigrid
- Ha and Schmidhuber: https://worldmodels.github.io/
- Matrix-Game 3.0: https://github.com/SkyworkAI/Matrix-Game/tree/main/Matrix-Game-3
- DreamerV3: https://github.com/danijar/dreamerv3
- Crafter: https://github.com/danijar/crafter
- ForgeWM: https://github.com/asdfo123/ForgeWM
- V-JEPA 2: https://github.com/facebookresearch/vjepa2
