# Lab 18 · Train a policy in simulation, then fight latency

Course chapter 34, "Robots: vision-language-action models", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `robots`.

This lab trains ACT and Diffusion Policy in simulation with LeRobot, measures what action chunking buys, and adds artificial inference latency to see why running the current chunk while computing the next one matters. On a rented GPU it fine-tunes an open vision-language-action model and compares it with the small policies.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Tier 0 steps 1 to 4 are written and were run on my M1 Pro (16 GB) on 27 December 2026. Tier 1 (a VLA fine-tune) needs a rented GPU and is not written; it waits in [gpu/BACKLOG.md](../../gpu/BACKLOG.md).

The short version: I trained each policy for only 2,000 steps, which is far too few for PushT. Success rates are 0 to 2% for every policy, so success tells me little. The reward (the environment's coverage of the target divided by its 0.95 success threshold and capped at 1, best value over the episode; I call it coverage below) does move, and I report it next to success everywhere. Chunk size shows a clear effect on it. Latency shows no effect I can separate from noise, and I did not find that asynchronous execution helps.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop. Steps 2 to 4 here use an Apple silicon GPU (MPS); other devices are untested. | $0, 6–8 h |
| Tier 1 | One rented GPU for 4 to 6 hours. An SO-101 arm is optional. | about $15–25, 4–6 h |

The estimates are the course's, not measurements of mine. What I measured for Tier 0 on the M1 Pro: step 1 about 1 minute, step 2 about 23 minutes (12 and 8 minutes of training, the rest evaluation and the cross-check), step 3 about 24 minutes (two more ACT trainings of about 10 minutes each), step 4 about 8 minutes (times from the logs' timestamps). Nothing in Tier 0 costs money. The first run downloads the 44 MB PushT dataset and ResNet-18 weights.

I have not run Tier 0 on a CPU or a CUDA GPU. `policies.device_name()` picks MPS, then CUDA, then CPU for both training and evaluation, but only MPS is tested.

## Setup

```bash
cd labs/18-robots
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: `lerobot[pusht,training,diffusion]` 0.7.1, matplotlib 3.11.2, torch 2.14.1, torchvision 0.29.1. The brief installs `lerobot[pusht]`, which cannot train anything: `lerobot-train` needs the `training` extra, and Diffusion Policy needs the `diffusion` extra (see [NOTES.md](../../NOTES.md)). Each lab also installs `flab`, the shared helpers in `common/`.

lerobot 0.7.1 requires torch below 2.16, so this lab pins torch 2.14.1 and torchvision 0.29.1 rather than the torch 2.16.0 the other labs pin. PyTorch released them together with torchcodec 0.17.0, the newest torchcodec lerobot allows (see NOTES.md). On my Mac torchcodec cannot find FFmpeg, so lerobot decodes the dataset's video with PyAV instead, and the commands here pass `--dataset.video_backend=pyav`. You may see a harmless warning from Python that two copies of FFmpeg's libraries define the same classes.

Tier 1 runs on rented hardware in its own environment. The course pins it: lerobot[smolvla] 0.7.1. Its setup is not written.

## Layout and how to run it

`solution/` is the full code and `starter/` is the same code with the core logic (the intervals, the smoothness score and the sync and async schedule) replaced by `TODO`. Each starter imports and runs up to its first TODO. `FLAB_CODE=starter ./run.sh step2` runs the starter, and its output goes to `outputs/starter/`, which git ignores. Only `stats.py` and `rollout.execute` have TODOs, so the starter of step 2 trains ACT for about 12 minutes before it reaches the first one; use `FLAB_SMALL=1` to get there quickly. Every `results/` file records a git commit ending in `-dirty`, because the results were written before the commit that holds them. `FLAB_SMALL=1` runs any step at a tiny size (20 training steps, 3 episodes of 40 steps) in a few minutes; `scripts/run_all.sh` does this. Only a full-size run of the solution writes to `results/`. Trained weights go in `outputs/work/`, which git ignores.

Training runs `lerobot-train`, the course's own command, with flags in `solution/train.py`. Evaluation uses `solution/rollout.py`, my own loop, because `lerobot-eval` cannot delay an inference or choose when the next one starts. On 10 episodes with the same seeds, my loop's mean best reward was 0.33595139524 against `lerobot-eval`'s 0.33595139757, a gap of 2e-9 (`results/step2_crosscheck.json`; run it with `./run.sh step2 --cross-check`). That checks ACT with chunk 50 only; Diffusion Policy's observation handling is not cross-checked.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3.

### Tier 0 · Laptop

#### Step 1 · Install LeRobot

Status: run. Needs: any laptop (about 1 minute). Run: `./run.sh step1`

Check: `lerobot-info` prints the installed version and backends; run it before you train.

The step runs `lerobot-info`, downloads PushT and decodes one sample. `results/step1_install.json` has the output: LeRobot 0.7.1, PyTorch 2.14.1 without CUDA, torchcodec 0.17.0, FFmpeg not found. PushT is 206 episodes and 25,650 frames at 10 frames per second; each frame is a 96 by 96 image and the arm's 2D position, and each action is a 2D target position.

#### Step 2 · Train ACT and Diffusion Policy

Status: run. Needs: Apple silicon Mac (about 23 minutes). Run: `./run.sh step2`

Check: For 50 episodes and a success rate p, a 95% interval is roughly p ± 1.96 × √(p(1−p)/50), about ±14 points at p = 0.5. Use the Wilson interval near 0% or 100%.

Both policies train for 2,000 steps of 32 frames on PushT (about 2.5 passes over the data) and are evaluated on the same 50 starting positions. Diffusion Policy is smaller and faster than lerobot's default (a 28M-parameter U-Net, 10 DDIM steps, 8 actions per inference); the choices are in NOTES.md. Results (`results/step2_*.json`):

| Policy | Training | Success, 50 episodes | 95% Wilson | Coverage reward, mean best | 95% interval | Inference |
|---|---|---|---|---|---|---|
| ACT, chunk 50 | 703 s | 1 (2%) | 0.4% to 10.5% | 0.407 | 0.339 to 0.475 | 14 ms per chunk |
| Diffusion Policy | 498 s | 0 (0%) | 0% to 7.1% | 0.270 | 0.190 to 0.349 | 54 ms per chunk |

For 1 success in 50, the brief's rough interval is 0% to 5.9%, and for 0 in 50 it is 0% to 0%, which is why the Wilson interval is the one reported. Neither policy solves PushT after this little training, and I cannot rank them on success. On coverage ACT is ahead (the intervals do not overlap), but this is one training run of each, at a training budget that is, as far as I know, much shorter than the runs behind published PushT numbers (I did not look up the exact figures), so I would not read it as ACT beating Diffusion Policy in general.

#### Step 3 · Vary the chunk size

Status: run. Needs: Apple silicon Mac (about 24 minutes). Run: `./run.sh step3`

Check: ACT's chunk length is `--policy.chunk_size`, and `--policy.n_action_steps` (how many actions run before the next inference) must not exceed it.

ACT retrained with chunks of 1, 10 and 50, with `n_action_steps` equal to the chunk size. The chunk-50 policy is the one from step 2. A test checks that the training command sets the two flags equal (`results/step3_chunks.json`):

| Chunk | Success, 50 episodes | Coverage reward, mean best (95% interval) | Roughness | Inferences per episode |
|---|---|---|---|---|
| 1 | 0 (0%) | 0.066 (0.033 to 0.100) | 1.65 | 300 |
| 10 | 1 (2%) | 0.363 (0.270 to 0.455) | 4.93 | 30 |
| 50 | 1 (2%) | 0.407 (0.339 to 0.475) | 7.33 | 6 |

![Success, coverage and roughness against chunk size](results/step3_chunks.png)

Roughness is the mean size of the second difference of the actions sent to the arm, in pixels per step squared, so lower is smoother. It is a crude score, and it is confounded with how much the arm moves: a policy that gets little done (chunk 1 has the lowest best coverage, 0.066) may simply move less, though I did not record path length to check, and a jump where one chunk ends and the next begins adds roughness. So I cannot read it as "larger chunks are less smooth", or the reverse. What the data do show is that chunking mattered a lot for coverage here: chunk 1 is far below chunks 10 and 50, and 10 versus 50 are not separable. I do not know why, and I did not test any explanation.

#### Step 4 · Add latency

Status: run. Needs: Apple silicon Mac (about 8 minutes). Run: `./run.sh step4`

Check: With 0 ms delay, synchronous and asynchronous runs should score the same; if not, the async loop has a bug.

The ACT chunk-50 policy, run for 25 of its 50 actions per inference (a choice of mine: it makes both loops run the same number of actions per inference at every delay, and leaves room behind the dropped ones), with 0, 100, 200 and 400 ms added to every inference. Time is the simulator's (one step is 100 ms), nothing sleeps. In the synchronous loop the arm holds still while the policy thinks; in the asynchronous loop it keeps running the current chunk, and each new chunk's first actions, which are for steps already past, are dropped (`solution/rollout.py` explains the schedule). The 0 ms check passes: all 50 episodes have identical actions and outcomes in both loops (`zero_delay_identical` in `results/step4_latency.json`). The check compares the actions exactly and the reward to 1e-9, because the coverage is a geometric computation whose last digit can differ by about 1e-16 between runs of identical actions. Results, 50 episodes each (success was 0 of 50 everywhere, Wilson interval 0% to 7.1%):

| Added latency | Sync: coverage (95% interval) | Sync: steps held per episode | Async: coverage (95% interval) | Async: steps held per episode |
|---|---|---|---|---|
| 0 ms | 0.423 (0.348 to 0.499) | 0 | 0.423 (0.348 to 0.499) | 0 |
| 100 ms | 0.367 (0.282 to 0.451) | 12 | 0.421 (0.340 to 0.501) | 1 |
| 200 ms | 0.346 (0.274 to 0.418) | 24 | 0.348 (0.271 to 0.425) | 2 |
| 400 ms | 0.377 (0.300 to 0.454) | 44 | 0.346 (0.277 to 0.415) | 4 |

![Success and coverage against added latency, synchronous and asynchronous](results/step4_latency.png)

What this does and does not show. Success cannot show anything because it is 0 of 50 everywhere. Coverage falls from 0.423 at 0 ms to about 0.35 at 200 ms in both loops, but every interval overlaps its neighbours, the 400 ms synchronous point is higher than the 200 ms one, and the curve is not monotone, so I cannot say how latency hurts this policy or that asynchronous execution helps. The held-step counts are exact and do differ as the design says: at 400 ms the synchronous arm stands still for 44 of 300 steps, the asynchronous arm for the first 4 only. I did not run a paired test on the shared starting positions, which would be more sensitive than comparing intervals. The 25-action setting changes the 0 ms baseline (0.423) from step 2's all-50 setting (0.407), within noise. Inference itself took 12 ms per chunk, so real latency on this machine would be far below the delays tested.

### Tier 1 · Fine-tune a VLA

#### Step 5 · Fine-tune an open VLA

Status: not run yet. Needs: one rented GPU. Run: `./run.sh step5`

#### Step 6 · Compare

Status: not run yet. Needs: one rented GPU. Run: `./run.sh step6`

Check: Measure inference time per action chunk on the same GPU for every policy.

#### Step 7 · Optional hardware

Status: not run yet. Needs: an SO-101 arm (optional, about $250). Run: `./run.sh step7`

## Lab checks

The course's success criteria for the whole lab, and where this lab stands.

- [x] Success rates with intervals for each policy and chunk size. In steps 2 and 3, with Wilson intervals; all are between 0% and 2%, so they do not separate the policies.
- [x] A plot of success against added latency, synchronous and asynchronous. `results/step4_latency.png`. Success is 0% everywhere, so the plot also shows coverage.
- [ ] A paragraph on what a 2B-parameter VLA bought over a 50M-parameter policy on your task. This is Tier 1 and needs a GPU.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs (21 tests, a few seconds). They check the intervals against known values (including the brief's ±14 points at p = 0.5), the smoothness score, the sync and async schedules on a fake environment (the 0 ms case, the held steps, that async never runs a stale action, that a delay longer than a chunk is an error), the training command's `chunk_size` and `n_action_steps`, and that every starter module imports. They need no model and no network. The scores in `results/` come from the model runs and are not re-checked by tests.

## Not done

Tier 1 and the optional arm. Only PushT; the brief also names ALOHA transfer-cube, which I did not try. One seed and one training run per policy. No tuning of learning rates, and training far shorter than the published PushT runs. No paired statistical test of sync against async. No real latency: the delays are simulated in whole steps of 100 ms.

## Results

Everything above comes from the files in `results/`, each with the date, hardware, OS, Python version and package versions: `step1_install.json`, `step2_act_chunk50.json`, `step2_diffusion.json`, `step2_crosscheck.json`, `step3_chunks.json` with `step3_chunks.png`, and `step4_latency.json` with `step4_latency.png`. The training logs are in `results/step2_logs/` and `results/step3_logs/`.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 34
- LeRobot: https://github.com/huggingface/lerobot
- PushT: https://huggingface.co/datasets/lerobot/pusht
- ALOHA transfer-cube: https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human
- Diffusion Policy: https://diffusion-policy.cs.columbia.edu/
- SmolVLA: https://huggingface.co/lerobot/smolvla_base
- π0: https://github.com/Physical-Intelligence/openpi
- SO-101: https://github.com/TheRobotStudio/SO-ARM100
