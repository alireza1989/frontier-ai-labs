# Lab 18 · Train a policy in simulation, then fight latency

Course chapter 34, "Robots: vision-language-action models", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `robots`.

This lab trains ACT and Diffusion Policy in simulation with LeRobot, measures what action chunking buys, and adds artificial inference latency to see why running the current chunk while computing the next one matters. On a rented GPU it fine-tunes an open vision-language-action model and compares it with the small policies.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Tier 0 steps 1 to 4 are written and were run on my M1 Pro (16 GB) on 27 December 2026. Tier 1 steps 5 and 6 (fine-tune SmolVLA, then compare it with ACT and Diffusion Policy on one GPU) ran on 31 December 2026 on a rented Google Cloud spot machine with one NVIDIA L4 (24 GB). The machine ran for 1.67 hours, including setup and a tiny trial run of both steps, which cost about $0.85 (`results/gpu_runs.json`). Step 7 needs an SO-101 arm, which I don't have, so it is not written.

The short version: I trained each policy for only 2,000 steps, which is far too few for PushT. Success rates are 0 to 2% for every policy, so success tells me little. The reward (the environment's coverage of the target divided by its 0.95 success threshold and capped at 1, best value over the episode; I call it coverage below) does move, and I report it next to success everywhere. Chunk size shows a clear effect on it. Latency shows no effect I can separate from noise, and I did not find that asynchronous execution helps. In Tier 1, SmolVLA fine-tuned on 50 demonstrations did not beat ACT or Diffusion Policy trained on the same 50: no policy reached 4% success, and SmolVLA's coverage was lower than ACT's (the paired interval excludes zero) and not clearly different from Diffusion Policy's, while it took 35 times ACT's time per chunk.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop. Steps 2 to 4 here use an Apple silicon GPU (MPS); other devices are untested. | $0, 6–8 h |
| Tier 1 | One rented GPU for 4 to 6 hours. An SO-101 arm is optional. | about $15–25, 4–6 h |

The estimates are the course's, not measurements of mine. What I measured for Tier 0 on the M1 Pro: step 1 about 1 minute, step 2 about 23 minutes (12 and 8 minutes of training, the rest evaluation and the cross-check), step 3 about 24 minutes (two more ACT trainings of about 10 minutes each), step 4 about 8 minutes (times from the logs' timestamps). Nothing in Tier 0 costs money. The first run downloads the 44 MB PushT dataset and ResNet-18 weights.

I have not run Tier 0 on a CPU or a CUDA GPU. `policies.device_name()` picks MPS, then CUDA, then CPU for both training and evaluation, but only MPS is tested.

Tier 1 ran on one NVIDIA L4 (24 GB) on a Google Cloud spot machine (g2-standard-8, $0.51 an hour on spot, the us-central1 list price in [gpu/README.md](../../gpu/README.md)). I chose the L4 because it is the cheapest GPU in that price list, and SmolVLA is small: LeRobot's [SmolVLA page](https://github.com/huggingface/lerobot/blob/v0.7.1/docs/source/smolvla.mdx) calls `smolvla_base` a 450M model, and the fine-tune here leaves its vision-language model frozen and updates only the action expert and the small layers around it (`train_expert_only` and `freeze_vision_encoder` are on in smolvla_base's config; `set_requires_grad` in [`smolvlm_with_expert.py`](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/policies/smolvla/smolvlm_with_expert.py)). It needed far less than the L4 has: the most GPU memory in use during any training was 5,543 MiB, for SmolVLA. The machine ran for 1.67 hours in all ($0.85); I had guessed 2 to 3.5 hours before the run. Step 5 took about 63 minutes from the start of training (16:23:40 UTC in its log) to its result file (17:26:18 UTC), and step 6 about 28 minutes more (17:53:59 UTC).

## Setup

```bash
cd labs/18-robots
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: `lerobot[pusht,training,diffusion]` 0.7.1, matplotlib 3.11.2, torch 2.14.1, torchvision 0.29.1. The brief installs `lerobot[pusht]`, which cannot train anything: `lerobot-train` needs the `training` extra, and Diffusion Policy needs the `diffusion` extra (see [NOTES.md](../../NOTES.md)). Each lab also installs `flab`, the shared helpers in `common/`.

lerobot 0.7.1 requires torch below 2.16, so this lab pins torch 2.14.1 and torchvision 0.29.1 rather than the torch 2.16.0 the other labs pin. PyTorch released them together with torchcodec 0.17.0, the newest torchcodec lerobot allows (see NOTES.md). On my Mac torchcodec cannot find FFmpeg, so lerobot decodes the dataset's video with PyAV instead, and the commands here pass `--dataset.video_backend=pyav`. You may see a harmless warning from Python that two copies of FFmpeg's libraries define the same classes.

Tier 1 runs on a Linux machine with an NVIDIA GPU, in its own environment in `tier1/`: the lab's main environment takes torch's CPU build on Linux, and Tier 1 needs the CUDA build. `tier1/pyproject.toml` pins `lerobot[pusht,training,diffusion,smolvla]` 0.7.1, torch 2.14.1 and torchvision 0.29.1 (the Tier 0 versions, from PyPI, whose Linux torch is built for CUDA 13.0, so the NVIDIA driver must be 580 or newer). The brief installs `lerobot[smolvla]`, which on its own can't train or run PushT (see NOTES.md). `./run.sh step5` and `step6` run in this environment with `uv run --project tier1`, so the first run installs it. `gpu/README.md` and `gpu/gcp.sh` rent the machine, copy the repo there and copy the results back.

Two things in that environment are there for a machine without a screen. PushT draws its frames with pygame into an image, not a window, so it needs no OpenGL and no `MUJOCO_GL` setting (the ALOHA and LIBERO simulators use MuJoCo, which would need EGL). And gym-pusht asks for `opencv-python`, whose `cv2` needs the system's `libGL.so.1`, while lerobot asks for `opencv-python-headless`, which provides the same `cv2` without it; `tier1/pyproject.toml` drops the first with a uv override, so no apt package is needed. The models and the dataset download from the Hugging Face Hub at pinned commits, with no login: none of them is gated (I checked with the Hub's API on 31 December 2026). The LeRobot behaviour Tier 1 relies on (the flags, resuming, the camera names, which parts of SmolVLA train) I read in the installed lerobot 0.7.1; the files I linked are identical at the v0.7.1 tag.

## Layout and how to run it

`solution/` is the full code and `starter/` is the same code with the core logic (the intervals, the smoothness score, the sync and async schedule and, for Tier 1, the paired test) replaced by `TODO`. Each starter imports and runs up to its first TODO. `FLAB_CODE=starter ./run.sh step2` runs the starter, and its output goes to `outputs/starter/`, which git ignores. Only `stats.py` and `rollout.execute` have TODOs, so the starter of step 2 trains ACT for about 12 minutes before it reaches the first one; use `FLAB_SMALL=1` to get there quickly. Every Tier 0 `results/` file records a git commit ending in `-dirty`, because the results were written before the commit that holds them. Tier 1's two result files record commit c2d01ff without `-dirty`: the GPU machine ran a clean copy of that commit, which held all of Tier 1's code. Since then I changed what step 5 and 6 do when you retrain from scratch, how step 5 records the precision and the scales of the plot (redrawn from `results/step6_compare.json` on my Mac); none of that changes how the numbers were computed. `FLAB_SMALL=1` runs any step at a tiny size (20 training steps, 3 episodes of 40 steps) in a few minutes; `scripts/run_all.sh` does this. Only a full-size run of the solution writes to `results/`. Trained weights go in `outputs/work/`, which git ignores.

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

Both steps run on the GPU machine, in this order (`./run.sh tier1` runs one after the other), and each takes `--small` as its first argument for a tiny run (4 training steps, 3 episodes of 40 steps) that checks the whole path in a few minutes and writes nothing to `results/`. To try the Tier 1 starter, use that too: `FLAB_CODE=starter ./run.sh tier1 --small` stops at the first TODO it meets, `rollout.execute` from Tier 0, when step 5 evaluates; with Tier 0's TODOs written, it runs on to the paired test's TODO near the end of step 6. The starter keeps its checkpoints in its own folder (`outputs/work-tier1-starter-small/`), apart from the solution's `outputs/work-tier1/`. On the L4, `./run.sh tier1 --small` ran first, then `./run.sh tier1`; both finished without errors, and nothing had to resume.

Spot machines can be taken back. Training saves a checkpoint every 1,000 steps, and running a step again resumes from the last one (`--resume=true` with the checkpoint's own `train_config.json`, as [`configs/train.py`](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/configs/train.py) describes) and skips any evaluation that has finished (its summary is kept in `outputs/work-tier1/`). This only helps if the machine's disk survives, so the machine was created with `TERMINATION_ACTION=STOP` (see `gpu/gcp.sh`), which stops a reclaimed spot machine instead of deleting it. Google did not take it back during this run.

#### Step 5 · Fine-tune an open VLA

Status: ran on 31 December 2026 on one NVIDIA L4 (about 63 minutes: 57 of training, then the evaluation). Needs: one NVIDIA GPU on Linux; training used at most 5,543 MiB of GPU memory. Run: `./run.sh step5`

SmolVLA (`lerobot/smolvla_base`) fine-tuned with LeRobot's `lerobot-train` on the first 50 of PushT's 206 demonstrations, for 6,000 steps of 32 frames, with bfloat16 autocast during training (`--accelerator.mixed_precision=bf16`; evaluation and timing run without autocast). `./run.sh step5 --fp32` trains without autocast, but it does not give a float32 SmolVLA: LeRobot always loads SmolVLA's vision-language model in bfloat16 (`torch_dtype="bfloat16"` in [`smolvlm_with_expert.py`](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/policies/smolvla/smolvlm_with_expert.py)), whatever the flag says. A run that resumes keeps the setting it started with, and step 5 records the one in the checkpoint; to train again with `--fp32`, delete `outputs/work-tier1/smolvla/`, and step 5 then starts its time count at zero and deletes the old run's saved evaluation. smolvla_base expects cameras named camera1 to camera3, so the command renames PushT's one camera to camera1, as LeRobot's SmolVLA page says to; the other two camera slots are left out (smolvla_base's `empty_cameras` is 0, so no blank images are added). The learning rate follows SmolVLA's own schedule (warm-up, then cosine decay over 30,000 steps), which LeRobot shrinks to fit a shorter run ([`schedulers.py`](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/optim/schedulers.py)). PushT has one instruction, "Push the T-shaped block onto the T-shaped target.", and evaluation gives the policy the same sentence. The policy is then run on starting positions 1000 to 1099 (the first 50 are the ones Tier 0 used), with the lab's own loop, and the result has the success rate with its Wilson interval, the coverage reward and the smoothness, as in Tier 0. The base model, its vision-language backbone and the dataset are pinned to Hub commits in `solution/vla.py`; the tokenizer is the one exception, since smolvla_base's saved preprocessor names the backbone without a commit, so the step records which commit the backbone's main branch was at.

Result (`results/step5_smolvla.json`): training took 3,415 seconds for the 6,000 steps, in one attempt, with at most 5,543 MiB of GPU memory in use (nvidia-smi, every 2 seconds). On the 100 starting positions SmolVLA succeeded 0 times (95% Wilson interval 0% to 3.7%). Its mean best coverage was 0.253 (95% interval 0.201 to 0.306) and its roughness 11.4, with 6 inferences per episode. Step 6 puts these next to the small policies. The training log is `results/step5_logs/smolvla.log`; I removed lerobot-train's progress-bar lines from it before committing (5,941 lines, most of the file), and say so at its top; every logged step line, with the loss, is still there.

#### Step 6 · Compare

Status: ran on 31 December 2026 on the same NVIDIA L4, after step 5 (about 28 minutes). Needs: the same GPU machine, after step 5. Run: `./run.sh step6`

Check: Measure inference time per action chunk on the same GPU for every policy.

Tier 0's trained weights stay on my laptop (weights are not committed), so this step trains ACT (chunk 50) and Diffusion Policy again with Tier 0's settings from `solution/train.py`, on the same 50 demonstrations and for the same 6,000 steps as SmolVLA, on the GPU. Then for each of the three policies it records:

- success over the same 100 starting positions, with its Wilson interval, and the coverage reward;
- for SmolVLA against each small policy, an exact McNemar test on the paired episodes (it looks only at the starting positions where one policy succeeded and the other failed) and the mean coverage difference with its interval;
- inference time per chunk: the median of 50 timed calls after 5 untimed ones, each from a PushT frame to a chunk of actions back on the CPU (preprocessing, the policy, unnormalising), waiting for the GPU before every clock reading (`flab.time_fn`), and the same time divided by the actions in the chunk (50 for SmolVLA and ACT, 8 for Diffusion Policy);
- memory: the most GPU memory torch allocated during those calls, the parameter count, how many parameters fine-tuning updated, and the bytes of the weights by type; and for training, the most GPU memory in use (from `nvidia-smi`, every 2 seconds) and the time.

All timing happens in one process on one GPU, and the result file records the GPU of each measurement and whether they are all the same. The check passes: every policy was timed on the NVIDIA L4 (`same_gpu_for_every_policy` is true in `results/step6_compare.json`).

Results, all on the same 100 starting positions (`results/step6_compare.json`):

| Policy | Parameters (updated in training) | Success, 100 episodes | 95% Wilson | Coverage, mean best (95% interval) | Roughness |
|---|---|---|---|---|---|
| SmolVLA | 450.0M (99.9M) | 0 (0%) | 0% to 3.7% | 0.253 (0.201 to 0.306) | 11.4 |
| ACT, chunk 50 | 51.6M (all) | 1 (1%) | 0.2% to 5.4% | 0.393 (0.334 to 0.452) | 5.0 |
| Diffusion Policy | 28.5M (all) | 3 (3%) | 1.0% to 8.5% | 0.319 (0.251 to 0.387) | 6.1 |

SmolVLA against each small policy, paired on the starting positions:

| SmolVLA against | Starts only SmolVLA solved | Starts only the other solved | Exact McNemar p | Coverage difference, SmolVLA minus other (95% interval) |
|---|---|---|---|---|
| ACT, chunk 50 | 0 | 1 | 1.0 | −0.139 (−0.201 to −0.077) |
| Diffusion Policy | 0 | 3 | 0.25 | −0.066 (−0.134 to +0.002) |

Cost of each policy on the L4:

| Policy | Inference per chunk, median of 50 | Actions per chunk | Per action | GPU memory at inference (most allocated) | Weights | Training, 6,000 steps | GPU memory in training (most in use) |
|---|---|---|---|---|---|---|---|
| SmolVLA | 377 ms | 50 | 7.5 ms | 915 MiB | 894 MB in bfloat16 and 13 MB in float32 | 3,415 s | 5,543 MiB |
| ACT, chunk 50 | 10.7 ms | 50 | 0.21 ms | 216 MiB | 206 MB in float32 | 563 s | 1,691 MiB |
| Diffusion Policy | 90.3 ms | 8 | 11.3 ms | 129 MiB | 114 MB in float32 | 500 s | 1,127 MiB |

![Success, coverage, time per chunk and memory for SmolVLA, ACT and Diffusion Policy on the same 100 starts](results/step6_compare.png)

What this shows. Success cannot rank the policies: 0, 1 and 3 successes out of 100, and the paired test finds no difference (p = 1.0 against ACT and 0.25 against Diffusion Policy). On coverage, SmolVLA is below ACT, and the interval of the paired difference excludes zero; it is also below Diffusion Policy, but that interval reaches +0.002, so I would not call that difference established. So on this task, with 50 demonstrations, 6,000 steps and one seed, the 450M-parameter VLA bought nothing over the small policies, and it cost 35 times ACT's time per chunk (377 against 10.7 ms), 4.2 times its memory at inference and 6 times its training time. Per executed action it is cheaper than Diffusion Policy (7.5 against 11.3 ms), because it plans 50 actions per call and Diffusion Policy 8. At 377 ms a chunk, SmolVLA needs about 4 of PushT's 100 ms steps to think, while its chunk covers 50 steps, so on a real robot the asynchronous execution of step 4 could hide that time; I did not run SmolVLA in step 4's latency loop.

Why SmolVLA did worse, I don't know, and I tested no explanation. Things that differ between it and the small policies and could matter: PushT's 96 by 96 image is scaled up to 512 by 512 for SmolVLA's vision encoder, whose weights stay frozen; its pretraining data are real robot arms, not a 2D pushing game; and it gets its own learning-rate schedule, which I did not tune. Its weights were also mostly in bfloat16 (LeRobot loads its vision-language model that way), and it trained with bfloat16 autocast, while the small policies were float32 throughout; that affects the time and memory columns.

Two more cautions. The small policies here are not Tier 0's: they had 50 demonstrations instead of 206 and 6,000 steps instead of 2,000, and they ran on different starting positions (100 here, of which Tier 0's 50 are the first). Their coverage here, 0.393 for ACT and 0.319 for Diffusion Policy, is in the same range as Tier 0's 0.407 and 0.270. And 6,000 steps cost SmolVLA six to seven times the GPU time they cost the small policies, so the same number of steps is not the same compute.

One thing I did not expect: batch-of-one inference on the L4 machine was barely faster than on my M1 Pro for ACT, 12 ms per inference in the L4 rollouts against 14 ms in Tier 0 on the Mac (`results/step2_act_chunk50.json`), and slower for Diffusion Policy, 91 ms against 54 ms (`results/step2_diffusion.json`). I did not profile where the time goes (the GPU, or the machine's CPU queuing many small GPU operations), so I can't say which.

The training logs are in `results/step6_logs/`, with the progress-bar lines removed as in step 5 (2,944 and 2,941 lines).

#### Step 7 · Optional hardware

Status: not written. Needs: an SO-101 arm (optional, about $250), which I don't have. Run: `./run.sh step7` says it is not written.

Recording demonstrations and running a policy on a real arm needs the arm, its motors and cameras. I wrote nothing for it.

## Lab checks

The course's success criteria for the whole lab, and where this lab stands.

- [x] Success rates with intervals for each policy and chunk size. In steps 2 and 3, with Wilson intervals; all are between 0% and 2%, so they do not separate the policies.
- [x] A plot of success against added latency, synchronous and asynchronous. `results/step4_latency.png`. Success is 0% everywhere, so the plot also shows coverage.
- [x] A paragraph on what a 2B-parameter VLA bought over a 50M-parameter policy on your task. In step 6, under "What this shows". The VLA here is SmolVLA, with 450.0M parameters, not 2B; ACT has 51.6M. On PushT, with 50 demonstrations and one seed, it bought nothing measurable and cost 35 times ACT's inference time per chunk.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs (50 tests, under 30 seconds). They check the intervals against known values (including the brief's ±14 points at p = 0.5), the smoothness score, the sync and async schedules on a fake environment (the 0 ms case, the held steps, that async never runs a stale action, that a delay longer than a chunk is an error), the training command's `chunk_size` and `n_action_steps`, and that every starter module imports. For Tier 1 (`tests/test_tier1.py`) they check that all three trainings use the same 50 demonstrations, pinned dataset, number of steps and checkpoint interval; that SmolVLA starts from the pinned base model and renames the camera; that the small policies keep Tier 0's settings; when training starts fresh, resumes or is skipped, and that a failed run is reported; that a finished evaluation is read back instead of run again; the paired test against hand-worked values; that the GPU check fails for two different GPUs; and that the instruction reaches the preprocessor, and that a run started from scratch drops the old run's time count and saved evaluation. `tests/test_results.py` checks that no committed result file or training log names my home folder, user name or machine. They need no model and no network. The scores in `results/` come from the model runs and are not re-checked by tests.

## Not done

Step 7 (the arm) is not written: it needs an SO-101 arm, which I don't have. Tier 1 fine-tunes only SmolVLA, not π0; it uses one task, one seed and one training length for each policy, with no tuning; it trains the small policies again rather than reusing Tier 0's; and it does not run SmolVLA in step 4's latency loop or profile why inference on the L4 machine is slow. Only PushT; the brief also names ALOHA transfer-cube, which I did not try. One seed and one training run per policy. No tuning of learning rates, and training far shorter than the published PushT runs. No paired statistical test of sync against async. No real latency: the delays are simulated in whole steps of 100 ms.

## Results

Everything above comes from the files in `results/`, each with the date, hardware, OS, Python version and package versions: `step1_install.json`, `step2_act_chunk50.json`, `step2_diffusion.json`, `step2_crosscheck.json`, `step3_chunks.json` with `step3_chunks.png`, and `step4_latency.json` with `step4_latency.png`. The training logs are in `results/step2_logs/` and `results/step3_logs/`. Tier 1's are `step5_smolvla.json`, `step6_compare.json` with `step6_compare.png`, and the training logs in `step5_logs/` and `step6_logs/` (progress-bar lines removed); `gpu_runs.json` has the machine, its hours and the cost, written by hand.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 34
- LeRobot: https://github.com/huggingface/lerobot
- PushT: https://huggingface.co/datasets/lerobot/pusht
- ALOHA transfer-cube: https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human
- Diffusion Policy: https://diffusion-policy.cs.columbia.edu/
- SmolVLA: https://huggingface.co/lerobot/smolvla_base
- π0: https://github.com/Physical-Intelligence/openpi
- SO-101: https://github.com/TheRobotStudio/SO-ARM100
