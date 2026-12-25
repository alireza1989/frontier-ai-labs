# Lab 17 · Train in imagination, simulate a tool, then play a real world model

Course chapter 33, "World models", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `world-models`.

This lab trains a tiny latent world model on a toy pixel task and a controller inside it, and compares it with a model-free agent. It also has an LLM play a SQL database from its schema alone and measures how faithful that simulation is. On a rented GPU it measures an open interactive video world model and runs DreamerV3.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Not started. No step has been written or run yet, so this lab has no results.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop (Apple silicon or a GPU helps) and a little API credit for the simulated tool. | $0–10, about 12 hours |
| Tier 1 | One A100 or H100 class GPU. | about 6 GPU-hours, $10–30 |
| Tier 2 | One 8-GPU node for a day. | one 8-GPU node for a day, about $150–300 |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

The world model also runs on CUDA or the CPU. CarRacing frames at 64×64 are small enough for a CPU.

## Setup

Status: not tested yet. `uv lock` resolves the pinned packages below for macOS and Linux, but I have not installed them or run any step.

```bash
cd labs/17-world-models
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: torch 2.16.0, gymnasium[box2d] 1.4.0, minigrid 3.3.0, matplotlib 3.11.2, litellm 1.115.0. Each lab also installs `flab`, the shared helpers in `common/`.

On Linux, `uv sync` installs the CPU-only build of torch from PyTorch's own index, so Tier 0 doesn't download several GB of CUDA libraries; on a Linux machine with an NVIDIA GPU, the GPU-tier setup (not written yet) installs the CUDA build of torch.

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1: crafter 1.8.3, DreamerV3 and Matrix-Game 3.0 (both from git). Their setup scripts are not written yet.

Steps that call a model API read the key from the provider's environment variable, such as `OPENAI_API_KEY`. Never put a key in a file in this repo. Each result file will record the model id and what the run cost.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · Build a tiny latent world model

Status: not run yet. Needs: laptop (MPS or a GPU helps). Run: `./run.sh step1`

Check: Decode a few reconstructions and a few predicted next frames and look at them. Blurry is fine; frames that ignore the action are not.

#### Step 2 · Train a policy in imagination

Status: not run yet. Needs: laptop (MPS or a GPU helps). Run: `./run.sh step2`

Check: Count real environment steps for both agents the same way, including the steps used to train the world model.

#### Step 3 · Simulate a tool with an LLM

Status: not run yet. Needs: laptop and an API key. Run: `./run.sh step3`

Check: Give the simulator only the schema and sample rows, never the real data, or it can copy answers.

#### Step 4 · Measure fidelity

Status: not run yet. Needs: laptop and an API key. Run: `./run.sh step4`

Check: Exact match means the same rows, ignoring row order unless the query has ORDER BY.

### Tier 1 · One rented GPU

#### Step 5 · Run an open interactive world model

Status: not run yet. Needs: one A100 or H100. Run: `./run.sh step5`

Check: The Matrix-Game 3.0 README reports about 40 fps at 720p for the 5B model with its int8 and light VAE options, and says A and H series GPUs were tested. Matrix-Game 4.0 (October 2026) keeps game state in a real engine, so the memory test here targets 3.0.

#### Step 6 · Stress its memory

Status: not run yet. Needs: one A100 or H100. Run: `./run.sh step6`

Check: Use the same object, path and number of steps each time, so failures are comparable.

#### Step 7 · Check its controls

Status: not run yet. Needs: one A100 or H100. Run: `./run.sh step7`

#### Step 8 · Watch Dreamer imagine

Status: not run yet. Needs: one A100 or H100. Run: `./run.sh step8`

Check: The DreamerV3 README runs Crafter with `python dreamerv3/main.py --logdir ~/logdir/dreamer/{timestamp} --configs crafter --run.train_ratio 32`.

### Tier 2 · Stretch

#### Step 9 · Train a playable model

Status: not run yet. Needs: one 8-GPU node. Run: `./run.sh step9`

#### Step 10 · Plan in latent space

Status: not run yet. Needs: one 8-GPU node. Run: `./run.sh step10`

## Lab checks

The course's success criteria for the whole lab. None is met yet.

- [ ] Learning curves showing how much real experience imagination training saves on your toy task.
- [ ] A fidelity report for the simulated SQL tool: exact-match rate, and the correlation between simulated and real agent success.
- [ ] Matrix-Game numbers: frames per second, latency, object-persistence failure rate and a controllability check.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are none yet.

## Results

None yet. Result files from real runs will go in `results/`, each with the date, hardware, OS, Python version and package versions.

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
