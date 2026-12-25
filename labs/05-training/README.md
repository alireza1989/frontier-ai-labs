# Lab 05 · Scale one run from 1 GPU to 8 and account for every millisecond

Course chapter 09, "Splitting one model across many GPUs", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `training`.

This lab builds a memory calculator for training under DDP, ZeRO and tensor parallelism, reads how picotron splits a model across devices, and compares a hand-written Muon optimizer with AdamW. On multi-GPU nodes it runs TorchTitan under different layouts and explains each layout's throughput by the communication it waits on.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Not started. No step has been written or run yet, so this lab has no results.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | Any laptop. MPS helps for the Muon comparison. | $0, 6–8 h |
| Tier 1 | One node with 2 to 4 GPUs (H100s for the Float8 step). | 3–5 h, $25–60 |
| Tier 2 | One 8×H100 node. | 3–4 h, about $140–200 |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

Without a Mac, run the Muon comparison on CUDA or the CPU; only the device string changes.

## Setup

Status: not tested yet. `uv lock` resolves the pinned packages below for macOS and Linux, but I have not installed them or run any step.

```bash
cd labs/05-training
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: torch 2.16.0, numpy 2.5.5, matplotlib 3.11.2, datasets 5.2.0. Each lab also installs `flab`, the shared helpers in `common/`.

On Linux, `uv sync` installs the CPU-only build of torch from PyTorch's own index, so Tier 0 doesn't download several GB of CUDA libraries; on a Linux machine with an NVIDIA GPU, the GPU-tier setup (not written yet) installs the CUDA build of torch.

Code the course points to as a reference (read or cloned, not installed by `uv sync`): huggingface/picotron (installed from a clone; not on PyPI); KellerJordan/Muon (the reference to check my Muon against); the Ultra-Scale Playbook's memory figures.

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1 and 2: torchtitan 0.5.0, torchao 0.18.0. Their setup scripts are not written yet.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · Memory calculator

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step1`

Check: With mixed-precision AdamW, DDP needs about 16 bytes per parameter before activations (2 for weights, 2 for gradients, 12 for FP32 master weights and two moments). So 8B is about 128 GB per GPU under DDP and about 16 GB per GPU under ZeRO-3 on 8 GPUs.

#### Step 2 · Read the parallelism code

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step2`

Check: Picotron's README shows a CPU config built with `create_config.py ... --use_cpu`. Step through one forward pass per strategy and note where each one communicates.

#### Step 3 · Muon vs AdamW

Status: not run yet. Needs: Mac with Apple silicon (MPS) or CPU. Run: `./run.sh step3`

Check: Give both optimizers the same number of tuning runs and report it. Muon is meant for the 2D hidden weight matrices; embeddings, the output head and gains stay on AdamW.

### Tier 1 · Small node with 2–4 GPUs

#### Step 4 · FSDP2 vs DDP

Status: not run yet. Needs: one node with 2 to 4 GPUs. Run: `./run.sh step4`

Check: FSDP2 should cut peak memory per GPU compared with DDP at the same batch, and activation checkpointing should cut it further at some cost in tokens/s.

#### Step 5 · Float8

Status: not run yet. Needs: 2 to 4 H100s. Run: `./run.sh step5`

Check: The Float8 loss curve should track BF16 closely; a curve that drifts apart early points to a scaling or config problem, not a real effect.

#### Step 6 · Profile one step

Status: not run yet. Needs: one node with 2 to 4 GPUs. Run: `./run.sh step6`

Check: In the trace, look for all-gather and reduce-scatter kernels on a separate stream running under compute kernels. Gaps where the GPU waits on them are the overlap you lost.

#### Step 7 · Report MFU

Status: not run yet. Needs: one node with 2 to 4 GPUs. Run: `./run.sh step7`

Check: MFU = achieved model FLOPs per second ÷ peak FLOPs. Count about 6 × parameters FLOPs per token for a forward and backward pass, plus attention.

### Tier 2 · One 8×H100 node

#### Step 8 · Layout sweep

Status: not run yet. Needs: one 8×H100 node. Run: `./run.sh step8`

#### Step 9 · Long context

Status: not run yet. Needs: one 8×H100 node. Run: `./run.sh step9`

#### Step 10 · MoE

Status: not run yet. Needs: one 8×H100 node. Run: `./run.sh step10`

#### Step 11 · Failure drill

Status: not run yet. Needs: one 8×H100 node. Run: `./run.sh step11`

Check: Measure from the kill to the first new step completed, and include the work redone since the last checkpoint.

## Lab checks

The course's success criteria for the whole lab. None is met yet.

- [ ] Your memory calculator lands within 15% of measured peak memory.
- [ ] For each layout, you can explain its MFU in terms of which collective it waits on.
- [ ] You can choose a layout for a given model and node with a communication argument, before measuring.
- [ ] Your Muon result is stated with its tuning budget and compared honestly with the 1.1–1.4× fair-comparison range.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are none yet.

## Results

None yet. Result files from real runs will go in `results/`, each with the date, hardware, OS, Python version and package versions.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 09
- TinyStories: https://huggingface.co/datasets/roneneldan/TinyStories
- Nsight Systems: https://developer.nvidia.com/nsight-systems
- picotron: https://github.com/huggingface/picotron
- playbook: https://huggingface.co/spaces/nanotron/ultrascale-playbook
- Muon: https://github.com/KellerJordan/Muon
- TorchTitan: https://github.com/pytorch/torchtitan
