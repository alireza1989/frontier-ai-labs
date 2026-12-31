# Lab 05 · Scale one run from 1 GPU to 8 and account for every millisecond

Course chapter 09, "Splitting one model across many GPUs", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `training`.

This lab builds a memory calculator for training under DDP, ZeRO and tensor parallelism, reads how picotron splits a model across devices, and compares a hand-written Muon optimizer with AdamW. On a node with several GPUs it trains a Llama-3.2-1B-shaped model under DDP and FSDP2, with and without activation checkpointing and Float8, and explains each layout's throughput by the communication it waits on.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

- Tier 0 (steps 1 to 3) is written and ran on my Mac (M1 Pro, 16 GB) on 25 December 2026. Every check passed. The results are in `results/` and below, and my notes on picotron's code are in [picotron_notes.md](picotron_notes.md).
- In step 2, the 8-process run sometimes aborts inside gloo on macOS; the step retries it once. Step 3's Muon speedup is above the course's fair-comparison range, and I say below why I don't trust it as a measure of Muon.
- Tier 1 (steps 4 to 7) is written and not run yet. It needs one node with 2 to 4 NVIDIA GPUs; I wrote it for 2 H100s on a Google Cloud spot machine. It uses my own small training loop on FSDP2, DDP and torchao's Float8 instead of TorchTitan, because TorchTitan 0.5.0 has no Float8 that runs on an H100 (see the Tier 1 section). It has run on my Mac only as a CPU dry run, which checks the code path and gives no numbers.
- Tier 2 (steps 8 to 11) is not written yet. It needs an 8×H100 node.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | Any laptop. MPS helps for the Muon comparison. | $0, 6–8 h |
| Tier 1 | One node with 2 to 4 GPUs (H100s for the Float8 step). Written for 2 H100s (`a3-highgpu-2g`). | 3–5 h, $25–60 |
| Tier 2 | One 8×H100 node. | 3–4 h, about $140–200 |

The time estimates are the course's, for a reader writing the code. How long my runs took is under each step.

Without a Mac, step 3 can run on the CPU (`--device cpu`), which I haven't timed at full size, or on CUDA (`--device cuda`), which I haven't run at all and which needs a CUDA build of torch in place of the CPU-only one `uv sync` installs on Linux (see Setup).

## Setup

```bash
cd labs/05-training
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: torch 2.16.0, numpy 2.5.5, matplotlib 3.11.2, datasets 5.2.0, huggingface-hub 2.8.0, pyarrow 27.0.0, transformers 5.27.1 and safetensors 0.8.0 (the last two for picotron). Each lab also installs `flab`, the shared helpers in `common/`. The tests also install Keller Jordan's reference Muon from GitHub at a pinned commit, to check my Muon against.

On Linux, `uv sync` installs the CPU-only build of torch from PyTorch's own index, so Tier 0 doesn't download several GB of CUDA libraries. Tier 1 has its own environment with the CUDA build (below).

Steps 2 and 3 download what they need the first time they run, each pinned to a commit, so they need a network connection:

- Step 2: picotron's source (3 MB) into `vendor/`, which git ignores, and the files of SmolLM-360M-Instruct that picotron reads (727 MB, nearly all of it the checkpoint).
- Steps 2 and 3: TinyStories' validation file (10 MB). Step 3 also downloads one of its four training files (249 MB).

The Hugging Face files go to the usual Hugging Face cache (`~/.cache/huggingface`), so a second run downloads nothing.

picotron is not installed with `pip install -e`, as the brief says, because its pinned requirements can't be installed on a Mac or on Python 3.12. Step 2 runs it from the downloaded source with this lab's packages instead; NOTES.md has the details and the six small fixes that needed.

Tier 1 runs on rented GPUs in its own environment, `tier1/` (Linux only): torch 2.16.0 from PyPI, which on Linux is the CUDA 13 build with NCCL, torchao 0.18.0, tokenizers 0.23.3, huggingface-hub 2.8.0, pyarrow 27.0.0, numpy 2.5.5 and matplotlib 3.11.2, pinned in `tier1/pyproject.toml` and `tier1/uv.lock`. `run.sh` runs the Tier 1 steps with `uv run --project tier1`, which installs it the first time. The course also pins torchtitan 0.5.0, which this lab doesn't use (see the Tier 1 section). The main environment's test dependencies include torchao 0.18.0 too, so the CPU tests can check the Float8 conversion. Tier 2's setup is not written yet.

## Starter and solution

There are two copies of the code. `solution/` is complete. `starter/` is the same code with the core logic of each function replaced by `raise NotImplementedError("TODO: ...")`; each function's docstring says what to write. The starter imports and runs, and each step stops at the first TODO it reaches.

| File | What it holds | Functions left as TODO in the starter |
|---|---|---|
| `memory.py` | Step 1: parameter counts, bytes per GPU for each layout, activation memory | `matrix_params`, `norm_params`, `params_per_gpu`, `static_bytes`, `activation_bytes` |
| `playbook_figures.py` | Step 1: the bar heights in the Ultra-Scale Playbook's memory charts, to check against | none |
| `muon.py` | Step 3: Newton–Schulz orthogonalisation and the Muon optimizer | `newton_schulz`, `Muon.step`, `split_params` |
| `gpt.py`, `data.py`, `train.py` | Step 3: a small GPT that reads bytes, TinyStories as bytes, and the training loop | none |
| `byte_baselines.py` | Step 3: how well byte frequencies, and the byte before, predict TinyStories | none |
| `picotron_launch.py` | Step 2: runs picotron in each process and records every collective it calls | none |
| `step1.py`, `step2.py`, `step3.py` | Run a step: print a table, check it, write the result files | none |
| `parallel.py` | Tier 1: the three layouts (DDP, FSDP2 replicating, FSDP2 sharding), activation checkpointing and Float8 | `apply_activation_checkpointing`, `is_float8_target`, `apply_float8`, `apply_fsdp` |
| `step4.py` | Step 4: the six runs, the checks, and step 1's calculator against the measured peak | `predicted_peak_bytes` |
| `traces.py` | Step 6: reads profiler traces and splits each collective's time into hidden and exposed | `covered` |
| `flops.py` | Step 7: model FLOPs per token, MFU, datasheet peaks, bytes per collective | `flops_per_token`, `mfu` |
| `llama.py`, `tokens.py`, `trainer.py`, `runs.py`, `nccl_bench.py` | Tier 1: the Llama-style model, the tokenized TinyStories, the distributed training run, starting runs and skipping finished ones, the NCCL bandwidth test | none |
| `step5.py`, `step6.py`, `step7.py` | Run a Tier 1 step | none |

Step 2 has no TODOs: its deliverable is reading picotron's code and writing notes on it, and `picotron_launch.py` is the tool that makes the reading concrete. `solution/shims/` holds stand-ins for two packages picotron imports but the CPU path never uses (flash_attn and wandb); the starter uses the same folder.

`./run.sh <step>` and `./run.sh test` use `solution/`. Put `FLAB_CODE=starter` in front to use your code in `starter/` instead:

```bash
FLAB_CODE=starter ./run.sh step1   # runs starter/step1.py until it reaches a TODO
FLAB_CODE=starter ./run.sh test    # runs the same tests against your code
```

Runs of the starter write to `outputs/starter/`, which git ignores, so they never overwrite the committed results.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own; the tests in `tests/` turn them into asserts where they can.

### Tier 0 · Laptop

#### Step 1 · Memory calculator

Status: ran on 25 December 2026 on an M1 Pro (CPU), in under a second. Run: `./run.sh step1`

Check: With mixed-precision AdamW, DDP needs about 16 bytes per parameter before activations (2 for weights, 2 for gradients, 12 for FP32 master weights and two moments). So 8B is about 128 GB per GPU under DDP and about 16 GB per GPU under ZeRO-3 on 8 GPUs.

What it does: `solution/memory.py` counts the parameters of Llama-3.2-1B, Llama-3.1-8B and Llama-3.1-70B from their shapes, and works out the memory each GPU needs for weights, gradients, optimizer state and activations under six layouts on 8 GPUs:

- **DDP**: every GPU holds everything.
- **ZeRO-1, 2 and 3**: the 8 GPUs split the optimizer state (stage 1), then the gradients too (stage 2), then the weights too (stage 3).
- **TP=8**: tensor parallelism splits every weight matrix 8 ways. The norm weights stay whole on every GPU. Activations shrink, but not all of them: what is stored around the layer norms and dropouts, and the input to the first matrix multiply of each block, is still full size on every GPU.
- **TP=8 + SP**: sequence parallelism also splits those along the sequence, so all activations shrink 8 ways.

Mixed-precision AdamW keeps 16 bytes per parameter: BF16 weights (2) and gradients (2), plus an FP32 master copy of the weights (4) and AdamW's two FP32 moments (8). A test checks the 8 against the state `torch.optim.AdamW` really allocates. Activation memory uses the formulas of Korthikanti et al. (2022) for one 4,096-token sequence per GPU: 34 × sequence × hidden bytes per layer with selective recomputation, which is what the chart and table show, plus the no-recomputation and full-recomputation numbers for comparison. The parameter counts match the Hub's own counts for all three models exactly (a test checks them).

Result (`results/step1_memory.json`, `results/step1_memory_per_gpu.png`), in GB (10⁹ bytes) per GPU:

![Training memory per GPU for three Llama models under six layouts](results/step1_memory_per_gpu.png)

| Model | Layout | Weights | Gradients | Optimizer state | Activations, selective | Total | Activations, no recompute | Activations, full recompute |
|---|---|---|---|---|---|---|---|---|
| Llama-3.2-1B | DDP | 2.5 | 2.5 | 14.8 | 4.6 | 24.3 | 47.5 | 0.27 |
| Llama-3.2-1B | ZeRO-1 | 2.5 | 2.5 | 1.9 | 4.6 | 11.4 | 47.5 | 0.27 |
| Llama-3.2-1B | ZeRO-2 | 2.5 | 0.3 | 1.9 | 4.6 | 9.2 | 47.5 | 0.27 |
| Llama-3.2-1B | ZeRO-3 | 0.3 | 0.3 | 1.9 | 4.6 | 7.0 | 47.5 | 0.27 |
| Llama-3.2-1B | TP=8 | 0.3 | 0.3 | 1.9 | 1.7 | 4.2 | 7.1 | 0.27 |
| Llama-3.2-1B | TP=8 + SP | 0.3 | 0.3 | 1.9 | 0.6 | 3.0 | 5.9 | 0.03 |
| Llama-3.1-8B | DDP | 16.1 | 16.1 | 96.4 | 18.3 | 146.7 | 104.2 | 1.07 |
| Llama-3.1-8B | ZeRO-1 | 16.1 | 16.1 | 12.0 | 18.3 | 62.4 | 104.2 | 1.07 |
| Llama-3.1-8B | ZeRO-2 | 16.1 | 2.0 | 12.0 | 18.3 | 48.4 | 104.2 | 1.07 |
| Llama-3.1-8B | ZeRO-3 | 2.0 | 2.0 | 12.0 | 18.3 | 34.3 | 104.2 | 1.07 |
| Llama-3.1-8B | TP=8 | 2.0 | 2.0 | 12.0 | 7.0 | 23.0 | 17.7 | 1.07 |
| Llama-3.1-8B | TP=8 + SP | 2.0 | 2.0 | 12.0 | 2.3 | 18.3 | 13.0 | 0.13 |
| Llama-3.1-70B | DDP | 141.1 | 141.1 | 846.6 | 91.3 | 1220.1 | 520.8 | 5.37 |
| Llama-3.1-70B | ZeRO-1 | 141.1 | 141.1 | 105.8 | 91.3 | 479.3 | 520.8 | 5.37 |
| Llama-3.1-70B | ZeRO-2 | 141.1 | 17.6 | 105.8 | 91.3 | 355.8 | 520.8 | 5.37 |
| Llama-3.1-70B | ZeRO-3 | 17.6 | 17.6 | 105.8 | 91.3 | 232.4 | 520.8 | 5.37 |
| Llama-3.1-70B | TP=8 | 17.6 | 17.6 | 105.8 | 34.9 | 176.0 | 88.6 | 5.37 |
| Llama-3.1-70B | TP=8 + SP | 17.6 | 17.6 | 105.8 | 11.4 | 152.5 | 65.1 | 0.67 |

The course's check passed: 16 bytes per parameter, and Llama-3.1-8B needs 128.5 GB per GPU under DDP and 16.1 GB under ZeRO-3 on 8 GPUs, before activations.

A second check compares the calculator with the memory charts in Hugging Face's [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook), whose bar heights I copied from the chart files at a pinned commit into `solution/playbook_figures.py`. All 11 panels match within 0.3%. The largest gap is in the ZeRO chart, which puts the 8B model's BF16 weights at 15 GiB where the exact figure is 14.96. To match, the calculator has to use the playbook's own assumptions, which differ from the course's in one place: the charts count 12 bytes per parameter, with no FP32 master copy of the weights, while the playbook's text and its interactive widget count 16. Step 1's table uses the course's 16; only the playbook check uses 12. The charts also use GiB rather than GB.

What this shows: under DDP the optimizer state, not the weights, is most of the memory: 96 of 147 GB for the 8B model. ZeRO-1 removes most of that by splitting the state 8 ways, which is why it brings the 8B model under 80 GB on its own. Activations don't shrink under ZeRO at all, because each GPU still processes its own full sequence; tensor parallelism is what cuts them, and sequence parallelism is needed to cut all of them. The 70B model doesn't fit on 8 GPUs of 80 GB under any layout: even split evenly 8 ways, its 16 bytes per parameter come to 141 GB per GPU before activations. It needs at least 16 GPUs.

What it leaves out: the activation formulas count a GPT-3-style layer (an MLP four times as wide as the model, GELU, LayerNorm and dropout), and Llama's layers differ (a SwiGLU MLP 3.5 times as wide, RMSNorm, no dropout), so for these models they are an estimate. Matching the playbook doesn't test them, because the playbook uses the same formulas. Also left out are temporary buffers (gradient buckets, all-gather buffers), memory fragmentation, the CUDA context and the logits of the output layer, which for Llama-3's 128k vocabulary are large at long sequences. Pipeline parallelism isn't modelled. The course's lab check compares the calculator with measured peak memory within 15%; that needs a GPU, in Tier 1.

#### Step 2 · Read the parallelism code

Status: ran on 25 December 2026 on an M1 Pro (CPU, gloo backend), in 1.7 minutes. Run: `./run.sh step2`

Check: Picotron's README shows a CPU config built with `create_config.py ... --use_cpu`. Step through one forward pass per strategy and note where each one communicates.

The deliverable of this step is my reading notes, [picotron_notes.md](picotron_notes.md): how picotron lays out ranks, and where DP, TP and PP each communicate, with links to the lines at the commit I read.

What it does: `solution/step2.py` downloads picotron at a pinned commit, builds a config for each layout with picotron's own `create_config.py --use_cpu`, as its README does, and trains 3 steps with `torchrun` under four layouts: DP=2, TP=2, PP=2 (with the 1F1B schedule) and all three at once on 8 processes. The model is SmolLM-360M's shape cut to 4 layers, trained from random weights on TinyStories, with 2 micro-batches of 4 sequences of 128 tokens per step.

To see the communication rather than only read about it, each process starts through `solution/picotron_launch.py`. It wraps the `torch.distributed` calls picotron makes and records, for each call, the training step, whether it came from the forward pass, the backward pass or the optimizer step, the line in picotron that made it and the two lines that called that, and the tensor shapes. The step prints a summary of training step 2 for rank 0 and for the first rank of the last pipeline stage, and saves every call of every rank in the result file.

Running picotron needed six small fixes, all in the launcher and none in picotron's files: picotron's CPU path still calls CUDA in two places, transformers 5 renamed two things it uses, and it imports flash_attn and wandb even when it doesn't use them. NOTES.md lists them. On my Mac, torchrun also needed `--local-addr=127.0.0.1` and gloo needed `GLOO_SOCKET_IFNAME`, because this machine's hostname doesn't resolve.

Result (`results/step2_communication.json`; the training logs are in `outputs/step2-runs/`, which git ignores):

| Layout | Processes | Loss at steps 1, 2, 3 | Communication in one training step, per rank |
|---|---|---|---|
| DP=2 | 2 | 10.93, 10.26, 9.49 | backward: 11 all-reduces of gradient buckets, 532 MB in all, only in the last micro-batch |
| TP=2 | 2 | 10.94, 10.12, 9.40 | forward: 18 all-reduces of 2 MB activations and 2 all-gathers of 50 MB logits; backward: 42 all-reduces of 2 MB |
| PP=2 | 2 | 10.98, 10.30, 9.71 | 3 point-to-point transfers per stage, 4 tensors of 2 MB across the boundary in all |
| DP=2 TP=2 PP=2 | 8 | 10.88, 10.10, 9.32 | each kind above, within its own group; picotron_notes.md has the details |

The check passed: every layout trained its 3 steps, and each first loss is within 1 nat of ln 49,152 = 10.80, as it should be from random weights.

What this shows: data parallelism communicates once per step, in big buckets that overlap the backward pass. Tensor parallelism communicates inside every layer, in both passes, on the critical path: about 118 MB of all-reduces per step here, against the 8 MB that pipeline parallelism sends between stages. picotron's TP also all-reduces the input gradient separately for each of q, k, v, gate and up, 5 times per layer where Megatron-LM's fused layers need 2. The notes go through each of these with the trace.

What it leaves out, and one problem: the timings on a CPU with gloo say nothing about GPUs, so the step doesn't report them. Context parallelism and picotron's other pipeline schedule (all forward, then all backward) were not run. The 8-process layout sometimes aborts inside gloo (`Unexpected opcode` in gloo's libuv transport, the only one torch has on macOS). It happened on the first attempt of the final run, and once before that. Step 2 runs a layout once more when that error appears and records the failed attempt in the result file. I haven't found the cause (see NOTES.md).

#### Step 3 · Muon vs AdamW

Status: ran on 25 December 2026 on an M1 Pro, on MPS, in 64 minutes. Not run at full size on the CPU or on CUDA. Run: `./run.sh step3` (it uses CUDA or MPS when there is one; add `--device cpu`, `mps` or `cuda` to choose)

Check: Give both optimizers the same number of tuning runs and report it. Muon is meant for the 2D hidden weight matrices; embeddings, the output head and gains stay on AdamW.

What it does: `solution/muon.py` is my Muon, written from the description in Keller Jordan's [Muon repository](https://github.com/KellerJordan/Muon): Nesterov momentum, then five Newton–Schulz iterations in bfloat16 that push the update's singular values towards 1, then a scale of √(rows / columns) for tall matrices. The tests check that it takes exactly the same steps as the reference `SingleDeviceMuon`.

Both optimizers train the same small GPT (`solution/gpt.py`): 6 layers, width 384, 6 heads, 11.0 million parameters. It reads raw UTF-8 bytes, so there is no tokenizer to download and the vocabulary is 256. The data is the first 60 MB of one TinyStories training file, in random 512-byte windows, 16 per step (8,192 bytes); the validation loss is measured on 64 fixed 512-byte windows from the validation file, in nats per byte. Every run starts from the same weights and sees the same batches, warms up linearly over the first 5% of its steps and then decays linearly to zero, and uses no weight decay. AdamW uses betas (0.9, 0.95).

Muon only trains matrices, and it is meant for the hidden ones. `split_params` gives Muon the 24 weight matrices inside the transformer blocks (10.6 million parameters) and leaves the token and position embeddings, the output head and the 13 norm gains (0.4 million) to an AdamW at a tenth of Muon's learning rate. The step checks the split and prints it.

The tuning budget is the same for both: 4 learning rates each, a factor of 2 apart, for 1,000 steps. The best of each is then run again for 500 and 2,000 steps (the 1,000-step run is reused). That is 6 runs and 6,500 training steps per optimizer. The speedup compares the steps each needs to reach the weaker optimizer's 2,000-step loss, reading Muon's steps off its 500, 1,000 and 2,000-step runs (interpolated in log steps).

Result (`results/step3_muon_vs_adamw_mps.json`, `results/step3_muon_vs_adamw_mps.png`):

![Validation loss of AdamW and Muon](results/step3_muon_vs_adamw_mps.png)

Tuning runs, final validation loss after 1,000 steps:

| AdamW learning rate | 0.0005 | 0.001 | 0.002 | 0.004 |
|---|---|---|---|---|
| Final loss | 1.240 | **1.086** | 1.160 | 2.206 |

| Muon learning rate | 0.005 | 0.01 | 0.02 | 0.04 |
|---|---|---|---|---|
| Final loss | 0.845 | 0.775 | **0.755** | 0.861 |

Neither best learning rate is at the edge of its grid. Runs at the best learning rate:

| | 500 steps | 1,000 steps | 2,000 steps | Time per step |
|---|---|---|---|---|
| AdamW, lr 0.001 | 1.902 | 1.086 | 0.786 | 264 ms |
| Muon, lr 0.02 | 0.971 | 0.755 | 0.662 | 327 ms |

Both checks passed: both optimizers had 4 tuning runs of 1,000 steps and the same 2 extra runs, and Muon trained only the hidden matrices. After the run I made the first check stricter: it now counts the runs saved in the result and checks that each one reached its last step, where before it only compared the two learning-rate grids. A test runs the new check on the saved result, and it passes.

Muon reached AdamW's 2,000-step loss (0.786) in about 906 steps: 2.2 times fewer steps. Each Muon step took 24% longer on MPS, so in wall-clock time the speedup is 1.8 times. Both are well above the 1.1 to 1.4 times the course gives for a fair comparison.

I don't read this as Muon being twice as good. Several things about this setup favour Muon, and I tuned only the learning rate:

- Much of the gap opens in the first few hundred steps. Every AdamW run sits near 2.3 nats per byte for its first 200 steps or more, and the run at 0.004 never gets off it. That is what a model scores by predicting each byte from the byte before it and nothing more: 2.295 nats per byte on this data, against 3.068 from byte frequencies alone (`uv run python -m solution.byte_baselines` fits both on the training bytes and scores them on the validation bytes; `results/step3_byte_baselines.json`). Muon's runs are off it before step 200: in the 2,000-step runs the losses at step 200 are 1.43 for Muon and 2.26 for AdamW. After that AdamW gains back ground. From step 1,000 to step 2,000, AdamW's loss falls by 0.25 and Muon's by 0.13.
- The same plateau explains why AdamW's 500-step run ends at 1.90, worse than its 2,000-step run was at step 500 (1.40): its learning rate is already decaying before it gets off the plateau.
- AdamW's betas, epsilon, warm-up length and weight decay stayed at one setting. A longer warm-up or a different β2 might get AdamW off the plateau sooner. I haven't tested that.
- The model is small (11 million parameters) and the runs are short (at most 2,000 steps, 16 million bytes). The course's 1.1 to 1.4 range comes from comparisons against well-tuned AdamW at larger scale, and I have run nothing at that scale.
- Each run has one seed, so I can't say how much of the gap is noise.

### Tier 1 · Small node with 2–4 GPUs

Status: written, not run yet. Needs: one Linux node with 2 to 4 NVIDIA GPUs; I wrote it for 2 H100s. None of the numbers below exist yet; every Tier 1 step says `Status: not run yet`. What I have run is the code path: all four steps finish on my Mac with `--device cpu` and `FLAB_SMALL=1` (two CPU processes, gloo, a tiny model, no torch.compile, Float8 emulated), and the CPU tests check the distributed logic (see Tests). Nothing has run on a GPU, so torch.compile on CUDA, NCCL, the real FP8 matrix multiplies, the CUDA profiler trace and the memory numbers are all untested.

**What Tier 1 does.** It trains the same Llama-style model, with exactly the shape of Llama-3.2-1B (1,235,814,400 parameters, step 1's calculator applies to it directly), under three layouts, with and without activation checkpointing, then with Float8, then under the profiler, and turns the throughput of each run into MFU. Each step's runs are started by torchrun on every GPU of the node.

**The machine I chose: 2 H100s (`a3-highgpu-2g`, spot only, $13.18 an hour).** Three reasons:

- An L4 has 24 GB. Llama-3.2-1B under DDP needs about 20 GB per GPU for weights, gradients and AdamW state alone (16 bytes per parameter, step 1), before activations, the logits and DDP's own buffers, so the DDP runs would not fit and the comparison "at the same batch" could not be made at 1B. A smaller model would fit, but the brief asks for 1B to 3B.
- An A100 has no FP8, so step 5 can't run on one.
- 2 GPUs are enough for every check in Tier 1, and the code uses every GPU it finds, so `a3-highgpu-4g` ($26.36 an hour) works the same with stronger sharding.

**Time and cost.** My estimate, not a measurement: about 1 to 1.5 machine-hours with setup and the smoke run, so about $13 to $20 at the spot list price in `gpu/README.md`. The steps themselves should take under an hour: step 4 is six runs of 30 steps, step 5 three runs of 1,000 steps, step 6 two runs of 10 steps and a bandwidth test, and each run includes starting the processes and compiling the model.

**Why not TorchTitan.** The brief runs these steps with TorchTitan. I wrote a small training loop instead, on the PyTorch APIs TorchTitan is built on (`fully_shard` and torchao's Float8 training) plus PyTorch's `DistributedDataParallel`, because TorchTitan 0.5.0, the version the course names, can't do step 5 on an H100: its only low-precision training is MXFP8 and NVFP4 (the four classes in [config/transform/quantization.py at v0.5.0](https://github.com/pytorch/torchtitan/blob/v0.5.0/torchtitan/config/transform/quantization.py), and [torchtitan/quantization](https://github.com/pytorch/torchtitan/tree/v0.5.0/torchtitan/quantization)), and torchao's MXFP8 kernels need a Blackwell GPU (`is_sm_at_least_100()` in [torchao/prototype/mx_formats/kernels.py at v0.18.0](https://github.com/pytorch/ao/blob/v0.18.0/torchao/prototype/mx_formats/kernels.py)). The tensorwise and rowwise Float8 that runs on an H100 is still in torchao 0.18.0 (`torchao.float8`), and that is what step 5 uses. TorchTitan's README also installs a PyTorch nightly, where the rest of this lab pins torch 2.16.0. NOTES.md has the details. A side effect: the loop, the layouts and the model are three files (`trainer.py`, `parallel.py`, `llama.py`, about 700 lines with their docstrings), which is easier to read than a framework.

**The three layouts.** `parallel.py` builds each one:

- `ddp`: PyTorch's DistributedDataParallel, with float32 weights and bfloat16 autocast, all-reducing float32 gradients in buckets during the backward pass.
- `replicate`: FSDP2 on a mesh of shape (GPUs, 1). FSDP2 treats a 2D mesh as hybrid sharding, and with a shard dimension of size 1 nothing is sharded: every GPU holds everything and gradients are all-reduced, as in DDP. This is how TorchTitan 0.5.0 runs what it calls DDP ([parallelism.py](https://github.com/pytorch/torchtitan/blob/v0.5.0/torchtitan/config/parallelism.py), `data_parallel_replicate_degree`). It uses FSDP2's mixed precision: bfloat16 copies of the weights for compute, float32 for storage and for the gradient reduction.
- `fsdp`: FSDP2 on a 1D mesh of all GPUs. Each GPU keeps 1/N of the weights, gradients and optimizer state, all-gathers each block's weights before it runs and reduce-scatters its gradients after its backward pass.

`replicate` against `fsdp` shows what sharding alone changes. `ddp` against `replicate` shows what the two mixed-precision schemes change: DDP with autocast keeps the residual stream in float32 and caches a bfloat16 copy of each weight, FSDP2 runs everything in bfloat16.

**Data.** TinyStories (the same pinned file as step 3), tokenized with GPT-2's tokenizer, because Llama 3's own tokenizer needs an accepted licence on Hugging Face. The model keeps Llama-3.2-1B's 128,256-token vocabulary so its memory and FLOPs are those of the real model; ids above 50,256 never appear in the input. `./run.sh data` downloads and tokenizes the first 60 million training tokens and 2 million validation tokens into `outputs/tokens/` (about a minute, I expect). Every step reads the same random 2,048-token windows: their positions depend only on the step number, so every layout and every GPU count sees the same batches.

**Settings shared by every run** (`solution/runs.py`): 4 sequences of 2,048 tokens per GPU per step (16,384 tokens per step on 2 GPUs), AdamW (betas 0.9 and 0.95, weight decay 0.1), a learning rate of 3e-4 with linear warm-up and cosine decay to a tenth, gradient clipping at 1.0, and `torch.compile` on each block, as TorchTitan does. The loss is computed in float32 on bfloat16 logits.

**Spot machines.** No run is long enough to need checkpoints: the longest, in step 5, should take a few minutes. A run writes its `record.json` only when it finishes. When a step starts, it skips every run whose record exists with the same settings, so after a reclaimed machine is started again, `./run.sh tier1` carries on and redoes only the run that was cut off, from its first step. Creating the machine with `TERMINATION_ACTION=STOP` keeps the disk, the token files and the compiled-kernel cache (`outputs/`) when Google takes it back.

**Running it.** From the repo root on my machine:

```bash
TERMINATION_ACTION=STOP gpu/gcp.sh create lab05 a3-highgpu-2g us-central1-a
gpu/gcp.sh setup lab05                         # copies the committed code, installs uv
                                               # (if it reboots the machine, run it again)
gpu/gcp.sh run lab05 05-training tier1-smoke   # data, then steps 4 to 7 with a tiny model
gpu/gcp.sh log lab05 05-training               # wait until it prints "wrote ...step7_mfu.json"
gpu/gcp.sh run lab05 05-training tier1         # data, then steps 4 to 7 at full size
gpu/gcp.sh log lab05 05-training
gpu/gcp.sh fetch lab05 05-training             # copies results/ back
gpu/gcp.sh delete lab05
```

If the machine is reclaimed, `gpu/gcp.sh start lab05` and the same `run ... tier1` again. No Hugging Face token is needed: TinyStories and GPT-2's tokenizer are public.

`./run.sh tier1-smoke` sets `FLAB_SMALL=1`: a model with 4 layers and a width of 256, 256-token sequences and a few steps, on the real GPUs with NCCL, torch.compile, real FP8 and the CUDA profiler. Its files go to `outputs/solution-small/` and `outputs/runs-small/`, not `results/`. `./run.sh tier1` then runs `./run.sh data`, steps 4, 5 and 6 in the tier1 environment, and step 7. Each step appends what it prints to `results/<step>.log`, with the machine's home folder and the repo's path replaced by `<home>` and `<repo>`. The training runs themselves keep their records in `outputs/runs/<run>/record.json`; the result files of the steps copy what they need from them.

Steps 4 to 6 also take `--device cpu`: a dry run of the step's code with 2 CPU processes. On a laptop, `FLAB_SMALL=1 uv run python -m solution.tokens`, then `FLAB_SMALL=1 uv run python -m solution.step4 --device cpu` (and `step5`, `step6`, then `step7`), which is how I checked the code. Its numbers mean nothing.

#### Step 4 · FSDP2 vs DDP

Status: not run yet. Needs: one Linux node with 2 to 4 NVIDIA GPUs (written for 2 H100s). Run: `./run.sh step4`

Check: FSDP2 should cut peak memory per GPU compared with DDP at the same batch, and activation checkpointing should cut it further at some cost in tokens/s.

What it does: six runs of 30 steps each: `ddp`, `replicate` and `fsdp`, each without activation checkpointing and with full checkpointing (each block keeps only its input and runs its forward pass again during the backward pass). The last 20 steps are measured: tokens per second from the median step time (CUDA events between steps, so the GPU never waits for the timer) and the peak memory each GPU allocated (`torch.cuda.max_memory_allocated`, reset when the measured steps start). It writes `step4_fsdp_vs_ddp.json` and a chart of memory and throughput, `step4_fsdp_vs_ddp.png`.

The step checks the course's three claims for every pair: `fsdp` below `ddp` and below `replicate` in memory, with and without checkpointing, and checkpointing below no checkpointing in memory and in tokens per second, for each layout. A test asserts them on the committed result.

It also checks the lab's first success criterion, the calculator within 15% of the measured peak. The prediction (`predicted_peak_bytes`) takes step 1's calculator as it is (16 bytes per parameter, split 2 ways for `fsdp`; selective-recomputation activations without checkpointing, because FlashAttention keeps no attention scores; the full-recomputation figure plus one block with checkpointing) and adds the one big thing step 1 leaves out: the logits, 4 x 2,048 x 128,256 values per GPU, which I count at 10 bytes each (bfloat16 logits, their float32 copy and the float32 log-softmax). The step records the ratio for every run; whether it lands within 15% is a result, not something the code assumes. What the prediction still leaves out: DDP's bfloat16 weight copies under autocast, FSDP2's buffers for the gathered block, the CUDA context and allocator overhead, and that a Llama block's activations differ from the GPT-3 block that the formulas count.

#### Step 5 · Float8

Status: not run yet. Needs: 2 to 4 GPUs with FP8 (written for 2 H100s; an L4 also has FP8, an A100 does not). Run: `./run.sh step5`

Check: The Float8 loss curve should track BF16 closely; a curve that drifts apart early points to a scaling or config problem, not a real effect.

What it does: three runs of 1,000 steps (about 16 million tokens each), all `fsdp` without checkpointing, on the same batches, with the validation loss every 50 steps:

- `bf16`: the reference.
- `float8`: torchao's `Float8Linear` with tensorwise dynamic scaling in place of every linear layer inside the blocks (7 per block), with the weights all-gathered in FP8 and their scales computed once after each optimizer step (`precompute_float8_dynamic_scale_for_fsdp`). The output head stays in bfloat16: it is the embedding matrix, and the last layer is usually kept in higher precision. `torch.compile` is on for both runs; Float8 without it would be slower than bfloat16.
- `bf16 seed 1`: bfloat16 again with other initial weights, to see how far two bfloat16 runs drift apart by chance.

"Tracks closely" needs a number, so I set one before the run: after the 100 warm-up steps, the mean gap between the Float8 and bfloat16 training curves (each a 20-step moving average) must be at most twice the mean gap between the two bfloat16 runs plus 0.01 nats, and the same for the last validation loss. It's my threshold, not the course's. The step also reports the largest gap and where it happened, since an early drift is what the check warns about, and the ratio of Float8 to bfloat16 tokens per second, which has no pass mark. It writes `step5_float8.json` and `step5_float8.png` (the curves and the gaps).

What it leaves out: one seed per configuration, rowwise scaling and FP8 for the output head.

#### Step 6 · Profile one step

Status: not run yet. Needs: one Linux node with 2 to 4 NVIDIA GPUs. Run: `./run.sh step6`

Check: In the trace, look for all-gather and reduce-scatter kernels on a separate stream running under compute kernels. Gaps where the GPU waits on them are the overlap you lost.

What it does: two runs of 10 steps, `fsdp` and `ddp` without checkpointing, with the PyTorch profiler warming up on step 7 and recording step 8. Every GPU writes its trace to `outputs/runs/profile-<layout>/trace/rank<N>.json.gz` (not committed; each is a few MB to tens of MB, I expect). Open one at https://ui.perfetto.dev: each CUDA stream is a row, and NCCL's kernels (`ncclDevKernel_AllGather_...`, `..._ReduceScatter_...`, `..._AllReduce_...`) sit on their own rows under the compute kernels.

`solution/traces.py` reads the traces. For each kind of collective it adds up the kernels' time and splits it into the part that ran while some compute kernel was running (hidden) and the part that ran alone (exposed). It also reports the step's span, the time any compute kernel ran and the time no kernel ran at all. One thing to keep in mind when reading it: an NCCL kernel starts when it is launched and then waits for the other GPUs, so its time includes waiting for a slower rank. The automated check is that FSDP2's all-gathers and reduce-scatters, and DDP's all-reduces, ran on a stream other than the compute stream. Whether they were hidden is in the numbers, for me to read.

The step then measures the node's NCCL bus bandwidth for all-gather, reduce-scatter and all-reduce at 16 MiB to 1 GiB (`solution/nccl_bench.py`, NCCL's own definition of bus bandwidth), which step 7 needs. It writes `step6_profile.json`.

#### Step 7 · Report MFU

Status: not run yet. Needs: any CPU, once steps 4 to 6 have results. Run: `./run.sh step7`

Check: MFU = achieved model FLOPs per second ÷ peak FLOPs. Count about 6 × parameters FLOPs per token for a forward and backward pass, plus attention.

What it does: for every run of steps 4 and 5 it computes model FLOPs per token by PaLM's count, 6 x the weights in matrix multiplies (the block matrices and the output head, which is the embedding matrix) plus 12 x layers x attention width x sequence length. For Llama-3.2-1B at 2,048 tokens that is 6 x 1,235,746,816 + 805,306,368 = 8,219,787,264, about 8.22 GFLOPs per token (a test checks it). MFU divides the achieved FLOPs per second per GPU by the H100 SXM's dense bfloat16 peak of 989 TFLOP/s from NVIDIA's datasheet. The Float8 run also gets an MFU against the FP8 peak (1,979 TFLOP/s). Checkpointed runs also get HFU, which counts the second forward pass of the blocks, so the gap between MFU and HFU is what checkpointing costs in arithmetic.

To explain the differences, it adds what each layout sends per GPU per step: DDP and `replicate` all-reduce the float32 gradients (2 x (N-1)/N x 4 bytes per parameter), FSDP2 all-gathers the bfloat16 weights twice (forward and backward; the root unit once) and reduce-scatters the float32 gradients. On 2 GPUs that is 4.94 GB per GPU per step for DDP and 4.68 GB for FSDP2 (2.21 GB of all-gathers, 2.47 GB of reduce-scatters), by this arithmetic, not measured. So on 2 GPUs FSDP2 sends no more than DDP; the difference is that its pieces are smaller and each all-gather has to finish before its block can run, where DDP's all-reduce only has to finish before the optimizer step. It converts those bytes to time at step 6's measured bus bandwidth and puts them next to step 6's exposed communication. It writes `step7_mfu.json`. The explanation itself I'll write here once the numbers exist.

#### What Tier 1 doesn't do, and what isn't tested

- Nothing in Tier 1 has run on a GPU. The CPU tests and the CPU dry run check the logic, not CUDA, NCCL, FP8 kernels or torch.compile on a GPU.
- One model size (1B) and one batch shape. The brief allows up to 3B; with 80 GB per GPU, 3B under DDP would need a smaller batch than the other layouts.
- One run per configuration in step 4 and one seed per configuration in step 5 (plus the second bfloat16 seed). Run-to-run spread in tokens per second is not measured.
- No HSDP across nodes, tensor parallelism or pipeline parallelism; those are Tier 2.
- No checkpoints of the model: a cut-off run starts again (see Spot machines).
- The memory prediction is step 1's calculator plus my logits term; the parts it leaves out are listed under step 4.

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

The course's success criteria for the whole lab. Tier 0 meets one of them; the other three need GPUs.

- [ ] Your memory calculator lands within 15% of measured peak memory. Step 4 records the ratio for each of its six runs; not run yet.
- [ ] For each layout, you can explain its MFU in terms of which collective it waits on. Steps 6 and 7 collect what the explanation needs; not run yet.
- [ ] You can choose a layout for a given model and node with a communication argument, before measuring. Needs Tier 2 to test the choice.
- [x] Your Muon result is stated with its tuning budget and compared honestly with the 1.1–1.4× fair-comparison range. Step 3: 4 tuning runs each, a 2.2 times speedup in steps and 1.8 in time, above the range, with the reasons I think it is above it.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are 89, they take about 12 seconds on my Mac, and they need no downloads. 5 of them check Tier 1's result files and are skipped until those are committed. Against the starter, the 32 that test the TODO functions fail until you write them (18 for Tier 0, 14 for Tier 1). They check:

- Step 1: the parameter counts against the Hub's counts for the three Llama models; 16 bytes per parameter and the course's 8B numbers; that ZeRO splits what each stage should split and that ZeRO on one GPU is plain training; that TP splits matrices but not norms; the activation formulas; that the calculator reproduces all 11 playbook panels; and that AdamW really keeps 8 bytes of state per parameter.
- Step 2: how the trace of picotron's calls is summarised and labelled, and that the flash_attn and wandb stand-ins import but refuse to run. The tests don't run picotron itself; step 2 does.
- Step 3: that my Newton–Schulz gives exactly the same result as the reference's, and my Muon takes exactly the same steps as the reference `SingleDeviceMuon` over five steps; that Newton–Schulz moves singular values near 1; that only the hidden 2D matrices go to Muon; the learning-rate schedule; the interpolation used for the speedup; the data windows; the byte baselines on data with a known answer; the tuning-budget check, on the saved step 3 result and on copies of it with a run removed or cut short; and that a tiny model learns with both optimizers.
- Tier 1, on the CPU with 2 processes and gloo, in float32: that DDP, FSDP2 replicating and FSDP2 sharding, with and without activation checkpointing, take exactly the same steps (to 1e-5) as one process training on the whole batch, in training and validation loss; that the first loss is near ln(vocabulary); that emulated Float8 runs and stays within 1% of float32; that checkpointing gives the same gradients; that Float8 swaps exactly the 7 linear layers of each block and leaves the tied head alone; and that a run's record has what the steps read.
- Tier 1 arithmetic and bookkeeping: the 1B model's parameter count (1,235,814,400, the same as step 1's); rotary embeddings keep vector lengths and attention is causal; batches depend only on the step and seed; the tokenizer helper's end-of-text markers; the learning-rate schedule; that a finished run with the same settings is skipped and one with other settings is not; FLOPs per token for Llama-3.2-1B against a hand count and the course's 6N rule; HFU's extra forward pass; MFU and the datasheet peaks; the bytes each layout sends; the hidden and exposed time on a made-up trace; step 6's stream check; step 4's memory prediction against step 1's functions and its checks; step 5's moving average and the tracking threshold on curves that track and curves that drift.
- The result files: no home folder, user name, machine name, token or IP address in any result or log, and, once Tier 1's results are committed, the course's checks of steps 4 to 6 and step 7's MFU recomputed from its inputs.
- That every starter module imports.

## Results

Every file in `results/` comes from a real run and records the date, hardware, OS, Python version and package versions.

| File | From |
|---|---|
| `step1_memory.json`, `step1_memory_per_gpu.png` | Step 1 |
| `step2_communication.json` | Step 2 |
| `step3_muon_vs_adamw_mps.json`, `step3_muon_vs_adamw_mps.png` | Step 3 on MPS |
| `step3_byte_baselines.json` | `uv run python -m solution.byte_baselines`, the byte-statistics baselines that step 3's README section compares against |

Tier 1 will add `step4_fsdp_vs_ddp.json` and `.png`, `step5_float8.json` and `.png`, `step6_profile.json`, `step7_mfu.json`, the logs `step4.log` to `step7.log`, and `gpu_runs.json` (the machine, hours and cost, written by hand). None of them exists yet.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 09
- TinyStories: https://huggingface.co/datasets/roneneldan/TinyStories
- Nsight Systems: https://developer.nvidia.com/nsight-systems
- picotron: https://github.com/huggingface/picotron
- playbook: https://huggingface.co/spaces/nanotron/ultrascale-playbook
- Muon: https://github.com/KellerJordan/Muon
- TorchTitan: https://github.com/pytorch/torchtitan
- FSDP2 (`fully_shard`) in torch 2.16.0: https://github.com/pytorch/pytorch/blob/v2.16.0/torch/distributed/fsdp/_fully_shard/_fully_shard.py
- torchao Float8 training at 0.18.0: https://github.com/pytorch/ao/tree/v0.18.0/torchao/float8
- PaLM (Chowdhery et al., 2022), appendix B for the FLOP count: https://arxiv.org/abs/2204.02311
- NCCL's bus bandwidth: https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md
- Korthikanti et al. (2022), "Reducing Activation Recomputation in Large Transformer Models": https://arxiv.org/abs/2205.05198
