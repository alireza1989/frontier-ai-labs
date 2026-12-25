# Lab 05 · Scale one run from 1 GPU to 8 and account for every millisecond

Course chapter 09, "Splitting one model across many GPUs", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `training`.

This lab builds a memory calculator for training under DDP, ZeRO and tensor parallelism, reads how picotron splits a model across devices, and compares a hand-written Muon optimizer with AdamW. On multi-GPU nodes it runs TorchTitan under different layouts and explains each layout's throughput by the communication it waits on.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

- Tier 0 (steps 1 to 3) is written and ran on my Mac (M1 Pro, 16 GB) on 25 December 2026. Every check passed. The results are in `results/` and below, and my notes on picotron's code are in [picotron_notes.md](picotron_notes.md).
- In step 2, the 8-process run sometimes aborts inside gloo on macOS; the step retries it once. Step 3's Muon speedup is above the course's fair-comparison range, and I say below why I don't trust it as a measure of Muon.
- Tier 1 (steps 4 to 7) and Tier 2 (steps 8 to 11) are not written yet. They need rented GPUs.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | Any laptop. MPS helps for the Muon comparison. | $0, 6–8 h |
| Tier 1 | One node with 2 to 4 GPUs (H100s for the Float8 step). | 3–5 h, $25–60 |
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

On Linux, `uv sync` installs the CPU-only build of torch from PyTorch's own index, so Tier 0 doesn't download several GB of CUDA libraries; on a Linux machine with an NVIDIA GPU, the GPU-tier setup (not written yet) installs the CUDA build of torch.

Steps 2 and 3 download what they need the first time they run, each pinned to a commit, so they need a network connection:

- Step 2: picotron's source (3 MB) into `vendor/`, which git ignores, and the files of SmolLM-360M-Instruct that picotron reads (727 MB, nearly all of it the checkpoint).
- Steps 2 and 3: TinyStories' validation file (10 MB). Step 3 also downloads one of its four training files (249 MB).

The Hugging Face files go to the usual Hugging Face cache (`~/.cache/huggingface`), so a second run downloads nothing.

picotron is not installed with `pip install -e`, as the brief says, because its pinned requirements can't be installed on a Mac or on Python 3.12. Step 2 runs it from the downloaded source with this lab's packages instead; NOTES.md has the details and the six small fixes that needed.

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1 and 2: torchtitan 0.5.0, torchao 0.18.0. Their setup scripts are not written yet.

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

The course's success criteria for the whole lab. Tier 0 meets one of them; the other three need GPUs.

- [ ] Your memory calculator lands within 15% of measured peak memory. Needs a GPU to measure on (Tier 1).
- [ ] For each layout, you can explain its MFU in terms of which collective it waits on. Needs Tier 1 or 2.
- [ ] You can choose a layout for a given model and node with a communication argument, before measuring. Needs Tier 2 to test the choice.
- [x] Your Muon result is stated with its tuning budget and compared honestly with the 1.1–1.4× fair-comparison range. Step 3: 4 tuning runs each, a 2.2 times speedup in steps and 1.8 in time, above the range, with the reasons I think it is above it.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are 45, they take about 5 seconds, and they need no downloads. Against the starter, the 18 that test the TODO functions fail until you write them. They check:

- Step 1: the parameter counts against the Hub's counts for the three Llama models; 16 bytes per parameter and the course's 8B numbers; that ZeRO splits what each stage should split and that ZeRO on one GPU is plain training; that TP splits matrices but not norms; the activation formulas; that the calculator reproduces all 11 playbook panels; and that AdamW really keeps 8 bytes of state per parameter.
- Step 2: how the trace of picotron's calls is summarised and labelled, and that the flash_attn and wandb stand-ins import but refuse to run. The tests don't run picotron itself; step 2 does.
- Step 3: that my Newton–Schulz gives exactly the same result as the reference's, and my Muon takes exactly the same steps as the reference `SingleDeviceMuon` over five steps; that Newton–Schulz moves singular values near 1; that only the hidden 2D matrices go to Muon; the learning-rate schedule; the interpolation used for the speedup; the data windows; the byte baselines on data with a known answer; the tuning-budget check, on the saved step 3 result and on copies of it with a run removed or cut short; and that a tiny model learns with both optimizers.
- That every starter module imports.

## Results

Every file in `results/` comes from a real run and records the date, hardware, OS, Python version and package versions.

| File | From |
|---|---|
| `step1_memory.json`, `step1_memory_per_gpu.png` | Step 1 |
| `step2_communication.json` | Step 2 |
| `step3_muon_vs_adamw_mps.json`, `step3_muon_vs_adamw_mps.png` | Step 3 on MPS |
| `step3_byte_baselines.json` | `uv run python -m solution.byte_baselines`, the byte-statistics baselines that step 3's README section compares against |

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 09
- TinyStories: https://huggingface.co/datasets/roneneldan/TinyStories
- Nsight Systems: https://developer.nvidia.com/nsight-systems
- picotron: https://github.com/huggingface/picotron
- playbook: https://huggingface.co/spaces/nanotron/ultrascale-playbook
- Muon: https://github.com/KellerJordan/Muon
- TorchTitan: https://github.com/pytorch/torchtitan
- Korthikanti et al. (2022), "Reducing Activation Recomputation in Large Transformer Models": https://arxiv.org/abs/2205.05198
