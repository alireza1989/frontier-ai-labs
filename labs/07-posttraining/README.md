# Lab 07 · One base model, four post-training methods, one scoreboard

Course chapter 14, "Post-training: from text predictor to assistant", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `posttraining`.

This lab writes GRPO and DPO by hand, checks the DPO loss against TRL, and runs a LoRA fine-tune on a laptop. On a rented H100 it takes one small base model through SFT, DPO, GRPO and on-policy distillation, and scores every stage on the same benchmarks with the GPU-hours each one cost.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Not started. No step has been written or run yet, so this lab has no results.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A Mac with 16 GB or more for the LoRA fine-tune. GRPO and DPO run on any CPU. | $0, about 8 h |
| Tier 1 | One rented H100. | 8–12 GPU-hours, $20–45 |
| Tier 2 | A Tinker account or an 8×H100 node. | not given |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

Without a Mac, run the LoRA fine-tune with TRL's SFTTrainer and PEFT on a free Colab GPU.

## Setup

Status: not tested yet. `uv lock` resolves the pinned packages below for macOS and Linux, but I have not installed them or run any step.

```bash
cd labs/07-posttraining
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: torch 2.16.0, trl 1.20.0, transformers 5.27.1, datasets 5.2.0, mlx-lm 0.32.2 (macOS only), matplotlib 3.11.2. Each lab also installs `flab`, the shared helpers in `common/`.

On Linux, `uv sync` installs the CPU-only build of torch from PyTorch's own index, so Tier 0 doesn't download several GB of CUDA libraries; on a Linux machine with an NVIDIA GPU, the GPU-tier setup (not written yet) installs the CUDA build of torch.

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1: trl 1.20.0, peft 0.22.0, datasets 5.2.0, vllm 0.35.0, lm-eval 0.4.13; Tier 2: tinker 0.43.0 and tinker-cookbook. Their setup scripts are not written yet.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · SFT with LoRA

Status: not run yet. Needs: Mac with 16 GB+ (mlx-lm). Run: `./run.sh step1`

Check: `mlx_lm.lora --train --data <dir>` expects `train.jsonl` and `valid.jsonl` in that folder. Pick the instruction-following prompts before training and keep them fixed.

#### Step 2 · GRPO by hand

Status: not run yet. Needs: Mac with Apple silicon (MPS) or CPU. Run: `./run.sh step2`

Check: With 8 samples per prompt, group advantages are each reward minus the group mean, divided by the group standard deviation. Groups where every sample gets the same reward give zero gradient. If mean reward stays flat, test the reward on a few hand-written answers first.

#### Step 3 · DPO by hand

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step3`

Check: On the same batch, same reference model and same beta, your loss should match TRL's `DPOTrainer` to within floating-point noise.

### Tier 1 · One rented H100

#### Step 4 · The pipeline

Status: not run yet. Needs: one H100. Run: `./run.sh step4`

Check: After SFT, check that the model emits your reasoning format and a final answer the reward can parse, before you spend GPU-hours on GRPO.

#### Step 5 · One scoreboard

Status: not run yet. Needs: one H100. Run: `./run.sh step5`

Check: Use the same prompts, decoding settings and answer extraction after every stage. `lm-eval` has `gsm8k` and `ifeval` tasks; load MATH-500 from its dataset page.

#### Step 6 · On-policy distillation

Status: not run yet. Needs: one H100. Run: `./run.sh step6`

Check: TRL's `DistillationTrainer` generates from the student and matches the teacher's token distribution. The teacher and student must share a tokenizer, and Qwen3-8B and Qwen3-1.7B do.

#### Step 7 · LoRA vs full fine-tuning

Status: not run yet. Needs: one H100. Run: `./run.sh step7`

Check: Give LoRA a higher learning rate than full fine-tuning; at the same learning rate it will look worse for the wrong reason.

### Tier 2 · Stretch on Tinker or one 8×H100 node

#### Step 8 · Reproduce a cookbook recipe

Status: not run yet. Needs: Tinker account or one 8×H100 node. Run: `./run.sh step8`

#### Step 9 · Self-distillation

Status: not run yet. Needs: Tinker account or one 8×H100 node. Run: `./run.sh step9`

Check: TRL has an experimental `SDPOTrainer` (self-distillation policy optimization, in `trl.experimental.sdpo`) to check your version against.

#### Step 10 · Forgetting

Status: not run yet. Needs: Tinker account or one 8×H100 node. Run: `./run.sh step10`

Check: Measure the same general benchmark at every checkpoint with identical settings, so a drop is the method and not the harness.

## Lab checks

The course's success criteria for the whole lab. None is met yet.

- [ ] One table: stage, GSM8K, MATH-500, IFEval and GPU-hours, with every number reproducible from a config file.
- [ ] You can explain each gain or regression by the method that caused it.
- [ ] You can state the compute ratio between on-policy distillation and GRPO for the same score, with your own numbers.
- [ ] Tier 2: forgetting is measured, not assumed.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are none yet.

## Results

None yet. Result files from real runs will go in `results/`, each with the date, hardware, OS, Python version and package versions.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 14
- vLLM: https://github.com/vllm-project/vllm
- TRL: https://huggingface.co/docs/trl
- mlx-lm: https://github.com/ml-explore/mlx-lm
- GSM8K: https://huggingface.co/datasets/openai/gsm8k
- MATH-500: https://huggingface.co/datasets/HuggingFaceH4/MATH-500
- IFEval: https://huggingface.co/datasets/google/IFEval
- Qwen3-8B: https://huggingface.co/Qwen/Qwen3-8B
- Qwen3-1.7B-Base: https://huggingface.co/Qwen/Qwen3-1.7B-Base
- Qwen3-1.7B: https://huggingface.co/Qwen/Qwen3-1.7B
- Tinker: https://thinkingmachines.ai/tinker/
- SmolLM3-3B-Base: https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base
- OpenThoughts3: https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M
- DeepMath: https://huggingface.co/datasets/zwhe99/DeepMath-103K
- distillation trainer: https://huggingface.co/docs/trl/distillation_trainer
- cookbook recipe: https://github.com/thinking-machines-lab/tinker-cookbook
