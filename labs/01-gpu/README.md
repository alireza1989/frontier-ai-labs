# Lab 01 · Roofline your own kernels

Course chapter 03, "How a GPU spends its time", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `gpu`.

This lab is about where GPU time goes. On a laptop it works through GPU Puzzles and Triton Puzzles, writes a fused RMSNorm or SwiGLU kernel in Metal through MLX, and measures what share of the chip's memory bandwidth the kernel reaches. On rented GPUs it predicts the time of each part of a Qwen3-8B layer from the roofline model, profiles it, and writes fused kernels in Triton and Helion.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Not started. No step has been written or run yet, so this lab has no results.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A Mac with Apple silicon for the Metal kernel. GPU Puzzles run on numba's CUDA simulator on any CPU (or a free Colab GPU). Triton Puzzles need Linux, because Triton has no macOS wheels; CI runs them. | $0, 6–8 h |
| Tier 1 | One rented H100, with Nsight Systems installed. | about 5 GPU-hours, $10–20 |
| Tier 2 | One rented B200. | 2–3 h, $10–25 |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

Without a Mac, write the fused kernel in Triton on a Colab GPU and compare it with unfused PyTorch, using the T4's published bandwidth for step 4.

## Setup

Status: not tested yet. `uv lock` resolves the pinned packages below for macOS and Linux, but I have not installed them or run any step.

```bash
cd labs/01-gpu
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: numpy 2.5.5, numba 0.68.1, torch 2.16.0, mlx 0.33.0 (macOS only), triton 3.9.0 (Linux only), matplotlib 3.11.2. Each lab also installs `flab`, the shared helpers in `common/`.

On Linux, `uv sync` installs the CPU-only build of torch from PyTorch's own index, so Tier 0 doesn't download several GB of CUDA libraries; on a Linux machine with an NVIDIA GPU, the GPU-tier setup (not written yet) installs the CUDA build of torch.

Code the course points to as a reference (read or cloned, not installed by `uv sync`): GPU Puzzles and Triton Puzzles notebooks (srush on GitHub).

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1: torch 2.16.0, triton 3.9.0, helion 1.6.5, and Nsight Systems from NVIDIA; Tier 2: flash-attn-4 4.0.0b45 (a pre-release), nvidia-cutlass-dsl 4.9.0. Their setup scripts are not written yet.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · GPU Puzzles

Status: not run yet. Needs: any CPU (numba CUDA simulator) or a free Colab GPU. Run: `./run.sh step1`

Check: Each puzzle's check cell passes before you move on. The later puzzles (shared memory, matmul) are the ones the rest of the lab leans on.

#### Step 2 · Triton Puzzles in interpreter mode

Status: not run yet. Needs: Linux CPU (Triton interpreter mode); not macOS. Run: `./run.sh step2`

Check: Every puzzle's test passes with `TRITON_INTERPRET=1` set. Interpreter mode runs on the CPU, so no GPU is needed.

#### Step 3 · Fused Metal kernel with MLX

Status: not run yet. Needs: Mac with Apple silicon. Run: `./run.sh step3`

Check: Before you time anything, your kernel's output matches `mx.fast.rms_norm` (or the unfused ops) on random inputs to within bf16 rounding. Call `mx.eval` before stopping the timer, since MLX is lazy.

#### Step 4 · Achieved bandwidth

Status: not run yet. Needs: Mac with Apple silicon. Run: `./run.sh step4`

Check: An RMSNorm over n bf16 values must read and write at least 2n × 2 bytes. If you get more than 100% of peak, your byte count or your timer is wrong.

### Tier 1 · One rented H100

#### Step 5 · Roofline sheet

Status: not run yet. Needs: one H100. Run: `./run.sh step5`

Check: At decode, each bf16 weight costs 2 bytes and gives about 2 FLOPs per token, so intensity is roughly the batch size in FLOP/byte. An H100 SXM's ridge is near 300 (989 TFLOPS ÷ 3.35 TB/s), so decode at batch 1 to 256 stays memory-bound (256 sits just under the ridge) and the 2,048-token prefill is compute-bound.

#### Step 6 · Measure

Status: not run yet. Needs: one H100. Run: `./run.sh step6`

Check: Warm up, wrap timings in `torch.cuda.synchronize()`, and compare with kernel durations in the Nsight timeline. Large misses on small cases are usually launch overhead, not the roofline.

#### Step 7 · Fuse

Status: not run yet. Needs: one H100. Run: `./run.sh step7`

Check: All four versions agree with eager PyTorch within bf16 tolerance. Don't be surprised if `torch.compile` gets close, since it fuses this pattern on its own.

#### Step 8 · Attention curve

Status: not run yet. Needs: one H100. Run: `./run.sh step8`

Check: Naive attention builds the full score matrix, so its memory grows with the square of the length and it runs out of memory first. SDPA and FlashAttention stay linear in memory.

#### Step 9 · Stretch: FlashAttention-2 in Triton

Status: not run yet. Needs: one H100. Run: `./run.sh step9`

### Tier 2 · Stretch on one B200

#### Step 10 · FlashAttention 4 against cuDNN and Triton

Status: not run yet. Needs: one B200. Run: `./run.sh step10`

Check: Pick a shape that appears in a published FA4 benchmark so you have a number to compare against.

#### Step 11 · CuTe DSL GEMM tile shapes

Status: not run yet. Needs: one B200. Run: `./run.sh step11`

Check: The example's own correctness check still passes after you change the tile shape.

#### Step 12 · Kernel-agent audit

Status: not run yet. Needs: one B200 and a coding agent (API credit). Run: `./run.sh step12`

Check: Rerun every claimed win on shapes that are not multiples of the tile size and on fresh random inputs, with the cache cleared. A speedup that only holds on the benchmark's exact shape fails.

## Lab checks

The course's success criteria for the whole lab. None is met yet.

- [ ] Predicted times land within 2× of measured for memory-bound operations.
- [ ] Your fused kernel reaches at least 70–80% of peak HBM bandwidth.
- [ ] For each decode batch size you can say whether the layer is memory- or compute-bound, and why.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are none yet.

## Results

None yet. Result files from real runs will go in `results/`, each with the date, hardware, OS, Python version and package versions.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 03
- MLX: https://github.com/ml-explore/mlx
- Qwen3-8B: https://huggingface.co/Qwen/Qwen3-8B
- Nsight Systems: https://developer.nvidia.com/nsight-systems
- GPU Puzzles: https://colab.research.google.com/github/srush/GPU-Puzzles/blob/main/GPU_puzzlers.ipynb
- Triton Puzzles: https://colab.research.google.com/github/srush/Triton-Puzzles/blob/main/Triton-Puzzles.ipynb
- Helion: https://github.com/pytorch/helion
- FlashAttention: https://github.com/Dao-AILab/flash-attention
- CS336 Assignment 2: https://github.com/stanford-cs336/assignment2-systems
- KernelBench: https://github.com/ScalingIntelligence/KernelBench
- CuTe DSL dense GEMM example: https://github.com/NVIDIA/cutlass/tree/main/examples/python/CuTeDSL
- torch.profiler: https://docs.pytorch.org/docs/stable/profiler.html
