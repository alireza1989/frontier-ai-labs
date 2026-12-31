# Lab 01 · Roofline your own kernels

Course chapter 03, "How a GPU spends its time", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `gpu`.

This lab is about where GPU time goes. On a laptop it works through GPU Puzzles and Triton Puzzles, writes a fused RMSNorm and a fused SwiGLU kernel in Metal through MLX, and measures what share of the chip's memory bandwidth they reach. On rented GPUs it predicts the time of each part of a Qwen3-8B layer from the roofline model, profiles it, and writes fused kernels in Triton and Helion.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

- Tier 0 (steps 1 to 4) is written and has run. Steps 1, 3 and 4 ran on my Mac (M1 Pro, 16 GB) on 26 December 2026, in 2.5, 1.9 and 12.8 seconds. Step 2 ran on a GitHub Actions Linux runner, because Triton can't be installed on a Mac and Docker Desktop on my Mac wouldn't start containers that day. Every check passed.
- Tier 1 (steps 5 to 9) is written and has run, on one rented H100 on 31 December 2026: 0.31 machine-hours, about $2.03 (`results/gpu_runs.json`). The GPU tests and every check passed. The lab's success criteria: 14 (fused kernel at 70% or more of peak bandwidth) is met from 2,048 rows up, 15 (memory- or compute-bound for each batch) is answered by step 5, and 13 (predictions within 2x for memory-bound ops) is not met as written: 24 of 60 memory-bound ops are within 2x (see step 6).
- Tier 2 (steps 10 to 12) is not written. It needs a B200 (see `gpu/BACKLOG.md` at the top of the repo).

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A Mac with Apple silicon for the Metal kernel (steps 3 and 4). GPU Puzzles run on numba's CUDA simulator on any CPU. Triton Puzzles need Linux, because Triton has no macOS wheels; CI runs them. | $0, 6–8 h |
| Tier 1 | Step 5: any CPU. Steps 6 to 9: one rented H100 on Linux, with Nsight Systems (`./run.sh install-nsys` installs it). My run: 0.31 machine-hours on one H100, about $2.03, setup included. | about 5 GPU-hours, $10–20 |
| Tier 2 | One rented B200. | 2–3 h, $10–25 |

The time estimates are the course's, for a reader writing the code. My run times are under each step. The course sends you to a Colab T4 for the puzzles; I ran neither puzzle set on a GPU, so nothing here shows how the same kernels behave on real CUDA hardware.

Without a Mac, the brief says to write the fused kernel in Triton on a Colab GPU and use the T4's published bandwidth (320 GB/s) in step 4. I haven't done that.

## Setup

```bash
cd labs/01-gpu
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: numpy 2.5.5, numba 0.68.1, torch 2.16.0, mlx 0.33.0 (macOS only), triton 3.9.0 (Linux only), matplotlib 3.11.2. Each lab also installs `flab`, the shared helpers in `common/`. `uv sync` works on my Mac and on the CI runner. Nothing needs downloading when a step runs: the puzzle code for step 1 is in the repo (see below), and step 2 has its reference functions in `solution/triton_puzzles.py`.

On Linux, `uv sync` installs the CPU-only build of torch from PyTorch's own index, so Tier 0 doesn't download several GB of CUDA libraries.

Steps 6 to 9 run on a rented Linux machine with an NVIDIA GPU, in their own environment, `tier1/` (its own `pyproject.toml` and `uv.lock`), because they need the CUDA build of torch. `./run.sh step6` (and steps 7 to 9) runs `uv run --project tier1`, which creates that environment on first use. Pinned there: torch 2.16.0 (from PyPI, the build for CUDA 13), triton 3.9.0, helion 1.6.5, flash-attn-4 4.0.0b45 with its `cu13` extra (a pre-release; the course names it for Tier 2, and I use it in steps 8 and 9 as the FlashAttention to compare against), nvidia-cutlass-dsl 4.9.0, numpy 2.5.5, matplotlib 3.11.2 and pytest 9.2.0. Nsight Systems 2026.5.2 is a system package, installed by `tier1/install_nsys.sh`. Step 5 runs in the main environment. Tier 2's setup is not written yet.

### Third-party code in this folder

`third_party/gpu_puzzles/GPU_puzzlers.py` is Sasha Rush's [GPU Puzzles](https://github.com/srush/GPU-Puzzles/tree/b3c4b237d7f0dc6d82055b753c8ea6e0cbb845eb) (MIT licence, copied unchanged from commit b3c4b23, with its `LICENSE`). It holds the 14 puzzles, their sizes and their reference functions. Step 1 runs it against my kernels. The reference functions and sizes in `solution/triton_puzzles.py` are copied from his [Triton Puzzles notebook](https://github.com/srush/Triton-Puzzles/blob/4d794abed02292081500ebf4b1e35cd5fc5fb019/Triton-Puzzles.ipynb) (Apache-2.0, commit 4d794ab); the kernels in both are mine.

## Starter and solution

There are two copies of the code. `solution/` is complete. `starter/` is the same code with the core logic of each function replaced by `raise NotImplementedError("TODO: ...")`; each function's docstring says what to write. The starter imports and runs, and each step stops at the first TODO it reaches (step 1 and step 2 report every puzzle as `TODO` and go on to the next).

| File | What it holds | Left as TODO in the starter |
|---|---|---|
| `kernels.py` | The 14 GPU Puzzles kernels | the body of each of the 14 kernels |
| `cuda_problem.py` | Runs the puzzle file against `kernels.py` on the simulator | none |
| `triton_puzzles.py` | The 12 Triton Puzzles: kernels, reference functions, sizes | the body of each of the 12 kernels |
| `metal_kernels.py` | The fused RMSNorm and SwiGLU kernels, the unfused versions, a plain copy, and the bfloat16 error measure | the Metal source of the two fused kernels |
| `bandwidth.py` | Bytes a kernel must move, GB/s, share of peak, and the "never above 100%" check | `min_bytes_rmsnorm`, `min_bytes_swiglu`, `min_bytes_copy`, `achieved_gbs`, `percent_of_peak` |
| `step1.py` to `step4.py` | Run a step, print a table, write the result files | none |
| `roofline.py` | Qwen3-8B's layer shape, the 13 ops, their FLOPs and minimum bytes, the H100 and L4 datasheet peaks, the roofline prediction | `op_costs`, `predict_seconds` |
| `qwen3_layer.py` | One Qwen3 decoder layer in PyTorch with random weights and a KV cache, each op in a labelled range | `rms_norm`, `apply_rope`, the layer's forward pass |
| `profiling.py` | Kernel time per op from torch.profiler and from an Nsight Systems sqlite export; running nsys | none |
| `nsys_target.py` | What step 6 runs under nsys | none |
| `addnorm.py` | Residual add + RMSNorm: the eager reference, its minimum bytes, the torch.compile version | `add_rmsnorm_eager`, `min_bytes` |
| `addnorm_triton.py`, `addnorm_helion.py` | The fused kernel in Triton and in Helion | the kernel bodies |
| `attention.py` | Naive attention, SDPA, SDPA's FlashAttention-2 backend, flash-attn-4, FLOPs, the error check | `naive_attention` |
| `flash_triton.py` | My FlashAttention-2: the Triton forward kernel and the PyTorch backward pass | the kernel body, `flash_backward` |
| `gpu.py` | The GPU check, the timer (`do_bench`), skipping finished steps, the bf16 error measure | none |
| `step5.py` to `step9.py` | Run a Tier 1 step, check before timing, write the result files | none |

`./run.sh <step>` and `./run.sh test` use `solution/`. Put `FLAB_CODE=starter` in front to use your code in `starter/` instead, for example `FLAB_CODE=starter ./run.sh step1`.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own; the tests in `tests/` turn them into asserts where they can.

To see that a step runs end to end, put `FLAB_SMALL=1` in front, for example `FLAB_SMALL=1 ./run.sh step4`. Small runs use fewer sizes and repeats, write to `outputs/solution-small/` and don't touch `results/`. `scripts/run_all.sh` runs steps 1, 3 and 4 this way.

### Tier 0 · Laptop

#### Step 1 · GPU Puzzles

Status: ran on 26 December 2026 on an M1 Pro (CPU, numba's CUDA simulator) in 2.5 seconds. Run: `./run.sh step1` (add `--only 8 9` to run chosen puzzles)

Check: Each puzzle's check cell passes before you move on. The later puzzles (shared memory, matmul) are the ones the rest of the lab leans on.

What it does: a GPU kernel is one function that every thread runs, and each thread learns which part of the data is its own from its thread and block index. Each of the 14 puzzles asks for one small kernel: add 10 to a vector, add two vectors, handle more threads than positions, then 2D, several blocks, shared memory, pooling, a dot product, a 1D convolution, a block sum, a sum along an axis and a tiled matrix multiply. `solution/kernels.py` has mine. numba's CUDA simulator runs each thread as a Python thread on the CPU, so the kernels are real numba CUDA code but nothing is fast. It is switched on by `NUMBA_ENABLE_CUDASIM=1` (set by `kernels.py`; the variable is read in [numba/core/config.py](https://github.com/numba/numba/blob/0.68.1/numba/core/config.py#L435)). On a machine with an NVIDIA GPU, set it to 0 to run the same kernels on the GPU; I haven't tried that.

How it is checked: the puzzle file's own `check()` compares the kernel's output with the reference function, and `cuda_problem.py` does the same, so all 17 checks (puzzles 11, 12 and 14 have two each) pass. The tests go further. Several puzzles say "handle the general case", and a kernel can pass the puzzle's one size by accident, so `tests/test_gpu_puzzles.py` also runs the convolution, block sum, axis sum, 2D map and matrix multiply on sizes the puzzles don't use: inputs spanning several blocks, filters of 1 to 4, sizes that don't divide the block.

Result (`results/step1_gpu_puzzles.json`, `results/step1_gpu_puzzles.log`): 17 of 17 checks passed, 2.5 seconds in all. The slowest check is the 8 x 8 matrix multiply at 1.47 seconds, which launches 9 blocks of 9 threads.

What surprised me: my first 1D convolution failed puzzle 11's simple test (it returned 4 where the answer was 5). Each thread zeroed the slots of the shared array for the filter, and a different thread loaded them, with no barrier in between, so a load could be erased by a later zeroing. On a real GPU that is a race that works most of the time; the simulator's threads exposed it on the first run. The fix is that the thread that loads a slot also zeroes it. The kernel then passed 20 repeated runs in a row.

What it leaves out: the notebook draws every thread's reads and writes and prints a "score": the largest number of global reads, global writes and shared accesses per thread. Several puzzles limit those (pooling should use one global read and one write per thread, the 1D convolution two reads, the matrix multiply six reads). That part of the notebook needs a drawing library I don't install, and nothing in this lab counts them. My kernels follow the budgets by construction (the comments say how), but no code here proves it. I also haven't run the puzzles on a Colab T4 or any real GPU.

#### Step 2 · Triton Puzzles in interpreter mode

Status: ran on 26 December 2026 on a GitHub Actions runner (Linux x86_64, AMD EPYC 9V45, 4 CPUs, Python 3.12.16, triton 3.9.0, torch 2.16.0 CPU build) in 1.4 seconds: [the run](https://github.com/alireza1989/frontier-ai-labs/actions/runs/52005112286). I have not run it on my Mac, where Triton can't be installed. Run: `./run.sh step2` on Linux, or the `triton-puzzles` job in `.github/workflows/ci.yml`.

Check: Every puzzle's test passes with `TRITON_INTERPRET=1` set. Interpreter mode runs on the CPU, so no GPU is needed.

What it does: Triton is a language for writing GPU kernels in terms of blocks: a program owns a block of the output, builds the positions it covers with `tl.arange`, loads them with a mask for the ragged edge, computes, and stores. The 12 puzzles go from adding a constant to a vector, through an outer sum, a fused multiply and relu and its gradient, a loop-based sum and softmax, a scalar FlashAttention, a 2D convolution and a tiled matrix multiply, to a matrix multiply with 4-bit weights unpacked from 32-bit integers. `solution/triton_puzzles.py` has my kernels. In interpreter mode ([triton/runtime/interpreter.py](https://github.com/triton-lang/triton/blob/v3.9.0/python/triton/runtime/interpreter.py)) the kernel body runs as Python on CPU tensors, one program at a time.

How it is checked: `step2.py` does what the notebook's `test()` does, without its triton-viz picture: it makes the same random inputs (seed 0), fills the output with random numbers so that a position the kernel never writes is a mismatch, runs the kernel over the grid and compares with the reference function at a tolerance of 1e-3. A test checks that a kernel that writes nothing fails.

Result (`results/step2_triton_puzzles.json`, `results/step2_triton_puzzles.log`): 12 of 12 puzzles passed. The largest difference from the reference was 4.8e-7 (the long sum); puzzles 1 to 6 and 12 matched exactly. The slowest puzzle was the fused backward pass, at 1.1 seconds, probably because it ran first with autograd; I haven't checked.

What surprised me: the first CI run passed 11 of 12. My matrix multiply masked each batch with `& (b < N2)`, and the interpreter raised `mask has unsupported dtype` for it. The puzzle always uses one matrix per program, so I dropped the per-batch mask, and the second run passed. A mask like that might be fine when compiled for a GPU; I haven't compiled anything.

What it leaves out: interpreter mode only, so none of this shows that the kernels compile or run fast on a GPU. A few kernels assume things the puzzle guarantees: the 2D convolution handles images up to 16 x 16 (`tl.arange` needs a size known at compile time), the quantised matrix multiply needs `MID` of 64 (one 32-bit offset holds 8 shifts), and the matrix multiply does one matrix per program. The result file comes from a CI run on a commit I squashed afterwards, so its `git_commit` isn't in the repo's history. It records a SHA-256 of the two source files instead, and a test checks that they still match.

#### Step 3 · Fused Metal kernel with MLX

Status: ran on 26 December 2026 on an M1 Pro (16-core GPU, 16 GB) in 1.9 seconds. Run: `./run.sh step3`

Check: Before you time anything, your kernel's output matches `mx.fast.rms_norm` (or the unfused ops) on random inputs to within bf16 rounding. Call `mx.eval` before stopping the timer, since MLX is lazy.

What it does: RMSNorm divides a row by its root mean square and scales it by a weight; SwiGLU is `silu(gate) * up`. Both do little arithmetic per byte, so the cost is the memory traffic, and a fused kernel reads each input once and writes the output once. `solution/metal_kernels.py` writes both in Metal through [`mx.fast.metal_kernel`](https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html). RMSNorm uses one threadgroup per row: each thread loads its share of the row into registers and adds up the squares, a SIMD-group sum and a small threadgroup array combine them, and each thread then scales the values it still holds and writes them. A setting (`vec`) lets each thread load 1, 2 or 4 values at a time.

How it is checked: before timing, `step3.py` compares on random bf16 inputs, in steps of one bf16 value, which is the gap between neighbouring bf16 numbers at that value (`max_ulp_error`). The RMSNorm kernel is compared with `mx.fast.rms_norm` (limit one step) and with a float32 calculation (limit two steps, because RMSNorm rounds twice, once before the weight and once after, as MLX's own does). SwiGLU is compared with float32 (limit one step, it rounds once). It runs 5 shapes (including 3584, a size that is not a power of two) with each `vec`. If a limit is missed it stops without timing. `tests/test_metal_kernels.py` repeats these checks, adds zeros and large values, and checks that timing without `mx.eval` produces a bandwidth that step 4's check refuses.

Result (`results/step3_metal_kernels.json`, `results/step3_metal_kernels.log`):

| | Worst difference, bf16 steps |
|---|---|
| RMSNorm against `mx.fast.rms_norm` | 0.00 (every value identical, in all 15 cases) |
| RMSNorm against float32 | 1.39 (`mx.fast.rms_norm` and the unfused version: also 1.39) |
| SwiGLU against float32 | 0.50 (the unfused version: 3.29) |

Timings, median of 20 calls after 5 warm-up calls, with `mx.eval` inside the timer:

| RMSNorm, 8,192 rows of 4,096 (64 MiB in, 64 MiB out) | Median | Spread (stdev) |
|---|---|---|
| fused, 1 value per load | 1.002 ms | 0.020 |
| fused, 2 values per load | 1.024 ms | 0.038 |
| fused, 4 values per load | 1.028 ms | 0.051 |
| `mx.fast.rms_norm` | 1.070 ms | 0.051 |
| unfused MLX ops | 7.181 ms | 0.055 |
| unfused, `mx.compile` | 4.845 ms | 0.059 |

| SwiGLU, 33,554,432 values per input (64 MiB each) | Median | Spread (stdev) |
|---|---|---|
| fused, 1 value per load | 1.352 ms | 0.013 |
| fused, 4 values per load | 1.343 ms | 0.027 |
| unfused MLX ops | 3.012 ms | 0.046 |
| unfused, `mx.compile` | 2.069 ms | 0.012 |

The fused RMSNorm is 7.2 times faster than the unfused chain and 4.8 times faster than `mx.compile` of the same chain; the fused SwiGLU is 2.2 and 1.5 times faster. These timings reuse one input array. Step 4 cycles through many, so its numbers at the same size are a little lower and the two files differ.

What this shows: my kernel gives the same numbers as MLX's own kernel for every value and takes the same time to within the spread, which is what I'd expect from two kernels that both read each element once and write it once. The unfused RMSNorm is far slower because each of its operations is its own pass over memory, and `step 4` puts a number on how much more memory it moves. Loading 1, 2 or 4 values at a time makes no difference at this size.

What surprised me: my first timing run of this step, made while the Mac was busier, showed the 1-value version clearly slower than the 4-value one, with large spreads, which looked like a gain from wider loads. It wasn't: on a rerun with nothing else of mine running, all three are within about 3% of each other. I didn't keep that first run and give no figures for it. I'd read any timing difference under about 10% here as noise.

What it leaves out: bf16 only (no float16 or float32), forward pass only, and RMSNorm needs the row length to split into pieces of 32 threads times `vec` (`threads_for` picks the size and raises for a length it can't split). I didn't look at the Metal code MLX generates or at what `mx.compile` fused, so I can't say why it lands where it does.

#### Step 4 · Achieved bandwidth

Status: ran on 26 December 2026 on an M1 Pro (16-core GPU, 16 GB) in 12.8 seconds. Run: `./run.sh step4`

Check: An RMSNorm over n bf16 values must read and write at least 2n × 2 bytes. If you get more than 100% of peak, your byte count or your timer is wrong.

What it does: for each kernel and each array size it divides the least number of bytes the operation must move (`bandwidth.py`: RMSNorm and a plain copy 2n × 2 bytes, SwiGLU 3n × 2 bytes, for n bf16 values) by the median time of one call, and divides that by the M1 Pro's published memory bandwidth, 200 GB/s. 200 GB/s is Apple's own "up to" figure ([Apple newsroom, 18 October 2021](https://www.apple.com/newsroom/2021/10/introducing-m1-pro-and-m1-max-the-most-powerful-chips-apple-has-ever-built/), checked on 26 December 2026), with GB meaning 10^9 bytes. Every kernel from step 3 runs at nine sizes from 0.5 MiB to 512 MiB per array. A plain copy kernel, with no arithmetic, runs at every size too.

How it is checked: `percent_of_peak` raises an error above 100%, and the byte counts are asserted at the minimum. An array that fits in the chip's cache (reported to be about 24 MB on the M1 Pro; Apple doesn't publish it) would be read from cache and could appear to beat memory, so each size has enough different input arrays that together they are at least 256 MiB, and the calls take them in turn. `tests/test_results.py` checks the committed result for this: no row above 100%, byte counts at least the minimum, the cache-busting inputs present.

Result (`results/step4_bandwidth.json`, `results/step4_bandwidth.log`, figure below). Share of the 200 GB/s peak, from the median of 25 calls:

| One input array | plain copy | RMSNorm, fused (mine) | RMSNorm, `mx.fast.rms_norm` | RMSNorm, unfused MLX ops | RMSNorm, unfused, `mx.compile` | SwiGLU, fused (mine) | SwiGLU, unfused MLX ops | SwiGLU, unfused, `mx.compile` |
|---|---|---|---|---|---|---|---|---|
| 0.5 MiB | 2.0% | 2.0% | 2.0% | 1.6% | 1.9% | 3.1% | 3.8% | 2.9% |
| 2 MiB | 7.4% | 5.0% | 4.7% | 3.5% | 5.1% | 10.8% | 9.4% | 10.2% |
| 8 MiB | 12.9% | 16.4% | 14.2% | 5.3% | 7.1% | 19.8% | 14.7% | 17.3% |
| 16 MiB | 21.9% | 23.6% | 23.9% | 7.1% | 9.6% | 32.0% | 22.2% | 28.1% |
| 32 MiB | 45.5% | 52.8% | 52.1% | 9.0% | 13.2% | 62.9% | 31.5% | 43.2% |
| 64 MiB | 68.4% | 67.1% | 65.3% | 9.4% | 13.8% | 74.0% | 33.6% | 48.8% |
| 128 MiB | 74.7% | 78.0% | 75.2% | 9.6% | 13.9% | 81.5% | 35.3% | 52.1% |
| 256 MiB | 79.7% | 82.0% | 81.0% | 9.8% | 14.6% | 87.3% | 36.1% | 53.4% |
| 512 MiB | 82.0% | 87.9% | 84.5% | not run | not run | 82.8% | not run | not run |

The unfused versions stop at 256 MiB because they allocate several float32 intermediates. No row is above 100%. The best any kernel reached was my fused RMSNorm at 175.7 GB/s (87.9%) at 512 MiB; the plain copy's best was 163.9 GB/s (82.0%) at 512 MiB, and my fused SwiGLU reached 174.6 GB/s (87.3%) at 256 MiB.

![Achieved bandwidth against array size, RMSNorm and SwiGLU](results/step4_bandwidth.png)

One sentence per kernel, on why it lands where it does:

- **Plain copy** reaches 82% at best in this run, and the fused kernels did slightly better, so I can't call it a ceiling. What it shows is that no kernel here got near the 200 GB/s Apple quotes: about 88% was the most any of them reached, in this run.
- **Fused RMSNorm and `mx.fast.rms_norm`** stay close to the plain copy and to each other from 32 MiB up (within about 10 points at every size), which is what I'd expect when each element is read once and written once and the arithmetic hides behind the memory. I didn't measure why.
- **Fused SwiGLU** is above the copy from 8 MiB up (74% against 68% at 64 MiB); I don't know why (I didn't profile it), and it may be run-to-run noise in the copy.
- **Unfused RMSNorm** reaches 9.8% at 256 MiB. By my count of its operations (`bandwidth.py`) the chain moves 36 bytes per input value where the minimum is 4, nine times as much. At 256 MiB that count and the measured time imply about 176 GB/s of real traffic, close to the 159 GB/s of the plain copy there, so it is probably as memory-bound as the fused version and just moves nine times the bytes. The count is mine, not measured: MLX may fuse some of these steps, and I didn't check with a profiler.
- **`mx.compile` of the unfused code** reaches 14.6% for RMSNorm and 53.4% for SwiGLU at 256 MiB, better than uncompiled but well short of the fused kernels. I didn't look at what it fused.
- **Small arrays** (up to 2 MiB) take about 0.26 ms per call whatever the kernel (the plain copy: 0.265 ms at 0.5 MiB and 0.282 ms at 2 MiB), and I think that time is mostly dispatch and synchronisation, not memory; I didn't measure it separately. Everything below about 32 MiB is under 55%, and the curve is still rising at 256 MiB.

What it shows for the lab's success criterion 14 (a fused kernel at 70 to 80% or more of peak bandwidth): the criterion is written for an H100's HBM. On this chip, in this run, my fused RMSNorm passes 70% from 128 MiB per array (78.0%) and my fused SwiGLU from 64 MiB (74.0%); at the largest sizes they reach 87.9% and 87.3%.

What surprised me: how big the arrays have to be. I expected a kernel over 32 MiB to be well into the flat part; my fused RMSNorm reaches 53% of peak there. I also ran the sweep more than once while writing it and kept only the last run. The runs agreed roughly at the largest sizes but differed a lot in the middle rows (the plain copy at 8 MiB is 13% in the kept run, and it was clearly higher in an earlier one), so read the middle rows as rough, with no stated error bar. And in a scratch test I timed `x + x`, counted three streams of bytes (two reads and a write), and got more than 100%, because both reads were of the same array, which the chip probably served from cache. That is the check in the brief doing its job; I didn't keep the run and give no figures.

What it leaves out: the brief's deliverable is a notebook with the percentages and a sentence for each kernel. I put the table, the figure and the sentences here instead, and made no notebook. One chip, one run per size at one row length (4,096), one dtype. The 200 GB/s figure is Apple's "up to" number; I haven't measured the chip's true limit, and no memory counters (Xcode's GPU profiler) back any statement about where the bytes went.

### Tier 1 · One rented H100

All of Tier 1 ran once, on 31 December 2026, on one rented H100 (Google Cloud a3-highgpu-1g, spot, `NVIDIA H100 80GB HBM3`), with `./run.sh tier1` from commit e647ff9. The machine ran for 0.31 hours including setup, at $6.59 an hour, about $2.03 (`results/gpu_runs.json`). The GPU tests passed first (18 of 18, `results/tier1-test.log`), then steps 5 to 9 ran without a failure or a preemption. Step 5 ran on the same machine's CPU. Each number below comes from one run; I made no repeat runs, so there are no error bars beyond the spread within a run. In steps 8 and 9 that spread is thin for the slowest calls: `do_bench` was given 50 ms of timed calls (`rep_ms=50`) and divides that by its estimate of one call ([testing.py in triton 3.9.0](https://github.com/triton-lang/triton/blob/v3.9.0/python/triton/testing.py), `n_repeat = max(1, int(rep / estimate_ms))`), so the "median" of naive attention at 16,384 tokens (step 8) and of my forward plus backward at 4,096 and 8,192 tokens (step 9) is a single timed call (their 20th, 50th and 80th percentiles are equal), and naive attention at 8,192 tokens and all three fused versions at 32,768 tokens had 2 or 3 timed calls. Steps 8 and 9 now ask for 500 ms of timed calls; that change has not run.

Steps 6 to 9 run on Linux with an NVIDIA GPU, in the Tier 1 environment (`tier1/`). Step 5 is arithmetic and runs anywhere. "Running Tier 1" at the end of this section says how to run them on a rented machine.

#### Step 5 · Roofline sheet

Status: ran on 31 December 2026 (on the H100 machine's CPU; it measures nothing, so any CPU gives the same numbers). Run: `./run.sh step5` (add `--check-hub` to check the committed config against the Hub first)

Check: At decode, each bf16 weight costs 2 bytes and gives about 2 FLOPs per token, so intensity is roughly the batch size in FLOP/byte. An H100 SXM's ridge is near 300 (989 TFLOPS ÷ 3.35 TB/s), so decode at batch 1 to 256 stays memory-bound (256 sits just under the ridge) and the 2,048-token prefill is compute-bound.

What it does: the roofline model says a piece of GPU work takes at least as long as the slower of two limits: doing its arithmetic at the chip's peak FLOP rate, or moving its bytes at the chip's peak memory bandwidth. Which one wins depends on the work's arithmetic intensity, FLOPs divided by bytes. Below the ridge point (peak FLOP/s divided by bandwidth) a kernel is memory-bound; above it, compute-bound.

`solution/roofline.py` reads Qwen3-8B's `config.json` (committed unchanged in `configs/qwen3-8b.json`, from the Hub at commit [b968826](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json)) and splits one decoder layer into the 13 ops that step 6 runs: the input RMSNorm, the fused Q/K/V projection, the per-head RMSNorm on Q and K, RoPE, the KV cache write, attention, the output projection, a residual add, the second RMSNorm, the fused gate/up projection, SiLU times up, the down projection and the second residual add. For each it counts the FLOPs and the least number of bytes the op must move (every input read once, every output written once, bf16), and predicts its time from the H100 SXM datasheet: 989 TFLOP/s of dense bf16 and 3.35 TB/s ([NVIDIA's H100 page](https://www.nvidia.com/en-us/data-center/h100/); the 1,979 TFLOPS on the page is with sparsity). The layer's prediction is the sum of its ops, since they run one after another.

The cases are the brief's: prefill of 2,048 tokens, and decode of one token at batch 1, 8, 64 and 256. The brief gives no context length for decode, so each sequence has 2,048 tokens in its KV cache, as if it had just read a 2,048-token prompt (`--context` changes it).

How it is checked: `tests/test_roofline.py` turns the check into asserts: the matmuls' intensity at decode lies between 0.9 times the batch size and the batch size (a little under, because activations are read and written too), the H100 ridge is between 290 and 300, every decode case is memory-bound with batch 256 between 75% and 100% of the ridge, and the prefill is compute-bound. It also checks the config file's SHA-256, the layer's weight count, the causal pair count, and that attention at decode does 4 FLOPs per byte of KV cache. `tests/test_results.py` checks the committed file the same way.

Result (`results/step5_roofline.json`, `results/step5_roofline.png`, `results/step5.log`). The layer has 192.9 M matmul weights (386 MB in bf16), and the H100 SXM's ridge is 295 FLOP per byte. Times are microseconds for one layer:

| Case | Matmul FLOP/byte | Layer FLOP/byte | Bound (matmuls / layer) | Predicted: 4 matmuls | Predicted: attention | Predicted: everything else | Predicted: layer |
|---|---|---|---|---|---|---|---|
| prefill 2,048 | 1,223 | 744 | compute / compute | 799.1 | 34.8 | 125.5 | 959.3 |
| decode batch 1 | 1.0 | 1.1 | memory / memory | 115.2 | 2.5 | 0.1 | 117.8 |
| decode batch 8 | 8.0 | 7.4 | memory / memory | 115.5 | 20.1 | 0.5 | 136.1 |
| decode batch 64 | 62.7 | 28.4 | memory / memory | 117.6 | 160.6 | 3.9 | 282.1 |
| decode batch 256 | 236.1 | 41.0 | memory / memory | 124.9 | 642.3 | 15.7 | 782.9 |

The check passes. The matmuls' intensity at decode is the batch size or a little under it (236 at batch 256, 80% of the ridge), so every decode case is memory-bound, and the prefill's matmuls are compute-bound at 1,223 FLOP per byte. The step's sentence for each batch size, which is the lab's success criterion 15:

- prefill 2,048: the matmuls do 1,223 FLOP per byte, above the ridge, so they are compute-bound; memory-bound ops take 13% of the predicted layer time.
- decode batch 1 and 8: the matmuls do 1 and 8 FLOP per byte, far below the ridge, so they are memory-bound: reading the 386 MB of weights sets the time, so 8 sequences cost little more than 1 (predicted 117.8 against 136.1 microseconds).
- decode batch 64 and 256: the matmuls are still below the ridge (63 and 236), and attention now dominates: it reads 537 MB and 2,147 MB of KV cache at 4.0 FLOP per byte, more than the weights, and takes 57% and 82% of the predicted time.

What it shows: the brief's "intensity is roughly the batch size" is right for the weight matmuls and wrong for the layer once there is a KV cache. With 32 query heads sharing 8 K/V heads, each cached token's 4 KB of K and V serve 4 x 128 x 32 FLOPs, 4 FLOP per byte at any batch, so the layer's intensity at batch 256 is 41, not 256. In the figure, each case's matmuls (circles) move up the sloped part of the roofline as the batch grows, and the whole layer (crosses) falls behind from batch 64 on.

What it leaves out: the prediction assumes 100% of peak FLOP/s and bandwidth, perfect fusion inside each op, and no launch cost. Step 6 measures how far that is from the truth. The brief asks for a notebook; this is a result file and a figure.

#### Step 6 · Measure

Status: ran on 31 December 2026 on one H100 (Nsight Systems 2026.5.2). Run: `./run.sh step6` (`--no-nsys` skips the Nsight Systems trace)

Check: Warm up, wrap timings in `torch.cuda.synchronize()`, and compare with kernel durations in the Nsight timeline. Large misses on small cases are usually launch overhead, not the roofline.

What it does: `solution/qwen3_layer.py` is one Qwen3-8B decoder layer in plain PyTorch, following Qwen3's modeling code in transformers, with random bf16 weights (timing doesn't depend on the values, so nothing is downloaded). Two things differ from transformers, both the way serving engines do it: Q, K and V come from one matrix multiply, and so do gate and up. Each op runs inside a labelled range with the same 13 names as step 5. For every case of step 5 the step records:

- wall time per layer call: the median of 50 calls after 10 warm-up calls, each followed by `torch.cuda.synchronize()` before the clock stops (`flab.time_fn`);
- the same with the layer captured once in a CUDA graph and replayed, which removes the CPU's work of launching each kernel; the gap between the two is launch overhead;
- GPU kernel time per layer from `torch.profiler`;
- GPU kernel time per op, the number of kernels per op and their names, from an Nsight Systems trace of the same layer in a separate process (`solution/nsys_target.py`, NVTX ranges with the same names, 20 calls per case). `solution/profiling.py` reads the trace's sqlite export and gives each kernel to the innermost range around its launch call, the join in NVIDIA's own example ["Rename CUDA kernels with NVTX"](https://archive.docs.nvidia.com/nsight-systems/2022.4/nsys-exporter/examples.html).

Then it divides each measured time by the step 5 prediction (kernel time for each op; kernel, wall and graph time for the layer), lists every op that misses by more than 2x either way, and counts how many memory-bound ops land within 2x (the lab's success criterion 13). "GPU busy" is kernel time divided by wall time.

How it is checked: before step 6, `./run.sh tier1-test` checked that the layer runs on the GPU, that decoding the last token from the KV cache gives what a prefill of every token gives for it, and that an Nsight trace of the layer reads back with the ops in it. On a CPU, `tests/test_qwen3_layer.py` makes the same decode-against-prefill check at a tiny size, and `tests/test_profiling.py` checks the sqlite reading on a hand-made report. In the run, every kernel inside a case was inside one of the 13 op ranges (no unlabelled kernel time), and `torch.profiler`'s kernel time per layer agreed with Nsight's to within 1% in every case (for example 1,829.0 against 1,822.4 microseconds at prefill).

Result for the whole layer (`results/step6_measure.json`, `results/step6_measure.png`, `results/step6.log`), microseconds per layer call:

| Case | Predicted | Kernels (Nsight) | Wall, eager | Wall, CUDA graph | GPU busy | Kernels / predicted | Wall / predicted | Graph / predicted |
|---|---|---|---|---|---|---|---|---|
| prefill 2,048 | 959.3 | 1,822.4 | 1,900.3 | 1,865.5 | 96% | 1.90 | 1.98 | 1.94 |
| decode batch 1 | 117.8 | 235.0 | 717.1 | 268.4 | 33% | 1.99 | 6.09 | 2.28 |
| decode batch 8 | 136.1 | 272.8 | 769.9 | 310.7 | 35% | 2.00 | 5.66 | 2.28 |
| decode batch 64 | 282.1 | 446.7 | 832.8 | 479.8 | 54% | 1.58 | 2.95 | 1.70 |
| decode batch 256 | 782.9 | 1,043.8 | 1,403.7 | 1,073.3 | 74% | 1.33 | 1.79 | 1.37 |

Each op, as predicted / measured kernel time (Nsight) in microseconds / their ratio. Bold ratios miss by more than 2x:

| Op | prefill 2,048 | decode batch 1 | decode batch 8 | decode batch 64 | decode batch 256 |
|---|---|---|---|---|---|
| input_norm | 10.0 / 126.7 / **12.65** | 0.007 / 12.5 / **1698.55** | 0.042 / 16.9 / **406.70** | 0.32 / 22.0 / **69.69** | 1.25 / 28.0 / **22.30** |
| qkv_proj | 104.2 / 130.9 / 1.26 | 15.0 / 20.9 / 1.39 | 15.1 / 21.2 / 1.41 | 15.4 / 21.8 / 1.41 | 16.6 / 25.6 / 1.54 |
| qk_norm | 12.5 / 171.7 / **13.72** | 0.006 / 23.7 / **3778.20** | 0.049 / 25.9 / **528.62** | 0.39 / 29.2 / **74.61** | 1.57 / 38.5 / **24.62** |
| rope | 12.8 / 149.3 / **11.63** | 0.006 / 18.7 / **2983.59** | 0.050 / 20.4 / **406.33** | 0.40 / 23.8 / **59.27** | 1.60 / 31.6 / **19.72** |
| kv_write | 5.01 / 9.19 / 1.83 | 0.002 / 4.19 / **1712.29** | 0.020 / 4.60 / **235.06** | 0.16 / 5.02 / **32.05** | 0.63 / 5.39 / **8.60** |
| attention | 34.8 / 82.2 / **2.37** | 2.51 / 9.73 / **3.88** | 20.1 / 29.4 / 1.46 | 160.6 / 179.8 / 1.12 | 642.3 / 702.3 / 1.09 |
| o_proj | 69.5 / 86.6 / 1.25 | 10.0 / 16.3 / 1.63 | 10.1 / 16.0 / 1.59 | 10.3 / 14.7 / 1.42 | 11.3 / 18.0 / 1.59 |
| residual_add | 15.0 / 14.2 / 0.95 | 0.007 / 1.45 / **197.38** | 0.059 / 1.58 / **26.85** | 0.47 / 1.81 / **3.86** | 1.88 / 2.87 / 1.53 |
| post_norm | 10.0 / 125.5 / **12.53** | 0.007 / 12.1 / **1651.88** | 0.042 / 16.9 / **405.66** | 0.32 / 21.5 / **68.26** | 1.25 / 27.0 / **21.52** |
| gate_up_proj | 416.9 / 514.9 / 1.23 | 60.1 / 71.6 / 1.19 | 60.2 / 72.7 / 1.21 | 61.2 / 74.5 / 1.22 | 64.5 / 86.3 / 1.34 |
| silu_mul | 45.1 / 147.9 / **3.28** | 0.022 / 3.50 / **158.92** | 0.18 / 6.31 / **35.86** | 1.41 / 7.79 / **5.53** | 5.63 / 20.8 / **3.70** |
| down_proj | 208.5 / 249.2 / 1.20 | 30.1 / 38.8 / 1.29 | 30.1 / 39.3 / 1.31 | 30.7 / 42.9 / 1.40 | 32.6 / 54.5 / 1.67 |
| residual_add_2 | 15.0 / 14.2 / 0.95 | 0.007 / 1.50 / **204.14** | 0.059 / 1.62 / **27.59** | 0.47 / 1.89 / **4.03** | 1.88 / 2.90 / 1.54 |

What the Nsight trace showed: a layer call is 53 to 56 kernels. Each matmul is one cuBLAS kernel (names starting `nvjet_sm90_tst`), plus a `splitKreduce_kernel` for o_proj and down_proj at small batches. Attention is one cuDNN kernel (`cudnn_generated_fort_native_sd...`), plus a `lean_reduction_kernel` at decode batch 1 and 8. The eager RMSNorm is 8 kernels (`vectorized_elementwise_kernel`, `elementwise_kernel`, `reduce_kernel`), the norm on Q and K 16 (two norms), RoPE 10 (including `CatArrayBatchedCopy`, the `torch.cat` in rotate_half), the KV write and SiLU times up 2 each, and each residual add 1.

Every miss of more than 2x, explained (37 in all; the step's log lists each one with its kernel count):

- **The eager norms, RoPE and SiLU at prefill (11 to 14x; SiLU 3.3x).** The roofline counts one pass over memory for each op. In eager PyTorch, RMSNorm is 8 kernels, and each one reads and writes a whole tensor, several of them in float32 (twice the bytes of bf16); RoPE is 10. So these ops move many times the minimum bytes. SiLU times up is 2 kernels, which by my count moves 5 arrays where the minimum is 3 (1.7x); the rest of its 3.3x I didn't measure. This is the miss step 7 fixes for the add and the norm.
- **Every small op at decode (from 3.7x to 3,778x).** At decode these ops touch a few kilobytes to a few megabytes, so their roofline time is nanoseconds, but each kernel takes about 1.5 to 2 microseconds however little it does (input_norm: 12.5 microseconds for 8 kernels at batch 1): the residual add, one kernel, takes 1.45 microseconds at batch 1 and 2.87 at batch 256, where 256 times the bytes would predict 1.88. The ratio then mostly counts kernels. The roofline has no term for a kernel's fixed cost.
- **Attention at prefill (2.4x)** is compute-bound. The cuDNN kernel ran at 34.76 / 82.21 of peak, 42% of 989 TFLOP/s, on 2,048 causal tokens. Step 8 times the same call alone (SDPA's default at 2,048 tokens, 85 microseconds) and gets nearly the same time, and shows that the rate rises with the length.
- **Attention at decode batch 1 (3.9x).** It reads 8 MB of KV cache, about 2.5 microseconds at full bandwidth; it took 9.7, in two kernels. At batch 64 and 256, where it reads 537 MB and 2,147 MB, it lands at 1.12x and 1.09x, about 2.99 and 3.06 TB/s by my division of the bytes by the time, 89% and 91% of the datasheet's 3.35.

And the wall time: at decode batch 1 and 8 the GPU was busy only 33% and 35% of the wall time. The CPU launching 56 kernels one by one is slower than the GPU running them, which is the "launch overhead" in the check: a CUDA graph cut decode batch 1 from 717.1 to 268.4 microseconds. At prefill the GPU was busy 96% of the time and the graph saved 2%.

The ops that are within 2x: all four matmuls in every case (1.19x to 1.67x: at prefill the cuBLAS kernels ran at 80% to 84% of the dense bf16 peak, at decode at 60% to 84% of the bandwidth), attention from decode batch 8 on, the residual adds at prefill and at batch 256, and the KV write at prefill (1.83x).

What it shows for success criterion 13 (predicted within 2x of measured for memory-bound operations): not met as written, 24 of 60 memory-bound ops are within 2x. But the ops that take most of the time are: at decode batch 256 the matmuls and attention make up 98% of the predicted time and all land within 1.09x to 1.67x, and the whole layer's kernel time is within 2x of the prediction in four of the five cases (1.33x to 1.99x; decode batch 8 is 2.005x). The misses are small element-wise ops, which cost a fixed few microseconds per kernel at decode and many passes over memory in eager PyTorch, and wall time at small batch, which is launch overhead.

What surprised me: the two residual adds at prefill took 14.2 microseconds against 15.0 predicted, a ratio of 0.95, which is faster than the bandwidth allows if every byte came from HBM. Each reads two 16.8 MB tensors, one of them just written by the previous kernel, and I think it is read from the H100's L2 cache (50 MB, [NVIDIA's Hopper architecture post](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)); I didn't measure cache hits. Second, my per-op `torch.profiler` numbers were wrong: they came out about twice Nsight's for a one-kernel op, and up to ten times for an op of many small kernels, while the per-layer totals agreed. I think the cause is that torch.profiler turns every Kineto event into an event, GPU-side copies of my labelled ranges included, and my code summed both copies, so each op counted its kernels plus its whole span on the GPU, idle gaps included. The numbers fit that: at decode batch 1 the per-op profiler times add up to about 1,000 microseconds, Nsight's kernel time (235) plus about the eager wall time (717). It also fits torch's code: `FunctionEvent.device_time_total` returns the kernel sum for a CPU-side event and its own start-to-end span for a GPU-side one ([torch/autograd/profiler_util.py at v2.16.0](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/autograd/profiler_util.py), lines 934 to 955). Why the layer total was not doubled the same way I don't know; my guess is that the profiler made a GPU-side copy only of the innermost ranges. I can't check either without another GPU run. The committed `profiler_us` column in `step6_measure.json` has that error; the per-op tables here use Nsight only. `profiling.profiler_op_times` now counts only the CPU-side copy (a test covers it), but that fix has not run on a GPU.

What it leaves out: the full Nsight report (`step6.nsys-rep`, the timeline) stayed on the rented machine and was deleted with it; only the per-op sums in the result file are kept. One run, 20 calls per profile, 50 timed calls per wall time. The roofline uses datasheet peaks, not peaks I measured on this GPU.

#### Step 7 · Fuse

Status: ran on 31 December 2026 on one H100, in 8 minutes 10 seconds, most of it Helion's tuning. Run: `./run.sh step7`

Check: All four versions agree with eager PyTorch within bf16 tolerance. Don't be surprised if `torch.compile` gets close, since it fuses this pattern on its own.

What it does: between attention and the MLP, the layer adds the attention output to the residual stream and normalises the sum. Both the sum (carried on to the next add) and the normalised value (fed to the MLP) are needed. Unfused, PyTorch runs it as several kernels, each reading and writing the whole tensor; fused, one kernel reads x, the residual and the weight once and writes both results once. `solution/addnorm.py` has the eager reference (rounding where Qwen3 rounds: the sum in bf16, the norm in float32), the minimum byte count (four arrays of rows x hidden, plus the weight) and the `torch.compile` version. `solution/addnorm_triton.py` is the Triton kernel, one program per row, written by hand. `solution/addnorm_helion.py` is the same in [Helion](https://github.com/pytorch/helion), which turns a loop over tiles of PyTorch code into a Triton kernel and picks block sizes and warps by timing many settings (`autotune_effort="quick"`, a fixed random seed). The kernels write the new residual to a new tensor instead of over the old one, so the same inputs can be timed many times.

First the check: at five shapes, including 7 and 333 rows and widths of 3,584 and 1,000, the other three versions must match eager PyTorch with `torch.testing.assert_close` at its bf16 defaults (relative 1.6e-2, absolute 1e-5), or the step stops. Then, at Qwen3-8B's width of 4,096 and 1 to 131,072 rows, it times each version and a plain copy of the same number of bytes (a practical ceiling) with `triton.testing.do_bench`, which times each call with CUDA events and clears the L2 cache before each one by writing a 256 MB buffer ([testing.py](https://github.com/triton-lang/triton/blob/v3.9.0/python/triton/testing.py) and [driver.py](https://github.com/triton-lang/triton/blob/v3.9.0/third_party/nvidia/backend/driver.py) in triton 3.9.0). For each it reports the median time, GB/s from the minimum bytes, and the share of the 3.35 TB/s datasheet bandwidth (the lab's success criterion 14).

How it is checked: the agreement check ran on the GPU twice, in `./run.sh tier1-test` and at the start of the step. On Linux CPUs (CI), `tests/test_fused_cpu.py` runs the Triton kernel in interpreter mode against eager, allowing one bf16 step on the residual and three on the output, because Triton 3.9.0's interpreter rounds float32 to bf16 toward zero while the compiled kernel rounds to nearest, as PyTorch does (`cast_impl` in [interpreter.py](https://github.com/triton-lang/triton/blob/v3.9.0/python/triton/runtime/interpreter.py) passes no rounding mode).

Result of the check (`results/step7_fuse.json`): all three versions passed at all five shapes. The Triton and Helion kernels gave exactly eager's numbers, both outputs, at every shape (0 bf16 steps). `torch.compile` gave exactly eager's new residual, and its normalised output differed by up to 1 bf16 step (2 at 5 rows of 1,000). I didn't read the code Inductor generated, so I can't say which rounding it skips.

Result of the timing (`results/step7_fuse.json`, `results/step7_fuse.png`, `results/step7.log`): median microseconds per call, and share of 3.35 TB/s:

| Rows of 4,096 | eager PyTorch | torch.compile | Triton | Helion | plain copy |
|---|---|---|---|---|---|
| 1 | 23.81 (0.1%) | 5.02 (0.2%) | 5.70 (0.2%) | 4.93 (0.2%) | 4.22 (0.3%) |
| 16 | 32.61 (0.5%) | 5.54 (2.9%) | 5.65 (2.8%) | 5.02 (3.2%) | 4.54 (3.5%) |
| 256 | 43.52 (5.8%) | 8.16 (30.7%) | 7.46 (33.6%) | 6.24 (40.2%) | 7.33 (34.2%) |
| 2,048 | 159.39 (12.6%) | 28.51 (70.3%) | 27.71 (72.3%) | 27.01 (74.2%) | 27.58 (72.6%) |
| 8,192 | 561.98 (14.3%) | 95.65 (83.8%) | 94.32 (85.0%) | 94.85 (84.5%) | 94.24 (85.0%) |
| 32,768 | 2,141.58 (15.0%) | 364.59 (87.9%) | 361.25 (88.7%) | 358.05 (89.5%) | 361.92 (88.6%) |
| 131,072 | 8,441.86 (15.2%) | 1,447.81 (88.6%) | 1,434.72 (89.4%) | 1,411.65 (90.8%) | 1,421.74 (90.2%) |

What it shows: the three fused versions are within a few percent of each other and of the plain copy at every size from 2,048 rows up, and 5.8 to 6.0 times faster than eager at 131,072 rows (8,441.86 against 1,411.65 to 1,447.81 microseconds). Eager stays at 15% of the bandwidth because it runs several kernels with float32 temporaries (step 6 counted 8 kernels for the norm alone). For success criterion 14 (a fused kernel at 70 to 80% or more of peak HBM bandwidth): met from 2,048 rows up by all three, at 70.3% (torch.compile) to 74.2% (Helion), rising to 88.6% to 90.8% at 131,072 rows. Below 2,048 rows the arrays are too small: at 1 and 16 rows every version, the copy included, takes about 4 to 6 microseconds, the cost of one launch and one small kernel, whatever the bytes. One decode step of the layer has batch-size rows, so at decode this fused op stays in that fixed-cost region.

Helion chose one row per program up to 8,192 rows, then 4 rows at 32,768 and 2 at 131,072, with 8 to 32 warps; its tuning took 42 to 90 seconds per shape (the configs are in the result file).

What surprised me: how close `torch.compile` came. It was within 1% to 3% of my hand-written Triton kernel from 2,048 rows up without my writing any kernel; the brief warned about this. And Helion's kernel, which I wrote as six lines of PyTorch in a loop, was the fastest of the three at most sizes and slightly faster than the plain `copy_` of the same bytes at the largest (1,411.65 against 1,421.74 microseconds, with no overlap between their 20th to 80th percentiles), so in this run `copy_` was not a ceiling.

What it leaves out: bf16 and a width of 4,096 only, forward only, one run. The minimum byte count assumes nothing is read from cache; `do_bench` clears L2 between calls, and no row is above 100%.

#### Step 8 · Attention curve

Status: ran on 31 December 2026 on one H100 (80 GB). Run: `./run.sh step8`

Check: Naive attention builds the full score matrix, so its memory grows with the square of the length and it runs out of memory first. SDPA and FlashAttention stay linear in memory.

What it does: causal attention with Qwen3-8B's attention shape (32 query heads, 8 K/V heads, head dimension 128, bf16, batch 1), forward only, at 1,024 to 32,768 tokens, in four versions (`solution/attention.py`):

- naive PyTorch: the full score matrix, a mask, softmax, then V. At its peak it holds two score matrices (scores and probabilities) of heads x T x T numbers each;
- PyTorch SDPA with its default choice of kernel. In torch 2.16 on an H100 with a recent cuDNN, its first choice is cuDNN's attention, then FlashAttention-2 (`priority_order` in [sdp_utils.cpp](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp)); the step records the kernel names it launched;
- SDPA with its FlashAttention-2 backend forced;
- Dao-AILab's FlashAttention: `flash-attn-4` 4.0.0b45 (a pre-release), the CuTe DSL version, which has kernels for the H100 (SM 9.x) as well as Blackwell. The older `flash-attn` 2.8.3.post2 package publishes only source on PyPI and no prebuilt wheel for torch 2.16 (checked on 31 December 2026), so it would have had to be compiled on the GPU machine.

First the check: at 1,000 tokens every version must match PyTorch's math backend run in float32, with at most twice the error of the naive version in bf16, the rule FlashAttention's own tests use (for example `assert (out - out_ref).abs().max().item() <= 2 * (out_pt - out_ref).abs().max().item()` in [tests/test_flash_attn.py at v2.8.3.post2](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post2/tests/test_flash_attn.py), line 704). Then for each length: median time (`do_bench`), TFLOP/s (causal FLOPs: 4 x head dimension per query-key pair), and the extra GPU memory one call allocates beyond its inputs (`torch.cuda.max_memory_allocated`). A version that runs out of memory is recorded as such and not tried at longer lengths.

Result (`results/step8_attention.json`, `results/step8_attention.png`, `results/step8.log`). The check passed: the naive version's largest error against float32 was 0.0145, and all three fused versions had 0.0079 (allowed: 0.0291). SDPA's default choice launched `cudnn_generated_fort_native_sdpa_sm90_flash_fprop_wgmma_f16_...`, cuDNN's attention, as the priority order says. Milliseconds per call, TFLOP/s in brackets:

| Tokens | naive PyTorch | SDPA default (cuDNN) | SDPA, FlashAttention-2 backend | flash-attn-4 |
|---|---|---|---|---|
| 1,024 | 0.324 (26.5) | 0.036 (238.8) | 0.066 (129.6) | 0.028 (309.6) |
| 2,048 | 1.217 (28.2) | 0.085 (402.6) | 0.166 (206.9) | 0.069 (498.5) |
| 4,096 | 5.199 (26.4) | 0.257 (534.0) | 0.508 (270.7) | 0.219 (627.7) |
| 8,192 | 22.287 (24.7) | 0.916 (600.1) | 1.706 (322.3) | 0.792 (693.9) |
| 16,384 | 70.438 (31.2) | 3.648 (602.9) | 6.453 (340.8) | 3.454 (636.8) |
| 32,768 | out of memory | 14.167 (620.9) | 24.752 (355.4) | 13.788 (638.0) |

Extra GPU memory per call, GiB:

| Tokens | naive PyTorch | SDPA default (cuDNN) | SDPA, FlashAttention-2 backend | flash-attn-4 |
|---|---|---|---|---|
| 1,024 | 0.126 | 0.008 | 0.008 | 0.008 |
| 4,096 | 2.016 | 0.031 | 0.032 | 0.031 |
| 16,384 | 32.250 | 0.125 | 0.127 | 0.125 |
| 32,768 | out of memory | 0.250 | 0.254 | 0.250 |

The check passes: the naive version's memory grows 4.0 times each time the length doubles, the fused versions' 2.0 times, and only the naive version ran out of memory. At 32,768 tokens it had allocated one 64 GiB score matrix and failed to allocate the second (the GPU has 79.18 GiB); at 16,384 its 32.25 GiB is the two 16 GiB matrices and the 0.25 GiB mask. The fused versions' extra memory is the output tensor: 0.25 GiB at 32,768 tokens is 32 x 32,768 x 128 bf16 numbers.

What it shows, with the memory hierarchy: causal attention's work grows with T squared, so the times grow toward 4 times per doubling of the length. The naive version's grows 3.2 to 4.3 times at every length; the fused versions' only 2.4 to 2.5 times from 1,024 to 2,048 tokens, and 3.8 to 4.4 times from 8,192 tokens on. What differs is where the score matrix lives. The naive version writes it to HBM and reads it back in each of its passes (the matmul, the scaling, the mask, softmax, the matmul with V), so its time is set by memory traffic: it stays at 24.7 to 31.2 TFLOP/s, about 3% of the peak, at every length. By my count of those passes, at 16,384 tokens it reads or writes the 17.2 GB matrix 8 times, which would take about 41 ms at 3.35 TB/s, against 70.4 ms measured; I didn't profile it to see where the rest goes. The fused kernels keep each tile of scores in on-chip memory (registers and shared memory) and never write the matrix, so they are compute-bound: their rate rises from 1,024 tokens (where there are too few tiles to fill the GPU's SMs and the fixed costs show) to 8,192, then stays flat, at 600 to 700 TFLOP/s for cuDNN and flash-attn-4 (61% to 70% of 989) and 320 to 355 for PyTorch's FlashAttention-2 kernel.

What surprised me: PyTorch's own FlashAttention-2 backend was 1.7 to 2.3 times slower than cuDNN and flash-attn-4 from 4,096 tokens on. FlashAttention-2 was written for the A100 and doesn't use Hopper's warpgroup matrix instructions (`wgmma`), which the cuDNN kernel's name shows it uses; that is my reading of the names, not something I profiled. Also, the default SDPA (cuDNN) was within 3% to 6% of flash-attn-4 from 16,384 tokens on, and up to 30% slower at 1,024, so on this GPU the default choice is a good one for long sequences. And flash-attn-4's own numbers moved between steps 8 and 9 at the same shape: at 16,384 tokens forward, 3.454 ms in step 8 and 3.130 ms in step 9 (10% faster); at 8,192 tokens the other way, 0.792 ms and 0.851 ms (7% slower). From that one pair of runs I'd read differences under about 10% between runs as noise, which is a rough guess.

What it leaves out: forward only (step 9 has the backward), batch 1, one head dimension, bf16, causal only, one run.

#### Step 9 · Stretch: FlashAttention-2 in Triton

Status: ran on 31 December 2026 on one H100. Run: `./run.sh step9`

What it does: `solution/flash_triton.py` is my FlashAttention-2 forward pass in Triton, the part of [CS336 assignment 2](https://github.com/stanford-cs336/assignment2-systems) that asks for one (my own code, not the assignment's). Each program owns 128 query rows of one head and walks over the keys 64 at a time, keeping a running maximum, a running sum of exponentials and a running output, which it rescales when the maximum grows; with a causal mask it stops at its diagonal. It stores the log-sum-exp for the backward pass, which is plain PyTorch: it recomputes the probabilities from the log-sum-exp and applies FlashAttention-2's gradient formulas, building the full T x T matrices, so the backward pass needs memory that grows with T squared. Grouped-query attention is supported. It uses 128 x 64 blocks, 8 warps and 3 stages, picked by me and not tuned. Triton's own [fused attention tutorial](https://github.com/triton-lang/triton/blob/v3.9.0/python/tutorials/06-fused-attention.py) (lines 132 to 151) autotunes over 64 or 128 query rows by 32, 64 or 128 keys, 2 to 4 stages and 4 or 8 warps, and on an H100 its filter drops every block smaller than 128 x 128 with 8 warps, this one included.

First the check: the output and the gradients of q, k and v must match PyTorch's math backend in float32, causal and not, at 512 and 1,000 tokens (1,000 is not a multiple of the tiles), with 8 query heads on 2 K/V heads, with at most twice the error of plain bf16 PyTorch. Then it times the forward pass at 1k to 16k tokens and forward plus backward at 1k to 8k, against SDPA's FlashAttention-2 backend and `flash-attn-4`, and reports TFLOP/s (forward plus backward counted as 3.5 times the forward's FLOPs: five matmuls against two).

How it is checked: on Linux CPUs, `tests/test_fused_cpu.py` runs the forward kernel in interpreter mode against SDPA and checks the backward formulas against autograd. On the GPU, `./run.sh tier1-test` checked the forward against float32 at 777 tokens.

Result (`results/step9_flash_triton.json`, `results/step9_flash_triton.png`, `results/step9.log`). All 16 checks passed (4 tensors, 2 lengths, causal and not); the largest error was 0.0249 on dV at 1,000 causal tokens, where 0.0635 was allowed. Milliseconds per call, TFLOP/s in brackets:

| Tokens | Forward: mine | Forward: SDPA FlashAttention-2 | Forward: flash-attn-4 | Fwd + bwd: mine | Fwd + bwd: SDPA FlashAttention-2 | Fwd + bwd: flash-attn-4 |
|---|---|---|---|---|---|---|
| 1,024 | 0.069 (124.7) | 0.060 (142.6) | 0.027 (317.2) | 1.889 (15.9) | 0.247 (121.7) | 0.262 (114.7) |
| 2,048 | 0.185 (185.8) | 0.164 (209.8) | 0.070 (487.6) | 6.902 (17.4) | 0.652 (184.6) | 0.329 (365.8) |
| 4,096 | 0.602 (228.3) | 0.503 (273.4) | 0.221 (622.3) | 25.981 (18.5) | 1.972 (244.0) | 0.947 (507.8) |
| 8,192 | 2.179 (252.4) | 1.735 (316.9) | 0.851 (646.0) | 101.857 (18.9) | 6.598 (291.7) | 3.217 (598.2) |
| 16,384 | 8.220 (267.5) | 6.275 (350.4) | 3.130 (702.7) | not run | not run | not run |

What it shows: my forward kernel, a short Triton kernel with untuned blocks, reached 87% of PyTorch's FlashAttention-2 kernel at 1,024 tokens and 76% at 16,384, and 37% to 39% of flash-attn-4 from 4,096 tokens on. My backward pass, in plain PyTorch, is what the forward kernel avoids: it builds the T x T matrices in float32 and stays at 16 to 19 TFLOP/s; at 8,192 tokens my forward plus backward took 32 times as long as flash-attn-4's. A Triton backward would be the next step.

What surprised me: at 1,024 tokens flash-attn-4's forward plus backward had a median of 0.262 ms against PyTorch's FlashAttention-2's 0.247 ms, although its forward alone was more than twice as fast. But flash-attn-4's calls there spread from 0.238 to 0.278 ms (20th to 80th percentile), which contains 0.247, so in this run the two are not clearly apart at that length. I didn't look into the spread.

What it leaves out: no Triton backward, no tuning of block sizes or warps, one head dimension, one run.

#### Running Tier 1

The run above used one H100: Google Cloud's a3-highgpu-1g, which is sold as spot only, at $6.59 an hour in us-central1 (`gpu/README.md`). There was no L4 dry run; `FLAB_SMALL=1` (sizes that fit one L4, writing to `outputs/` only) has not been used on a GPU.

```bash
TERMINATION_ACTION=STOP gpu/gcp.sh create lab01 a3-highgpu-1g us-central1-a
gpu/gcp.sh setup lab01
gpu/gcp.sh run lab01 01-gpu tier1
gpu/gcp.sh log lab01 01-gpu          # until it prints "wrote results/step9_flash_triton.json"
gpu/gcp.sh fetch lab01 01-gpu
gpu/gcp.sh delete lab01
```

For a dry run on one L4, create a `g2-standard-8` instead and run `FLAB_SMALL=1 gpu/gcp.sh env lab01 FLAB_SMALL` before `run` (`gcp.sh env` puts the variable in the file `gcp.sh run` loads).

`./run.sh tier1` installs Nsight Systems (`tier1/install_nsys.sh`: version 2026.5.2 from NVIDIA's CUDA apt repository, unless that version is already there; on the image used, Google's Deep Learning VM `common-cu129-ubuntu-2404-nvidia-580`, it wasn't, and the repository had to be added), runs the GPU tests (`./run.sh tier1-test`, which stop everything if a kernel disagrees with PyTorch), then steps 5 to 9. A step whose result file exists is skipped, so after a spot machine was taken back (with `TERMINATION_ACTION=STOP`, which keeps the disk), `gpu/gcp.sh start lab01` and the same `run` command carry on. `--force` on a step measures it again. Each step appends what it prints to `results/<step>.log`. In the committed logs I removed package downloads, progress bars and Helion's tuning search, and replaced the rented machine's home folder and user name; each log's first line says so.

Nothing in Tier 1 downloads a model: the layer has random weights, and the config is committed. No Hugging Face token is needed.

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

The course's success criteria for the whole lab.

- [ ] Predicted times land within 2× of measured for memory-bound operations. Not met as written: on the H100, 24 of 60 memory-bound ops landed within 2x (step 6). The matmuls and attention from batch 8 on did, within 1.09x to 1.67x, and they make up 98% of the predicted time at batch 256; the misses are small element-wise ops (several kernels each in eager PyTorch, and a fixed cost of a few microseconds per kernel at decode) and attention at batch 1.
- [x] Your fused kernel reaches at least 70–80% of peak HBM bandwidth. On the H100 (step 7) the fused residual add + RMSNorm reaches 70.3% (torch.compile), 72.3% (Triton) and 74.2% (Helion) of 3.35 TB/s from 2,048 rows of 4,096, and 88.6% to 90.8% at 131,072 rows; below 2,048 rows it is under 70%. On my Mac (step 4), my fused Metal kernels pass 70% of the M1 Pro's published peak from 128 MiB per array (RMSNorm, 78.0%) or 64 MiB (SwiGLU, 74.0%) and reach 87.9% and 87.3% at the largest sizes.
- [x] For each decode batch size you can say whether the layer is memory- or compute-bound, and why. Step 5: memory-bound at every batch from 1 to 256. The matmuls do about batch-size FLOP per byte (236 at batch 256, under the ridge of 295), and from batch 64 on, attention's KV cache reads (4 FLOP per byte) take most of the time. Step 6 measured the decode matmuls at 60% to 84% of the bandwidth and attention at batch 64 and 256 at 89% and 91%.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs: the 14 puzzle kernels and the general-case checks (step 1), the Triton puzzles (step 2, skipped on a Mac because Triton isn't installed), the bandwidth arithmetic (step 4), the starter imports, and the committed result files. The tests marked `mac` need MLX and run with `uv run pytest -m mac`: the Metal kernels against their references, and the lazy-timer check. `scripts/run_all.sh` runs both on my Mac. On 26 December 2026 the lab's tests gave 78 passed and 2 skipped on my Mac (the 2 are the Triton tests).

Tier 1 adds CPU tests (marked `cpu`, so CI runs them): the roofline sheet and the brief's step 5 check (`test_roofline.py`), the layer's KV cache and attention at a tiny size (`test_qwen3_layer.py`), reading kernel times from profiler events and from a hand-made Nsight Systems export (`test_profiling.py`), and the eager reference, naive attention and both Triton kernels in interpreter mode (`test_fused_cpu.py`; the Triton parts are skipped on a Mac). `tests/test_tier1_gpu.py` holds the GPU checks (marked `gpu`): the three fused versions against eager, the four attention versions and mine against float32 math, the layer on the GPU, and reading an Nsight trace back. `./run.sh tier1-test` runs them in the Tier 1 environment; `./run.sh tier1` runs them before any step. `tests/test_results.py` checks each Tier 1 result file (the brief's checks as they apply to the committed numbers, and that `gpu_runs.json` exists), and checks that no result or log holds my home folder, user name, machine name, a token, a key or an IP address.

On 31 December 2026, with the Tier 1 results in place, the CPU tests gave 97 passed and 10 skipped on my Mac, and 110 passed and 2 skipped in a Linux container (python:3.12-slim on arm64, with Triton). The GPU tests gave 18 passed on the H100, before the steps ran (`results/tier1-test.log`).

The tests don't cover the puzzles' read and write budgets (step 1) or the Metal code beyond the outputs it produces.

## Results

Result files are in `results/`, each with the date, hardware, OS, Python version and package versions. The `.log` next to a file is what the step printed.

- `step1_gpu_puzzles.json`: the 17 puzzle checks on the CUDA simulator, on my Mac.
- `step2_triton_puzzles.json`: the 12 Triton puzzles in interpreter mode, from a GitHub Actions runner.
- `step3_metal_kernels.json`: correctness of the Metal kernels and their timings at one size.
- `step4_bandwidth.json`, `step4_bandwidth.png`: achieved bandwidth at nine sizes.

Tier 1, from one H100 run on 31 December 2026:

- `step5_roofline.json`, `.png`, `step5.log`: the roofline sheet (computed on the same machine's CPU).
- `step6_measure.json`, `.png`, `step6.log`: the layer measured, per op and per case, against the predictions. Its `profiler_us` column per op is double counted (see step 6); use `nsys_us`.
- `step7_fuse.json`, `.png`, `step7.log`: the fused residual add + RMSNorm, its agreement check and Helion's chosen configs.
- `step8_attention.json`, `.png`, `step8.log`: the attention curve, time and memory.
- `step9_flash_triton.json`, `.png`, `step9.log`: my FlashAttention-2, its checks and timings.
- `tier1-test.log`: the GPU tests, run before the steps.
- `gpu_runs.json`: the machine, hours and cost, written by hand.

The Tier 1 logs were cut down after the run (package downloads, progress bars and Helion's tuning search removed; the rented machine's home folder and user name replaced); their first line says so.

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
