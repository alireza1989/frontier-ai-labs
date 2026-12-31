# Lab 01 · Roofline your own kernels

Course chapter 03, "How a GPU spends its time", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `gpu`.

This lab is about where GPU time goes. On a laptop it works through GPU Puzzles and Triton Puzzles, writes a fused RMSNorm and a fused SwiGLU kernel in Metal through MLX, and measures what share of the chip's memory bandwidth they reach. On rented GPUs it predicts the time of each part of a Qwen3-8B layer from the roofline model, profiles it, and writes fused kernels in Triton and Helion.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

- Tier 0 (steps 1 to 4) is written and has run. Steps 1, 3 and 4 ran on my Mac (M1 Pro, 16 GB) on 26 December 2026, in 2.5, 1.9 and 12.8 seconds. Step 2 ran on a GitHub Actions Linux runner, because Triton can't be installed on a Mac and Docker Desktop on my Mac wouldn't start containers that day. Every check passed.
- Tier 1 (steps 5 to 9) is written and has not run. Step 5 is arithmetic and runs on any CPU; steps 6 to 9 need an NVIDIA GPU, and I wrote them for one H100. The CPU tests pass on my Mac and in a Linux container (where the Triton kernels run in interpreter mode), but no Tier 1 code has run on a GPU yet, and no Tier 1 number is in this README.
- Tier 2 (steps 10 to 12) is not written. It needs a B200 (see `gpu/BACKLOG.md` at the top of the repo).

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A Mac with Apple silicon for the Metal kernel (steps 3 and 4). GPU Puzzles run on numba's CUDA simulator on any CPU. Triton Puzzles need Linux, because Triton has no macOS wheels; CI runs them. | $0, 6–8 h |
| Tier 1 | Step 5: any CPU. Steps 6 to 9: one rented H100 on Linux, with Nsight Systems (`./run.sh install-nsys` installs it); one L4 for a small dry run. | about 5 GPU-hours, $10–20 |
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

Steps 6 to 9 run on Linux with an NVIDIA GPU, in the Tier 1 environment (`tier1/`). Step 5 is arithmetic and runs anywhere. None of them has run yet. "Running Tier 1" below says how to run them all on a rented machine.

#### Step 5 · Roofline sheet

Status: not run yet. Needs: any CPU (it predicts for an H100 but measures nothing). Run: `./run.sh step5` (add `--check-hub` to check the committed config against the Hub first)

Check: At decode, each bf16 weight costs 2 bytes and gives about 2 FLOPs per token, so intensity is roughly the batch size in FLOP/byte. An H100 SXM's ridge is near 300 (989 TFLOPS ÷ 3.35 TB/s), so decode at batch 1 to 256 stays memory-bound (256 sits just under the ridge) and the 2,048-token prefill is compute-bound.

What it does: the roofline model says a piece of GPU work takes at least as long as the slower of two limits: doing its arithmetic at the chip's peak FLOP rate, or moving its bytes at the chip's peak memory bandwidth. Which one wins depends on the work's arithmetic intensity, FLOPs divided by bytes. Below the ridge point (peak FLOP/s divided by bandwidth) a kernel is memory-bound; above it, compute-bound.

`solution/roofline.py` reads Qwen3-8B's `config.json` (committed unchanged in `configs/qwen3-8b.json`, from the Hub at commit [b968826](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json)) and splits one decoder layer into the 13 ops that step 6 runs: the input RMSNorm, the fused Q/K/V projection, the per-head RMSNorm on Q and K, RoPE, the KV cache write, attention, the output projection, a residual add, the second RMSNorm, the fused gate/up projection, SiLU times up, the down projection and the second residual add. For each it counts the FLOPs and the least number of bytes the op must move (every input read once, every output written once, bf16), and predicts its time from the H100 SXM datasheet: 989 TFLOP/s of dense bf16 and 3.35 TB/s ([NVIDIA's H100 page](https://www.nvidia.com/en-us/data-center/h100/); the 1,979 TFLOPS on the page is with sparsity). The layer's prediction is the sum of its ops, since they run one after another.

The cases are the brief's: prefill of 2,048 tokens, and decode of one token at batch 1, 8, 64 and 256. The brief gives no context length for decode, so each sequence has 2,048 tokens in its KV cache, as if it had just read a 2,048-token prompt (`--context` changes it).

The step prints a table per case (GFLOP, MB, FLOP per byte, memory- or compute-bound, predicted microseconds per op and for the layer) and one sentence per case on whether it is memory- or compute-bound and why. It writes `results/step5_roofline.json` and `results/step5_roofline.png` (the roofline with each case's matmuls and whole layer on it).

How it is checked: `tests/test_roofline.py` turns the check into asserts: the matmuls' intensity at decode lies between 0.9 times the batch size and the batch size (a little under, because activations are read and written too), the H100 ridge is between 290 and 300, every decode case is memory-bound with batch 256 between 75% and 100% of the ridge, and the prefill is compute-bound. It also checks the config file's SHA-256, the layer's weight count, the causal pair count, and that attention at decode does 4 FLOPs per byte of KV cache: 32 query heads share 8 K/V heads, so each cached token's 4 KB of K and V serve 4 x 128 x 32 FLOPs, whatever the batch.

What to know before reading the results: the brief's "intensity is roughly the batch size" is about the weight matmuls. With a KV cache, attention reads every cached token for every sequence and does about 4 FLOPs per byte, so the whole layer's intensity at decode is far below the batch size, and at large batch attention's bytes outgrow the weights. The sheet shows both. Result: none yet.

#### Step 6 · Measure

Status: not run yet. Needs: one H100 (Linux) and Nsight Systems (`./run.sh install-nsys`); one L4 for a `FLAB_SMALL=1` dry run. Run: `./run.sh step6` (`--no-nsys` skips the Nsight Systems trace)

Check: Warm up, wrap timings in `torch.cuda.synchronize()`, and compare with kernel durations in the Nsight timeline. Large misses on small cases are usually launch overhead, not the roofline.

What it does: `solution/qwen3_layer.py` is one Qwen3-8B decoder layer in plain PyTorch, following Qwen3's modeling code in transformers, with random bf16 weights (timing doesn't depend on the values, so nothing is downloaded). Two things differ from transformers, both the way serving engines do it: Q, K and V come from one matrix multiply, and so do gate and up. Each op runs inside a labelled range with the same 13 names as step 5. For every case of step 5 the step records:

- wall time per layer call: the median of 50 calls after 10 warm-up calls, each followed by `torch.cuda.synchronize()` before the clock stops (`flab.time_fn`);
- the same with the layer captured once in a CUDA graph and replayed, which removes the CPU's work of launching each kernel; the gap between the two is launch overhead;
- GPU kernel time per op and per layer from `torch.profiler`, summed from the kernels each labelled range launched ([`FunctionEvent.device_time_total` in torch 2.16.0](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/autograd/profiler_util.py));
- GPU kernel time per op, the number of kernels per op and their names, from an Nsight Systems trace of the same layer in a separate process (`solution/nsys_target.py`, NVTX ranges with the same names). `solution/profiling.py` reads the trace's sqlite export and gives each kernel to the innermost range around its launch call, the join in NVIDIA's own example ["Rename CUDA kernels with NVTX"](https://archive.docs.nvidia.com/nsight-systems/2022.4/nsys-exporter/examples.html).

Then it divides each measured time by the step 5 prediction for the GPU it runs on (H100 SXM or L4 datasheet numbers, chosen from the GPU's name; another GPU needs `--peak-tflops` and `--peak-tbs`), lists every op that misses by more than 2x either way with its kernel count and kernel names, and counts how many memory-bound ops land within 2x (the lab's success criterion 13). Kernel time is compared with the prediction for each op; wall time and graph time are compared for the whole layer, and the "busy" column is kernel time divided by wall time. It writes `results/step6_measure.json` and `results/step6_measure.png` (each op's measured time against its prediction, log scales, with the 2x lines). The full Nsight report stays on the machine in `outputs/solution/step6_nsys/step6.nsys-rep`; copy it back with `gcloud compute scp` to open the timeline in the Nsight Systems GUI.

How it is checked: before step 6 runs, `./run.sh tier1-test` checks that the layer runs on the GPU and that decoding the last token from the KV cache gives what a prefill of every token gives for it, and that an Nsight trace of the layer can be read back with the ops in it. On a CPU, `tests/test_qwen3_layer.py` makes the same decode-against-prefill check at a tiny size in float32, checks attention against a per-head loop and that the labelled ranges are exactly step 5's ops, and `tests/test_profiling.py` checks the sqlite reading on a hand-made report.

Explaining the misses: the step gives the facts (predicted time, measured kernel time, kernel count and names, GPU busy share, graph against eager). The explanations go here after the run. Result: none yet.

#### Step 7 · Fuse

Status: not run yet. Needs: one H100 (Linux); one L4 for a `FLAB_SMALL=1` dry run. Run: `./run.sh step7`

Check: All four versions agree with eager PyTorch within bf16 tolerance. Don't be surprised if `torch.compile` gets close, since it fuses this pattern on its own.

What it does: between attention and the MLP, the layer adds the attention output to the residual stream and normalises the sum. Both the sum (carried on to the next add) and the normalised value (fed to the MLP) are needed. Unfused, PyTorch runs it as several kernels, each reading and writing the whole tensor; fused, one kernel reads x, the residual and the weight once and writes both results once. `solution/addnorm.py` has the eager reference (rounding where Qwen3 rounds: the sum in bf16, the norm in float32), the minimum byte count (four arrays of rows x hidden, plus the weight) and the `torch.compile` version. `solution/addnorm_triton.py` is the Triton kernel, one program per row, written by hand. `solution/addnorm_helion.py` is the same in [Helion](https://github.com/pytorch/helion), which turns a loop over tiles of PyTorch code into a Triton kernel and picks block sizes and warps by timing many settings (`autotune_effort="quick"`, a fixed random seed). The kernels write the new residual to a new tensor instead of over the old one, so the same inputs can be timed many times.

First the check: at five shapes, including 7 and 333 rows and widths of 3,584 and 1,000, the other three versions must match eager PyTorch with `torch.testing.assert_close` at its bf16 defaults (relative 1.6e-2, absolute 1e-5), or the step stops. Then, at Qwen3-8B's width of 4,096 and 1 to 131,072 rows, it times each version and a plain copy of the same number of bytes (a practical ceiling) with `triton.testing.do_bench`, which times each call with CUDA events and clears the L2 cache before each one by writing a 256 MB buffer ([testing.py](https://github.com/triton-lang/triton/blob/v3.9.0/python/triton/testing.py) and [driver.py](https://github.com/triton-lang/triton/blob/v3.9.0/third_party/nvidia/backend/driver.py) in triton 3.9.0). For each it reports the median time, GB/s from the minimum bytes, and the share of the 3.35 TB/s datasheet bandwidth (the lab's success criterion 14). Helion's chosen settings and its tuning time are saved. It writes `results/step7_fuse.json` and `results/step7_fuse.png`.

How it is checked: `./run.sh tier1-test` runs the agreement check on the GPU before any step. On Linux CPUs (CI), `tests/test_fused_cpu.py` runs the Triton kernel in interpreter mode against eager. There it is allowed one bf16 step of difference on the residual and three on the output, because Triton 3.9.0's interpreter rounds float32 to bf16 toward zero while the compiled kernel rounds to nearest, as PyTorch does (`cast_impl` in [interpreter.py](https://github.com/triton-lang/triton/blob/v3.9.0/python/triton/runtime/interpreter.py) passes no rounding mode). While writing it, the Helion kernel was also run in Helion's eager reference mode (`HELION_INTERPRET=1`) on a CPU in a Linux container with helion 1.6.5 installed by hand, where it matched eager exactly at two small shapes, and the Triton code Helion generates for it was read. Neither is a committed test, since Helion is only in the Tier 1 environment, and no log of it is kept. Result: none yet.

#### Step 8 · Attention curve

Status: not run yet. Needs: one H100 with 80 GB (Linux); one L4 for a `FLAB_SMALL=1` dry run (up to 4,096 tokens). Run: `./run.sh step8`

Check: Naive attention builds the full score matrix, so its memory grows with the square of the length and it runs out of memory first. SDPA and FlashAttention stay linear in memory.

What it does: causal attention with Qwen3-8B's attention shape (32 query heads, 8 K/V heads, head dimension 128, bf16, batch 1), forward only, at 1,024 to 32,768 tokens, in four versions (`solution/attention.py`):

- naive PyTorch: the full score matrix, a mask, softmax, then V. At its peak it holds two score matrices (scores and probabilities) of heads x T x T numbers each;
- PyTorch SDPA with its default choice of kernel. In torch 2.16 on an H100 with a recent cuDNN, its first choice is cuDNN's attention, then FlashAttention-2 (`priority_order` in [sdp_utils.cpp](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp)); the step records the kernel names it launched, so the result says which ran;
- SDPA with its FlashAttention-2 backend forced;
- Dao-AILab's FlashAttention: `flash-attn-4` 4.0.0b45 (a pre-release), the CuTe DSL version, which has kernels for the H100 (SM 9.x) as well as Blackwell. The older `flash-attn` 2.8.3.post2 package publishes only source on PyPI and no prebuilt wheel for torch 2.16 (checked on 31 December 2026), so it would have to be compiled on the GPU machine.

First the check: at 1,000 tokens every version must match PyTorch's math backend run in float32, with at most twice the error of the naive version in bf16, the rule FlashAttention's own tests use. Then for each length: median time (`do_bench`), TFLOP/s, and the extra GPU memory one call allocates beyond its inputs (`torch.cuda.max_memory_allocated`). A version that runs out of memory is recorded as such and not tried at longer lengths. It writes `results/step8_attention.json` and `results/step8_attention.png` (time and memory against length, log scales).

How it is checked: the same agreement check runs on the GPU in `./run.sh tier1-test`. `tests/test_results.py` checks the committed result once it exists: the naive version's memory grows between 3 and 5 times per doubling of length, the others' by less than 2.5 times, and no other version runs out of memory at a shorter length than the naive one. Explaining the shape of the curve with the memory hierarchy goes here after the run. Result: none yet.

#### Step 9 · Stretch: FlashAttention-2 in Triton

Status: not run yet. Needs: one H100 (Linux); one L4 for a `FLAB_SMALL=1` dry run. Run: `./run.sh step9`

What it does: `solution/flash_triton.py` is my FlashAttention-2 forward pass in Triton, the part of [CS336 assignment 2](https://github.com/stanford-cs336/assignment2-systems) that asks for one (my own code, not the assignment's). Each program owns 128 query rows of one head and walks over the keys 64 at a time, keeping a running maximum, a running sum of exponentials and a running output, which it rescales when the maximum grows; with a causal mask it stops at its diagonal. It stores the log-sum-exp for the backward pass, which is plain PyTorch: it recomputes the probabilities from the log-sum-exp and applies FlashAttention-2's gradient formulas, building the full T x T matrices, so the backward pass needs memory that grows with T squared. Grouped-query attention is supported. The block sizes are the ones in Triton's own attention tutorial for head dimension 128; I did not tune them.

First the check: the output and the gradients of q, k and v must match PyTorch's math backend in float32, causal and not, at 512 and 1,000 tokens (1,000 is not a multiple of the tiles), with at most twice the error of plain bf16 PyTorch. Then it times the forward pass at 1k to 16k tokens and forward plus backward at 1k to 8k, against SDPA's FlashAttention-2 backend and `flash-attn-4`, and reports TFLOP/s (forward plus backward counted as 3.5 times the forward's FLOPs: five matmuls against two). It writes `results/step9_flash_triton.json` and `results/step9_flash_triton.png`.

How it is checked: on Linux CPUs, `tests/test_fused_cpu.py` runs the forward kernel in interpreter mode against SDPA (40 tokens, 16-row tiles, 4 query heads on 2 K/V heads, causal and not, output and log-sum-exp) and checks the backward formulas against autograd. Result: none yet.

#### Running Tier 1

I plan one H100 for all of it: Google Cloud's a3-highgpu-1g, which is sold as spot only, at $6.59 an hour in us-central1 (`gpu/README.md`). My estimate, not measured, is about an hour of GPU time including setup (most of it Helion's tuning in step 7 and `torch.compile` and `flash-attn-4` compiling), so about $7 to $13 with a retry. An L4 dry run first (`FLAB_SMALL=1`, about $0.51 an hour) catches environment problems for much less.

The optional dry run on one L4, writing to `outputs/` only (`gcp.sh env` puts `FLAB_SMALL=1` in the file that `gcp.sh run` loads):

```bash
gpu/gcp.sh create lab01 g2-standard-8 us-central1-a
gpu/gcp.sh setup lab01
FLAB_SMALL=1 gpu/gcp.sh env lab01 FLAB_SMALL
gpu/gcp.sh run lab01 01-gpu tier1
gpu/gcp.sh log lab01 01-gpu
gpu/gcp.sh delete lab01
```

The real run on one H100:

```bash
TERMINATION_ACTION=STOP gpu/gcp.sh create lab01 a3-highgpu-1g us-central1-a
gpu/gcp.sh setup lab01
gpu/gcp.sh run lab01 01-gpu tier1
gpu/gcp.sh log lab01 01-gpu          # until it prints "wrote results/step9_flash_triton.json"
gpu/gcp.sh fetch lab01 01-gpu
gpu/gcp.sh delete lab01
```

Then I record the machine, hours and cost in `results/gpu_runs.json` by hand, as labs 06 and 07 do; `tests/test_results.py` fails if a GPU result is committed without it.

`./run.sh tier1` installs Nsight Systems (`tier1/install_nsys.sh`: version 2026.5.2 from NVIDIA's CUDA apt repository, unless that version is already there; I couldn't find out whether Google's Deep Learning VM image ships nsys), runs the GPU tests (`./run.sh tier1-test`, which stop everything if a kernel disagrees with PyTorch), then steps 5 to 9. A step whose result file exists is skipped, so after a spot machine was taken back (with `TERMINATION_ACTION=STOP`, which keeps the disk), `gpu/gcp.sh start lab01` and the same `run` command carry on. `--force` on a step measures it again.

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

- [ ] Predicted times land within 2× of measured for memory-bound operations. Not run yet: step 6 counts the memory-bound ops within 2x on an H100.
- [ ] Your fused kernel reaches at least 70–80% of peak HBM bandwidth. Not met as written, because it is about an H100's HBM. On my Mac, in the kept run, my fused kernels pass 70% of the M1 Pro's published peak from 128 MiB per array (RMSNorm, 78.0%) or 64 MiB (SwiGLU, 74.0%) and reach 87.9% and 87.3% at the largest sizes; below those sizes they are under 70% (step 4). Step 7 measures it on an H100; not run yet.
- [ ] For each decode batch size you can say whether the layer is memory- or compute-bound, and why. Step 5 prints a sentence for each; not run yet.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs: the 14 puzzle kernels and the general-case checks (step 1), the Triton puzzles (step 2, skipped on a Mac because Triton isn't installed), the bandwidth arithmetic (step 4), the starter imports, and the committed result files. The tests marked `mac` need MLX and run with `uv run pytest -m mac`: the Metal kernels against their references, and the lazy-timer check. `scripts/run_all.sh` runs both on my Mac. On 26 December 2026 the lab's tests gave 78 passed and 2 skipped on my Mac (the 2 are the Triton tests).

Tier 1 adds CPU tests (marked `cpu`, so CI runs them): the roofline sheet and the brief's step 5 check (`test_roofline.py`), the layer's KV cache and attention at a tiny size (`test_qwen3_layer.py`), reading kernel times from profiler events and from a hand-made Nsight Systems export (`test_profiling.py`), and the eager reference, naive attention and both Triton kernels in interpreter mode (`test_fused_cpu.py`; the Triton parts are skipped on a Mac). `tests/test_tier1_gpu.py` holds the GPU checks (marked `gpu`): the three fused versions against eager, the four attention versions and mine against float32 math, the layer on the GPU, and reading an Nsight trace back. `./run.sh tier1-test` runs them in the Tier 1 environment; `./run.sh tier1` runs them before any step. `tests/test_results.py` checks each Tier 1 result file once it is committed, and checks that no result or log holds a token, key or IP address.

On 31 December 2026 the CPU tests gave 91 passed and 16 skipped on my Mac, and 104 passed and 8 skipped in a Linux container (python:3.12-slim on arm64, with Triton). The GPU tests have not run.

The tests don't cover the puzzles' read and write budgets (step 1) or the Metal code beyond the outputs it produces.

## Results

Result files are in `results/`, each with the date, hardware, OS, Python version and package versions. The `.log` next to a file is what the step printed.

- `step1_gpu_puzzles.json`: the 17 puzzle checks on the CUDA simulator, on my Mac.
- `step2_triton_puzzles.json`: the 12 Triton puzzles in interpreter mode, from a GitHub Actions runner.
- `step3_metal_kernels.json`: correctness of the Metal kernels and their timings at one size.
- `step4_bandwidth.json`, `step4_bandwidth.png`: achieved bandwidth at nine sizes.

Tier 1 will write `step5_roofline.json` and `.png`, `step6_measure.json` and `.png`, `step7_fuse.json` and `.png`, `step8_attention.json` and `.png`, `step9_flash_triton.json` and `.png`, a `.log` per step and for the GPU tests, and `gpu_runs.json` (written by hand: machine, hours, cost). None exists yet.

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
