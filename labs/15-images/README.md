# Lab 15 · Train a tiny flow model, then distil it

Course chapter 31, "Generating images and video", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `images`.

This lab trains rectified flow from scratch, first on 2D points and then as a small DiT on MNIST with classifier-free guidance, and distils it into a two-step student. On a rented GPU it benchmarks an open text-to-image model and a distilled version of it, and tests whether synthetic images help a small classifier.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

- Tier 0 (steps 1 to 4) is written and ran on my Mac (M1 Pro, 16 GB) on 26 December 2026, in about 53 minutes for the four steps. Every check passed.
- Tier 1 (steps 5 to 7) is written and ran on 30 December 2026 (UTC-5; the result files are dated 31 December in UTC) on a rented Google Cloud spot machine with one NVIDIA L4 (24 GB). The machine ran for 0.88 hours (53 minutes, including setup and a first attempt that failed), which cost about $0.45 (`results/gpu_runs.json`).

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop. Step 1 runs on the CPU. Steps 2 to 4 use the GPU through MPS on a Mac; they also run on a CPU, but I haven't timed them there at full size. | $0, 6–8 h |
| Tier 1 | One rented GPU for about 4 hours. | about $10–20, 4 h |

The time estimates are the course's, for a reader writing the code. How long my runs took, and how much memory they used, is under each step. The most the MPS driver held at the end of a step was 3.5 GB, in step 4; I ran on 16 GB and haven't tried a Mac with less. My Mac was also running other work during these runs, so an idle machine may be faster; I haven't measured by how much.

## Setup

```bash
cd labs/15-images
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: torch 2.16.0, datasets 5.2.0, matplotlib 3.11.2, scikit-learn 1.10.0. Each lab also installs `flab`, the shared helpers in `common/`.

On Linux, `uv sync` installs the CPU-only build of torch from PyTorch's own index, so Tier 0 doesn't download several GB of CUDA libraries; on a Linux machine with an NVIDIA GPU, Tier 1's own environment in `tier1/` installs the CUDA build of torch. The Tier 0 code picks CUDA when torch has it, but I haven't run it on CUDA, and with the CPU-only build it runs on the CPU.

Step 2 downloads [MNIST](https://huggingface.co/datasets/ylecun/mnist) the first time it runs, pinned to a commit: two Parquet files, 18 MB in all. `datasets` keeps them in the usual Hugging Face cache (`~/.cache/huggingface`), and the step keeps the decoded images in `outputs/data/`, so later runs download and decode nothing. The lab reads MNIST with `datasets` rather than torchvision, so it doesn't need torchvision (NOTES.md has why).

Tier 1 runs on a Linux machine with an NVIDIA GPU, in its own environment in `tier1/`: the lab's main environment takes torch's CPU build on Linux, and Tier 1 needs the CUDA build. `tier1/pyproject.toml` pins torch 2.16.0, torchvision 0.29.2, diffusers 0.43.0, transformers 5.27.1 and accelerate 1.16.0 (the course's versions), and `./run.sh step5` to `step7` run in it with `uv run --project tier1`. To rent the machine, copy the repo there, run a step and copy the results back, see `gpu/README.md` and `gpu/gcp.sh`. The models (SDXL base 1.0, SDXL-Turbo, CLIP ViT-L/14) and the MVTec AD capsule photos download from the Hugging Face Hub at pinned revisions, with no login.

## Starter and solution

There are two copies of the code. `solution/` is complete. `starter/` is the same code with the core logic of each function replaced by `raise NotImplementedError("TODO: ...")`; each function's docstring says what to write. The starter imports and runs, and each step stops at the first TODO it reaches.

| File | What it holds | Left as TODO in the starter |
|---|---|---|
| `flow.py` | Rectified flow: the line from noise to data, the training loss, the Euler sampler, label dropout and classifier-free guidance | `interpolate`, `flow_loss`, `euler_sample`, `drop_labels`, `guided_velocity` |
| `dit.py` | The diffusion transformer: patches, adaLN-Zero blocks, time and class conditioning | `patchify`, `unpatchify`, `Block.forward` |
| `metrics.py` | The MNIST classifier the image steps score samples with, the Fréchet distance and diversity | `frechet_distance`, `diversity` |
| `distill.py` | The student's two Euler steps and the distillation loss | `student_sample`, `distill_loss` |
| `data.py` | Two moons and the distance to them, and MNIST | none |
| `shared.py` | What steps 2 to 4 share: checkpoints, sampling, scoring, image grids | none |
| `step1.py` to `step4.py` | Run a step: train or sample, print a table, check it, write the result files | none |

`./run.sh <step>` and `./run.sh test` use `solution/`. Put `FLAB_CODE=starter` in front to use your code in `starter/` instead:

```bash
FLAB_CODE=starter ./run.sh step1   # runs starter/step1.py until it reaches a TODO
FLAB_CODE=starter ./run.sh test    # runs the same tests against your code
```

Step 1 needs `flow.py`. Step 2 needs the rest of `flow.py`, `dit.py` and `metrics.py`; it computes the scores of real digits before it trains, so it stops at `frechet_distance` first. Step 4 needs `distill.py`.

Runs of the starter write their results to `outputs/starter/` and their checkpoints to `outputs/work/starter/`, which git ignores, so they never overwrite the committed results or the solution's model in `outputs/work/solution/`.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own; the tests in `tests/` turn them into asserts where they can.

To see that a step runs end to end before a long run, put `FLAB_SMALL=1` in front, for example `FLAB_SMALL=1 ./run.sh step2 --device cpu`. That runs every part of the step with a tiny model and a few training steps, in seconds to a minute on a CPU. Small runs write to `outputs/solution-small/` (or `outputs/starter-small/`) and don't run the checks, because a model that small can't pass them. `scripts/run_all.sh` runs every step this way.

### Tier 0 · Laptop

#### Step 1 · Train on 2D points first

Status: ran on 26 December 2026 on an M1 Pro (CPU) in 58 seconds, plus a comparison run with a shorter, constant learning rate in 12 seconds. Run: `./run.sh step1` (add `--train-steps 4000 --constant-lr` for the comparison)

Check: With 32 Euler steps the samples should trace the two moons cleanly; at 1 step they blur into the space between the moons.

What it does: `solution/flow.py` has rectified flow. A training example mixes a noise point x0 and a data point x1 on the line between them, x_t = (1 − t) x0 + t x1, and a small network learns the velocity along it, x1 − x0. To sample, it starts from noise at t = 0 and takes Euler steps along the predicted velocity to t = 1. Step 1 trains an MLP (137,218 parameters) on 20,000 points of scikit-learn's two moons with noise 0.05, for 20,000 steps of 512 points, with Adam at 1e-3 falling to zero along a cosine. It then moves the same 2,000 noise points to t = 1 in 1, 2, 4, 8 and 32 steps.

How it is checked: `data.py` measures each sample's distance to the noise-free moons, the two half circles `make_moons` draws its points from. A sample counts as on the moons if it is within 0.15 of one, three times the noise. The check passes if, at 32 steps, at least 90% of samples are on the moons; and if, at 1 step, at most 25% are, and the samples sit closer to the mean of the data than real points do, by at least half. The thresholds are mine; the course's check is a description of the plot.

Result (`results/step1_two_moons.json`, `results/step1_two_moons.png`), on 2,000 points each:

| | On the moons | Mean distance to the moons | Median distance from the data mean |
|---|---|---|---|
| Real points (held out) | 99.8% | 0.041 | 0.903 |
| 1 step | 0.1% | 0.421 | 0.025 |
| 2 steps | 31.0% | 0.214 | 0.420 |
| 4 steps | 62.7% | 0.138 | 0.620 |
| 8 steps | 89.0% | 0.051 | 0.746 |
| 32 steps | 96.6% | 0.040 | 0.859 |

Both checks passed.

![Samples at 1, 2, 4, 8 and 32 Euler steps](results/step1_two_moons.png)

What this shows: at 32 steps the samples trace the moons, on average as close to them as real points are (0.040 against 0.041), with a few strays between them. At 1 step almost every sample lands close to one point, the mean of the data at (0.50, 0.25), which lies between the moons: half of them within 0.025 of it. That is what the best possible network does too. At t = 0 the noise says nothing about which data point it will become, so the best velocity points from the noise to the average of all data points, and a single step of it ends there. More steps let the path bend: after the first step the network can see roughly which moon a point is heading for.

What surprised me: my first full run used 4,000 steps at a constant learning rate of 1e-3 and failed my first check, with 88.1% of 32-step samples on the moons (`results/step1_two_moons_4000_steps_constant_lr.json`). In its figure the 8-step samples draw thinner arcs than the 32-step ones, but more of them sit between the moons: 80.7% on the moons at 8 steps against 88.1% at 32. My guess was that the velocity near t = 1, where points have to land on thin curves, was still noisy, so I trained five times longer with the learning rate decaying to zero, and that passed. I changed two things at once, so I can't say which one mattered.

What it leaves out: one seed. The MLP and its training are mine; the brief only asks for a small MLP.

#### Step 2 · Move to images

Status: ran on 26 December 2026 on an M1 Pro (MPS) in 28.5 minutes; at the end the MPS driver held 2.4 GB. Run: `./run.sh step2` (it uses MPS when there is one, otherwise the CPU; add `--device cpu` or `mps` to choose)

Check: At guidance 1 (no guidance) samples should still look like digits of roughly the right class, only less crisp.

What it does: `dit.py` has a small diffusion transformer (DiT), after Peebles and Xie. It cuts a 28 × 28 digit into 49 patches of 4 × 4 pixels, turns each into a vector of 256 numbers, and runs them through 8 transformer blocks with 4 attention heads: 9,742,352 parameters in all. The time t and the digit's label reach every block through adaLN-Zero: they set a shift, a scale and a gate around the block's attention and its MLP. The gates start at zero, so at the start every block passes its input through unchanged and the model outputs zero. Training replaces the label with a "no label" token 10% of the time, so the same network also learns the unconditional model that guidance needs in step 3. It trains for 12,000 steps of 128 images (about 26 passes over the 60,000 training digits) with AdamW at 3e-4, and samples with an exponential moving average (EMA) of the weights.

How it is checked: the check asks for digits of the right class, so step 2 first trains a small classifier (two convolutions and two linear layers, two passes over the training digits), which reads 98.82% of the 10,000 test digits correctly. The check counts how many samples it reads as the digit they were made for, and passes at 80%; chance is 10%. The threshold is mine. The samples start from a fixed set of 1,000 noise images, 100 per digit, and take 32 Euler steps.

Step 2 also reports two scores that steps 3 and 4 use:

- FD, the Fréchet distance between the classifier's features (the 128 numbers before its last layer) for the samples and for real test digits. It is lower when the features of the samples have a mean and spread closer to real digits'. It is the formula of FID, but in this classifier's features rather than Inception's, so its values can't be compared with published FIDs.
- Diversity, the mean distance between two samples of the same digit, each taken as one vector of 784 pixels from −1 to 1 (the square root of the summed squared pixel differences). It is lower when the samples of a digit look more alike.

To give both a scale, step 2 scores 100 real test digits of each class, picked at random, against the other 9,000 test digits in the same way. Generated samples are scored against those 9,000 too.

Result (`results/step2_dit_mnist.json`, `results/step2_dit_mnist.png`):

| | Read as their digit | FD | Diversity |
|---|---|---|---|
| 1,000 samples, guidance 1, 32 steps | 96.1% | 6.91 | 17.39 |
| 1,000 real test digits | 98.9% | 4.21 | 18.05 |

The check passed. Training took 28.3 minutes, 0.141 seconds a step, and making the 1,000 samples took 9.4 seconds. The training loss (a mean over 100 steps) fell from 1.654 at the start to 0.164 at the end. The share of 200 samples read as their digit, scored every 2,000 steps, rose from 54.0% at step 2,000 to 84.5% at step 4,000 and 94.5% at step 12,000.

![Training loss, accuracy during training, and 10 samples of each digit](results/step2_dit_mnist.png)

What this shows: without guidance, the model makes a digit of the class asked for 96% of the time, with features close to real digits' (FD 6.91 against 4.21) and 96% of their variety. The misses are visible in the grid: a 4 that looks like a 9, a 3 that is barely formed, an 8 that looks like a 4. That is what the check means by "less crisp". After step 4,000 the loss falls little while accuracy keeps rising. The flow loss can't reach zero, because the same noisy image lies on the lines to many different digits, so a small fall in it can still be a large gain in the samples.

What surprised me: two things.

- The EMA needs a warm-up. It starts from the model's first weights, which output zero. With a fixed decay of 0.9995, 0.9995 to the power 2,000 is 37%, so after 2,000 steps more than a third of the average would still be those zero-output weights. The decay now starts small and grows, (1 + s) / (10 + s) at step s, capped at 0.9995. I found this when an earlier attempt's progress check at step 2,000 looked no better than chance; I stopped that run and didn't keep its log, so take that as a story rather than a result.
- MNIST's test set is not in random order. Its first 5,000 and last 5,000 digits look different to the classifier: the FD between the two halves is 36.13, against 2.30 between two random halves, and the classifier reads 98.26% of the first half and 99.38% of the second correctly. The dataset card says the test set has 5,000 digits from each of two groups of writers, which may explain it; I haven't checked which half is which. I first took the first 100 test digits of each class as the real baseline, and those all come from the first 1,200 images. Step 2 now picks them at random and records the halves in its result file.

What it leaves out: one training run and one seed; I haven't rerun training to see how much its numbers move. Sampling does repeat: step 3 samples the saved model again at guidance 1, and its scores match step 2's to the last digit. FD and accuracy come from my own classifier, trained on the same training digits as the DiT, and I haven't checked whether any samples are copies of training digits. The course offers Fashion-MNIST as an alternative; I only ran MNIST.

#### Step 3 · Sweep guidance

Status: ran on 26 December 2026 on an M1 Pro (MPS) in 2.0 minutes; at the end the MPS driver held 1.3 GB. Run: `./run.sh step3` after step 2

Check: As guidance rises, samples of one class start to look alike. That loss of variety is the collapse to note.

What it does: step 3 loads step 2's model and samples the same 1,000 noise images at guidance 1, 2, 4 and 8, with 32 Euler steps. Classifier-free guidance (`guided_velocity` in `flow.py`) runs the network with the label and with the "no label" token, and moves along unconditional + g × (conditional − unconditional). At g = 1 that is the conditional model alone; above 1 it goes further in the direction the label adds. Each set is scored as in step 2. Step 3 then repeats the sweep at 1, 2, 4 and 8 Euler steps, for the grid of samples by steps and guidance that the course asks for.

How it is checked: diversity has to fall at every step up in guidance, from 1 to 2, 2 to 4 and 4 to 8. Step 3 also prints the first guidance value whose diversity is below that of real digits.

Result (`results/step3_guidance.json`, `results/step3_guidance.png`), at 32 steps:

| Guidance | Read as their digit | FD | Diversity | Share of real diversity | Seconds for 1,000 samples |
|---|---|---|---|---|---|
| 1 | 96.1% | 6.91 | 17.39 | 96% | 9.3 |
| 2 | 100.0% | 48.73 | 16.21 | 90% | 23.2 |
| 4 | 100.0% | 134.64 | 14.84 | 82% | 23.6 |
| 8 | 100.0% | 233.18 | 13.37 | 74% | 23.7 |
| Real test digits | 98.9% | 4.21 | 18.05 | 100% | |

The check passed. Diversity was below real digits' already at guidance 1.

![Accuracy, FD and diversity by guidance, and samples of 2 and 7 from the same noise](results/step3_guidance.png)

FD by Euler steps and guidance, 1,000 samples each (`results/step3_steps_by_guidance.png`):

| Steps | Guidance 1 | Guidance 2 | Guidance 4 | Guidance 8 |
|---|---|---|---|---|
| 1 | 1310.62 | 505.36 | 245.45 | 285.31 |
| 2 | 217.40 | 83.18 | 113.41 | 173.39 |
| 4 | 34.66 | 47.79 | 127.66 | 201.56 |
| 8 | 11.73 | 47.36 | 133.18 | 227.01 |
| 32 | 6.91 | 48.73 | 134.64 | 233.18 |

![Samples of each digit by Euler steps and guidance, from the same noise](results/step3_steps_by_guidance.png)

What this shows: guidance trades variety for certainty. From guidance 2 on, the classifier reads every sample as its digit, but the samples move away from real digits: FD is 7 times larger at guidance 2 than at guidance 1, and 34 times larger at guidance 8. The figure shows how. From the same noise, the 2s and 7s keep their slant and position, but their strokes thicken, and at guidance 8 nearly every 7 has the same heavy, flat top. Diversity falls by 7 to 10% at each doubling of guidance. Guidance also costs time: it runs the network on twice as many images, and took two and a half times as long here.

The grid adds a twist: with few steps, guidance helps. With one step and no guidance, the 100 samples of a digit are nearly one image (diversity 1.30, against 18.05 for real digits), a blurred version of that digit. This is step 1's collapse again. For the best possible network, one Euler step from t = 0 lands on the mean of the training images with that label, whatever the noise. With guidance g, the same step lands on the mean of all digits plus g times (that digit's mean minus the mean of all digits): a mean pushed away from the other digits, which is sharper. That is why FD at one step falls from 1310.62 at guidance 1 to 245.45 at guidance 4. From 4 steps on, guidance 1 is best again. At guidance 2, 4 steps already give about the FD of 32 (47.79 against 48.73), and at guidance 4 and 8 fewer steps give a lower FD than 32: even 2 steps do (113.41 against 134.64, and 173.39 against 233.18). The extra steps follow the guided direction further from real digits. The blurred one-step digits are also the easiest to read: at guidance 1 the classifier reads 100% of them correctly, against 96.1% at 32 steps, so accuracy alone would pick the worst samples.

What it leaves out: one model, one set of noise and four guidance values. FD is in my classifier's features. I didn't try a guidance schedule or applying guidance to only part of the path.

#### Step 4 · Distil

Status: ran on 26 December 2026 on an M1 Pro (MPS) in 21.7 minutes; at the end the MPS driver held 3.5 GB. Run: `./run.sh step4` after step 2

Check: Compare the 2-step student with the teacher run at 2 steps, as well as at 32, so you see what distillation bought.

What it does: first, the teacher (step 2's model at guidance 2) turns 20,000 noise images, 2,000 per digit, into samples with 32 Euler steps: 64 network calls per sample, since guidance runs the network twice. Guidance 2 is my choice, the lowest of step 3's values at which the classifier read every sample as its digit. The student starts as a copy of the teacher and learns to land on the teacher's sample from the same noise and label in 2 Euler steps, without guidance (`distill.py`). Its loss is the mean squared pixel error, and the gradient flows back through both steps. It trains for 3,000 steps of 128 pairs with Adam at 1e-4, after a 100-step warm-up and then falling to zero along a cosine. Then the teacher at 32 steps, the teacher at 2 steps and the student at 2 steps each sample the same 1,000 evaluation noises as steps 2 and 3. Each set is scored as in step 2, plus two more numbers: its squared error to the teacher's 32-step samples from the same noise (the mean over pixels, which run from −1 to 1), and its ink, the mean pixel on a scale from 0 (blank) to 1 (full stroke).

How it is checked: the student's FD has to be lower than the teacher's at 2 steps. The threshold is mine; the course's check asks for the comparison.

Result (`results/step4_distill.json`, `results/step4_distill.png`):

| | Network calls per sample | Read as their digit | FD | Diversity | Ink | Squared error to the 32-step teacher | Seconds for 1,000 samples |
|---|---|---|---|---|---|---|---|
| Teacher, 32 steps | 64 | 100.0% | 48.73 | 16.21 | 0.148 | 0 | 24.14 |
| Teacher, 2 steps | 4 | 100.0% | 83.18 | 8.78 | 0.145 | 0.0977 | 1.76 |
| Student, 2 steps | 2 | 100.0% | 38.39 | 15.77 | 0.149 | 0.0099 | 0.77 |
| Real test digits | | 98.9% | 4.21 | 18.05 | 0.134 | | |

The check passed. Making the targets took 7.6 minutes and training took 13.4 minutes, 0.269 seconds a step. The loss fell from 0.0400 over the first 100 steps to 0.0031 over the last 100.

![Distillation loss, and two samples of each digit from the teacher at 32 and 2 steps and from the student](results/step4_distill.png)

What this shows: the student makes samples 31 times faster than the teacher at 32 steps (0.77 against 24.14 seconds for 1,000), and they are close to the teacher's samples from the same noise: their squared error is a tenth of the teacher's own at 2 steps. The figure shows it. The student's digits are nearly the teacher's 32-step digits, while the teacher at 2 steps gives blurred ones with half the variety of real digits (diversity 8.78 against 18.05). The student also needs half the network calls of the teacher at 2 steps, because guidance is built into its weights.

What surprised me: the student's FD is lower than its own teacher's at 32 steps, 38.39 against 48.73, though it was only trained to copy the teacher. My guess was that a student trained on squared error softens the extra-bold strokes that guidance adds, which would move it towards real digits. The ink rules that out: the student puts down as much ink as the teacher (0.149 against 0.148), and both put down more than real digits (0.134). I don't know why its FD is lower. This is one run of one student, and I haven't measured how much FD moves between training runs.

What it leaves out: one teacher guidance, one student step count and one training run. The student has its guidance built in, so a different guidance needs a new student. I didn't try a 1-step student or any other way of distilling.

### Tier 1 · One rented GPU

#### Step 5 · Benchmark an open model

Status: ran on 30 December 2026 on one NVIDIA L4. Needs: one NVIDIA GPU with room for SDXL at 1,024 pixels (it ran on a 24 GB L4). Run: `./run.sh step5`

Check: Fix the seed and the 20 prompts across all step counts so differences come from the steps alone.

Stable Diffusion XL base 1.0 at its native 1,024 x 1,024 pixels, on 20 prompts I wrote (`solution/t2i.py`), at 4, 8, 20 and 50 steps, without guidance (scale 1: diffusers runs classifier-free guidance only when the scale is above 1, [the pipeline's `do_classifier_free_guidance`](https://github.com/huggingface/diffusers/blob/v0.43.0/src/diffusers/pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl.py#L804-L805)) and with it (scale 5). Each prompt starts from the same noise at every setting. Quality is scored with CLIP (the cosine similarity of the image and its prompt under CLIP ViT-L/14, times 100), and I looked at the contact sheets.

Result (`results/step5_sdxl.json`; median seconds per image on the L4, and the mean CLIP score of the 20 images with its standard deviation):

| Steps | Without guidance: seconds | CLIP | With guidance 5: seconds | CLIP |
|---|---|---|---|---|
| 4 | 1.6 | 15.6 ± 3.8 | 2.4 | 24.4 ± 4.2 |
| 8 | 2.4 | 20.3 ± 5.1 | 4.0 | 28.5 ± 2.9 |
| 20 | 4.8 | 24.1 ± 4.1 | 8.7 | 28.0 ± 2.3 |
| 50 | 10.9 | 24.7 ± 4.4 | 20.4 | 27.6 ± 2.1 |

![SDXL with guidance 5: six prompts (rows) at 4, 8, 20 and 50 steps (columns)](results/step5_sdxl_guidance5.jpg)

Guidance doubles the work per step (the UNet runs on a batch of two, with and without the prompt, [line 1204](https://github.com/huggingface/diffusers/blob/v0.43.0/src/diffusers/pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl.py#L1204)), and it matters more than the step count here: without it, even 50 steps score below guidance at 8. With guidance, CLIP stops rising at 8 steps, but the images do not: in the contact sheet, 4 steps gives mostly textures, with at most a small blurred object, 8 steps gives recognisable but rough scenes, and 20 and 50 steps are clearly better (my reading of the 192-pixel thumbnails; I did not keep the full-size images, so I can't compare 20 and 50 steps closely). CLIP measures whether the image matches the prompt, not how good it looks, so it saturates early. Some prompts fail at every step count: "a bunch of five ripe bananas" gives dozens of bananas, grey until 50 steps, and the chess board is distorted.

#### Step 6 · Try a distilled checkpoint

Status: ran on 30 December 2026 on one NVIDIA L4. Needs: one NVIDIA GPU. Run: `./run.sh step6`

SDXL-Turbo, SDXL distilled with adversarial diffusion distillation to sample in 1 to 4 steps, preferably at 512 x 512 pixels and with guidance off ([its model card](https://huggingface.co/stabilityai/sdxl-turbo)). It runs here at 512 pixels, at 1, 2, 4 and 8 steps and also at step 5's 20 and 50, with guidance off and on, on the same prompts and noise. Its license is Stability AI's non-commercial community license.

Result (`results/step6_sdxl_turbo.json`):

| Steps | Without guidance: seconds | CLIP | With guidance 5: seconds | CLIP |
|---|---|---|---|---|
| 1 | 0.32 | 28.1 ± 2.9 | 0.33 | 27.2 ± 3.3 |
| 2 | 0.43 | 28.2 ± 2.9 | 0.44 | 27.1 ± 3.8 |
| 4 | 0.62 | 28.7 ± 2.7 | 0.64 | 28.2 ± 3.0 |
| 8 | 1.01 | 29.1 ± 2.6 | 1.05 | 28.5 ± 2.8 |
| 20 | 2.21 | 28.9 ± 3.3 | 2.28 | 29.0 ± 3.0 |
| 50 | 5.23 | 27.4 ± 2.6 | 5.32 | 28.1 ± 3.1 |

![SDXL-Turbo without guidance: six prompts (rows) at 1, 2, 4, 8, 20 and 50 steps (columns)](results/step6_turbo_guidance1.jpg)

One step of SDXL-Turbo, in 0.32 seconds, scores about as high on CLIP as SDXL base with guidance at 8 steps in 4.0 seconds (28.1 against 28.5), and the thumbnails look as good or better (my reading). That is the gain from distillation. Past its range it gets worse: at 20 and 50 steps the sheet shows oversharpened outlines and oversaturated colour, and CLIP falls at 50 steps. Guidance barely changes its time, unlike SDXL base's; at 512 pixels the doubled batch may fit in the GPU's spare capacity, but I did not check why. It does not help its score, and it damages the images: with guidance 5 (`results/step6_turbo_guidance5.jpg`) the 1- and 2-step images are oversaturated and noisy, and they stay overcooked up to 8 steps, while CLIP falls by only about one point (27.2 against 28.1 at 1 step). That is the clearest case here of CLIP missing what the eye sees. The comparison is not like for like in size: SDXL-Turbo makes 512-pixel images and SDXL base 1,024-pixel ones, with four times as many pixels.

#### Step 7 · Make synthetic data

Status: ran on 30 December 2026 on one NVIDIA L4. Needs: one NVIDIA GPU. Run: `./run.sh step7`

Check: Test on real images only, never on generated ones, and keep the real training set identical with and without the synthetic images.

The defect is a scratch on a pill capsule, from MVTec AD's capsule category (CC BY-NC-SA 4.0, the copy at `Voxel51/mvtec-ad` on the Hub, pinned): 242 photos of good capsules and 23 with a scratch. For each of five seeds, 13 scratches and 60 good photos are held out as the test set, and the classifier, a logistic regression on CLIP ViT-L/14 image features with balanced class weights, trains on the rest (10 scratches, 182 good) with and without 200 synthetic scratches. The synthetic images are made from that seed's good training photos only, with SDXL-Turbo in image-to-image mode at strength 0.5 and 2 steps (the model card's example settings), asked for "a long thin scratch". The real training and test sets are the same in both arms.

Result (`results/step7_synthetic.json`, mean over the five seeds):

| Training set | AUC on real test photos | Recall of real scratches at 0.5 | False alarms on good photos |
|---|---|---|---|
| Real only | 0.76 | 62% | 32% |
| Real plus 200 synthetic scratches | 0.39 | 0% | 0% |

![16 of the synthetic "scratched" capsules from the first seed](results/step7_synthetic_examples.jpg)

The synthetic images made the classifier much worse, on every seed: with them it called every real test photo good, and its ranking fell below chance. What I can see: almost none of the 16 generated capsules in the sheet has a visible scratch (one or two show a faint mark). At strength 0.5 the model mostly redrew a clean capsule, and it changed the look of the photo (a smoother surface, a different background, one capsule with "PILL" written on it). I have two guesses about why that hurts, and I tested neither. The classifier may have learned that a generated look means defect, so every real photo looks good to it. Or, since the synthetic images are near-copies of good capsules labelled as defects, it may have learned that looking like a good capsule means defect, which would turn its ranking of real photos upside down and fits the AUC below 0.5 better. A fair test of synthetic data would need images that show the defect, for example from inpainting a scratch onto a real photo, or a higher strength checked by eye; I did not try those.

## Lab checks

The course's success criteria for the whole lab.

- [x] A grid of samples by steps and guidance for your own model: `results/step3_steps_by_guidance.png`, with the FD of each cell in step 3's table.
- [x] A latency and quality table for the open model, distilled and not. Steps 5 and 6, with CLIP as the quality score and my reading of the contact sheets.
- [x] A short verdict on whether synthetic images helped the classifier. Step 7: they hurt it, because the generated images did not show the defect.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are 50, and they take about 4 seconds. They download nothing and need no trained model. Against the starter, the 29 that test the TODO functions fail until you write them. They check:

- Rectified flow (`flow.py`): that the path runs from noise at t = 0 to data at t = 1; that the loss is zero for the exact velocity towards a single data point, and that it targets the velocity of its own noise; that Euler sampling with that exact velocity lands on the point, and that it reads the velocity at the start of each step; label dropout; and that guidance gives unconditional + g × (conditional − unconditional) at g = 0, 1, 2 and 4, calling the model once at g = 1.
- The DiT (`dit.py`): that unpatchify undoes patchify and that patches go row by row; that a block with zero modulation is the identity, and that every block of a new DiT starts that way; that a block otherwise matches adaLN-Zero worked out by hand; that the model outputs zero at initialisation; that time and label reach the output once the weights move off zero; and that the full model has about 10M parameters.
- Scores and data (`metrics.py`, `data.py`, `shared.py`): the Fréchet distance against scipy's matrix square root, for a set against itself, for a shifted set, and in one dimension; diversity on hand-made images; the classifier's shapes; the distance to the moons for points on them and for four points worked out by hand; the image grid; that the evaluation noise is the same every time and in digit order; and that the real baseline digits are picked at random within each digit, the same ones every time.
- Distillation (`distill.py`): that the student takes Euler steps and keeps the gradient, that the loss is the mean squared error of two Euler steps worked out by hand, and that it is zero on target and its gradient, through both steps, matches a finite difference.
- That no result file contains a home folder path, or the user or machine name of the computer running the tests (names of five letters or more, as whole words), and that every starter module imports.

## Results

| File | From |
|---|---|
| `step1_two_moons.json`, `.png` | Step 1 |
| `step1_two_moons_4000_steps_constant_lr.json`, `.png` | Step 1 with `--train-steps 4000 --constant-lr` |
| `step2_dit_mnist.json`, `.png` | Step 2 |
| `step3_guidance.json`, `step3_guidance.png`, `step3_steps_by_guidance.png` | Step 3 |
| `step4_distill.json`, `.png` | Step 4 |
| `step5_sdxl.json`, `step5_sdxl_guidance1.jpg`, `step5_sdxl_guidance5.jpg` | Step 5 (L4) |
| `step6_sdxl_turbo.json`, `step6_turbo_guidance1.jpg`, `step6_turbo_guidance5.jpg` | Step 6 (L4) |
| `step7_synthetic.json`, `step7_synthetic_examples.jpg` | Step 7 (L4) |
| `gpu_runs.json` | The GPU time and its cost, from my command log |

The trained models are not in `results/`: step 2 saves the DiT and the classifier in `outputs/work/solution/`, which git ignores, and step 4 doesn't save its student.

Each JSON file has two parts: `result`, the numbers the step measured and its settings, and `environment`, the date, hardware, OS, Python version and package versions of the run.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 31
- MNIST: https://huggingface.co/datasets/ylecun/mnist
- DiT: Peebles and Xie, "Scalable Diffusion Models with Transformers": https://arxiv.org/abs/2212.09748
- Rectified flow: Liu, Gong and Liu, "Flow Straight and Fast": https://arxiv.org/abs/2209.03003
- Classifier-free guidance: Ho and Salimans: https://arxiv.org/abs/2207.12598
- MLX: https://github.com/ml-explore/mlx
- Fashion-MNIST: https://huggingface.co/datasets/zalando-datasets/fashion_mnist
- diffusers: https://huggingface.co/docs/diffusers
