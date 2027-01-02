# Running the GPU tiers

Tier 1 and Tier 2 of most labs, and the capstone's full run, need an NVIDIA GPU. I rent one on Google Cloud for each lab, run its GPU steps, copy the results back and delete the machine. `gpu/gcp.sh` does each of those, with the `gcloud` command-line tool; another cloud works the same way if you replace those commands.

## How a lab's GPU steps run

1. Create a spot machine (spot machines cost about 60% of the on-demand price on these machines, and Google can take them back at any time):

   ```bash
   gpu/gcp.sh create lab15 g2-standard-8 us-west1-a   # one NVIDIA L4
   ```

   Every machine `gcp.sh` makes is spot, deletes itself if Google takes it back, and deletes itself after `MAX_RUN` (default 12 hours) whatever happens, so a forgotten machine cannot keep charging for days ([Google's docs on limiting a VM's run time](https://cloud.google.com/compute/docs/instances/limit-vm-runtime)). If a zone has no capacity (`ZONE_RESOURCE_POOL_EXHAUSTED`), try another zone or region.

   Deleting also removes the disk, with any checkpoints on it. For a run of several hours, such as lab 04's Tier 1, `TERMINATION_ACTION=STOP gpu/gcp.sh create ...` makes a preempted machine (or one that reaches `MAX_RUN`) stop instead and keep its disk; `gpu/gcp.sh start NAME` starts it again, and running the same step again resumes it. (`setup` unpacks over the earlier copy and keeps `outputs/`, so it is safe to run again.) A stopped machine still pays for its disk until it is deleted. Lab 04's spot machine was taken back after 1.28 hours; a spot machine can't be switched to on demand, so I copied its disk to an on-demand machine (`PROVISIONING=STANDARD`) through a snapshot, and the run resumed there (`labs/04-pretraining/results/gpu_runs.json`).

2. Copy the repo there and install uv:

   ```bash
   gpu/gcp.sh setup lab15
   ```

   Only committed files go up (`git archive HEAD`), so no outputs, data or keys, plus a `COMMIT` file with the commit id, which the result files record since the copy has no `.git`. The image is Google's Deep Learning VM with the NVIDIA driver (`common-cu129-ubuntu-2404-nvidia-580`); each lab installs its own torch with uv.

   For a lab that uses a gated model (lab 20's Gemma 3 4B), copy a Hugging Face token over too:

   ```bash
   gpu/gcp.sh hf-token lab20
   ```

   It takes the token from `HF_TOKEN` on your machine and writes it, through ssh's standard input, to `~/.cache/huggingface/token` on the VM, the file huggingface_hub reads when no `HF_TOKEN` is set ([`HF_TOKEN_PATH` in constants.py, huggingface_hub v2.9.0](https://github.com/huggingface/huggingface_hub/blob/v2.9.0/src/huggingface_hub/constants.py)). The token is not on any command line, and it goes when the VM is deleted.

3. If the lab's steps call an API (a judge model, a gated dataset), copy the variables they need from my shell to the machine:

   ```bash
   gpu/gcp.sh env lab21 FLAB_JUDGE_MODEL OPENAI_API_KEY HF_TOKEN
   ```

   The values go through ssh's standard input into `~/.flab_env`, which only the machine's user can read, never onto a command line, and `run` loads that file. They are deleted with the machine. A model gateway that only my laptop can reach is not reachable from there, so this needs the provider's own key.

4. Run a step in the background, and look at its log:

   ```bash
   gpu/gcp.sh run lab15 15-images step5
   gpu/gcp.sh log lab15 15-images
   ```

   A lab's GPU steps use their own environment where they need one: lab 15's are in `labs/15-images/tier1/`, which `run.sh` uses for steps 5 to 7.

5. Copy the results back, then delete the machine:

   ```bash
   gpu/gcp.sh fetch lab15 15-images
   gpu/gcp.sh delete lab15
   ```

6. Record the machine, the hours and the cost in the lab's `results/gpu_runs.json`.

The result files record the GPU (`environment.hardware.nvidia_gpus`), the OS and every package version, but no host name, user name or project.

## Prices

Google Cloud's list prices for us-central1 (the page's default region), read on 29 December 2026 from https://cloud.google.com/products/compute/pricing/accelerator-optimized, per hour for the whole machine. Labs 15, 20 and 21 ran in us-west1-a, and lab 06's L4 dry run, lab 17's step 8 and lab 19 in us-east1-c, and their `gpu_runs.json` files use the us-central1 L4 price, so those costs are approximate (lab 09 also ran in us-east1-c; its file explains its price):

| Machine | GPU | On demand | Spot |
|---|---|---|---|
| g2-standard-8 | 1 x L4, 24 GB | $0.85 | $0.51 |
| g2-standard-24 | 2 x L4, 24 GB each | $2.00 | about $1.20 (see below) |
| a2-highgpu-1g | 1 x A100, 40 GB | $3.67 | $2.20 |
| a2-ultragpu-1g | 1 x A100, 80 GB | $5.07 | $3.04 |
| a3-highgpu-8g | 8 x H100, 80 GB | $88.49 | $52.70 |

The g2-standard-24 row (for lab 09) was read on 31 December 2026. Its spot cell did not come through; the two unlabelled values next to it, $1.26 and $0.90, are 63% and 45% of its on-demand price, the ratios of the 1-year and 3-year resource commitments in the other G2 rows. In those rows spot is 59.8% of on demand, which gives about $1.20 for g2-standard-24; `labs/09-rl/results/gpu_runs.json` uses that. An H100 costs about $11.06 per GPU-hour on demand and $6.59 on spot (the 8-GPU machine divided by 8); the 1-, 2- and 4-GPU H100 machines (a3-highgpu-1g, -2g, -4g) are sold as spot or flex-start only ([machine types](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines)). These are several times the prices the course's estimates assume, so `NOTES.md` sets the GPU budget and the order of work.

## Which GPU each lab needs

From the course (hardware and cost are its estimates, not measurements) and what has run. `gpu/BACKLOG.md` has every step.

| Lab | Tier 1 needs | Course estimate | Status |
|---|---|---|---|
| 01 GPU | one H100, with Nsight Systems | about 5 GPU-hours | ran on one H100: 0.31 machine-hours, about $2.03 |
| 02 Attention | one H100 with 80 GB | 4 to 6 h | ran on one H100: 1.86 machine-hours with a dry run, $12.26 |
| 03 MoE | one H100 (80 GB for Qwen3-30B-A3B and Qwen3-32B in FP8) | 5 to 7 h | ran on one H100: 0.94 machine-hours over three attempts, about $6.21 |
| 04 Pretraining | one GPU | about 8 GPU-hours | ran on A100 40GB machines: 8.53 machine-hours, about $27.38 (spot, then on demand after a preemption, then spot again for a second attempt at step 8) |
| 05 Training | a node with 2 to 4 GPUs (H100s for Float8) | 3 to 5 h | ran on 2 H100s (`a3-highgpu-2g`): 0.37 machine-hours, about $4.91 |
| 06 Serving | one H100 | 5 to 8 h | ran on one H100: 2.70 machine-hours, $17.79, after an L4 dry run (0.45 h, $0.23) |
| 07 Post-training | one H100 (written for one A100 80 GB) | 8 to 12 GPU-hours | ran on one H100 80 GB: 3.09 machine-hours, about $20.35 |
| 08 Thinking | one H100 (ran on one A100 40 GB, with LoRA; step 12 needs Docker) | about 15 GPU-hours | ran on one A100 40 GB: 4.61 machine-hours, $10.17 |
| 09 RL | one or two H100s | about 20 GPU-hours | ran on two L4s (g2-standard-24): 4.06 machine-hours, about $4.87 |
| 10 Loops | one H100 | about 15 GPU-hours | ran on one H100: 7.95 machine-hours over two sessions, $52.40 |
| 14 Computer use | one H100 (ran on one A100 40 GB, with nested virtualization for OSWorld's desktops) | about 10 GPU-hours | ran on one A100 40 GB: 5.13 machine-hours with three smoke runs, $11.30 (plus $0.47 of API calls from my Mac for step 11) |
| 15 Images | one GPU | about 4 h | ran on one L4: 0.88 machine-hours, $0.45 |
| 16 Diffusion LM | one H100 | about 6 GPU-hours | ran on one A100 40 GB: 4.22 machine-hours, $9.30 |
| 17 World models | one A100 or H100 | about 6 GPU-hours | ran on one A100 40 GB (steps 5 to 7, at most 2.95 machine-hours, at most $6.50) and one L4 (step 8, 4.15 machine-hours, $2.12) |
| 18 Robots | one GPU | 4 to 6 h | steps 5 and 6 ran on one L4: 1.67 machine-hours, $0.85 (step 7 needs an arm, not written) |
| 19 Continual | one H100 | about 15 GPU-hours | ran on one L4: 4.87 machine-hours over two runs, $2.49 |
| 20 Interpretability | one GPU | about 8 GPU-hours | ran on L4s: 1.95 machine-hours on two machines, $1.00 |
| 21 Safety | one GPU | 3 to 4 h | ran on L4s, two machines: 3.0 machine-hours with a reclaimed spot VM and a failed attempt, $2.42 |
| Capstone | one H100 80 GB, with Docker | 40 to 60 GPU-hours | ran on one H100 on 1 January 2027, all four stages: 5.41 machine-hours with setup and four failed starts, $35.68 (`capstone/results/gpu_runs.json`; `gpu/gcp.sh run NAME capstone STAGE`), plus $1.39 of API calls for the baseline |

Labs 11, 12 and 13 need API credit for Tier 1, not a GPU, except lab 11's step 9 (the model swap), which needs lab 10's vLLM server on one H100:

| Lab | Step | Needs | My estimate | Status |
|---|---|---|---|---|
| 11 Harness | 9, the model swap (`TERMINATION_ACTION=STOP MAX_RUN=16h gpu/gcp.sh create NAME a3-highgpu-1g ZONE`, `gpu/gcp.sh docker NAME`, then `gpu/gcp.sh run NAME 11-harness step9`) | one H100 80 GB with Docker (`a3-highgpu-1g`) | my estimate was about 7 to 11 machine-hours, about $46 to $73 on spot | ran on 1 January 2027 on one spot H100: 4.17 machine-hours, $27.49 (`results/gpu_runs.json`) |

Tier 2, the stretch steps, ran from 2 January 2027 with the budget and order in NOTES.md ("Tier 2: budget and order"):

| Lab | Tier 2 steps | Needs | The course's estimate | What it took |
|---|---|---|---|---|
| 02 Attention | the stretch task (`./run.sh tier2`; `--phase time` first to size it) | one H100 for 12 to 20 hours (ran on three A100 40GB, `a2-highgpu-1g`, one model each, after timed runs on an A100 and an L4) | 12 to 20 h, $30 to $80 | ran on 2 January 2027: 26.68 machine-hours, $57.82, of which 9.03 h ($19.91) were finished machines left idle while gcloud's login had expired; 2.0B tokens per model (`labs/02-attention/results/gpu_runs.json`) |
| 03 MoE | the stretch task (`./run.sh tier2 --download`, then `./run.sh tier2`) | 8 H100s in one node (`a3-highgpu-8g`) | 2 to 3 h, about $110 to $150 | ran on 2 January 2027: 0.80 machine-hours on a3-highgpu-8g, $42.15, plus a dry run on 2 L4s, 0.29 h, about $0.34 (`labs/03-moe/results/gpu_runs.json`) |
| 08 Thinking | 13 to 15 (`./run.sh tier2-smoke`, then `./run.sh tier2`; step 13's MLX scores with `./run.sh step13 --mlx` on a Mac) | one H100 (ran on two A100 40GB, `a2-highgpu-1g`, with Qwen3-0.6B and LoRA) | 20 to 40 more GPU-hours | ran on 2 January 2027 on two spot A100 40GB machines at once: 6.25 machine-hours, including a smoke run and a rerun of step 15's search, about $13.77 (`labs/08-thinking/results/gpu_runs.json`) |
| 16 Diffusion LM | 10 and 11 (`./run.sh step10`, `./run.sh step11`) | 2 to 8 GPUs (ran on 4 A100 40GB, `a2-highgpu-4g`, for step 10 and two single A100 40GB machines for step 11) | not given | ran on 2 January 2027: 14.03 machine-hours on three spot machines (one 10-minute preemption), $69.38 (`labs/16-diffusion-lm/results/gpu_runs.json`) |
| 20 Interpretability | 10 and 11 (`./run.sh step10`, `./run.sh step11`) | step 10: 80 GB of GPU memory (ran on 2 A100 40GB, `a2-highgpu-2g`); step 11: one L4 | not given | ran on 2 January 2027: 2.3 machine-hours on three spot machines (one L4 preempted), about $4.70 (`labs/20-interpretability/results/gpu_runs.json`) |

## What the GPU runs cost

Each lab's `results/gpu_runs.json` records its machines, hours and cost, and `capstone/results/gpu_runs.json` the capstone's. Adding up their runs gives at most 123.65 machine-hours and at most $446.36: at most 67.87 hours and $222.52 for Tier 1 of the 19 labs whose Tier 1 ran on a rented GPU (labs 01 to 11 and 14 to 21; lab 11's is its step 9), 50.36 hours and $188.16 for Tier 2 of labs 02, 03, 08, 16 and 20 (the table above), and 5.41 hours and $35.68 for the capstone's full run. Lab 17's Tier 1 share (at most 7.10 hours and $8.62) is an upper bound, because one of its machines was found stopped with no recorded stop time; that is why the totals are upper bounds. The largest shares are lab 16 ($78.68), lab 02 ($70.08), lab 10 ($52.40), lab 03 ($48.70) and the capstone ($35.68). These are the hours times the list prices above (lab 09's $1.20 an hour is worked out from the list, not read from it, and so are the prices of machines the table does not list), not the invoice: the disks of stopped machines and lab 04's snapshot are not counted. Lab 14's Tier 1 share is 5.13 hours and $11.30; its step 11 API calls ($0.47) are not GPU time and are not in this total, and neither are the capstone's API calls ($1.39) or the API calls of any Tier 2 step (each lab's README gives those).
