# Running the GPU tiers

Tier 1 and Tier 2 of most labs need an NVIDIA GPU. I rent one on Google Cloud for each lab, run its GPU steps, copy the results back and delete the machine. `gpu/gcp.sh` does each of those, with the `gcloud` command-line tool; another cloud works the same way if you replace those commands.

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

3. Run a step in the background, and look at its log:

   ```bash
   gpu/gcp.sh run lab15 15-images step5
   gpu/gcp.sh log lab15 15-images
   ```

   A lab's GPU steps use their own environment where they need one: lab 15's are in `labs/15-images/tier1/`, which `run.sh` uses for steps 5 to 7.

4. Copy the results back, then delete the machine:

   ```bash
   gpu/gcp.sh fetch lab15 15-images
   gpu/gcp.sh delete lab15
   ```

5. Record the machine, the hours and the cost in the lab's `results/gpu_runs.json`.

The result files record the GPU (`environment.hardware.nvidia_gpus`), the OS and every package version, but no host name, user name or project.

## Prices

Google Cloud's list prices for us-central1 (the page's default region), read on 29 December 2026 from https://cloud.google.com/products/compute/pricing/accelerator-optimized, per hour for the whole machine. Lab 15 ran in us-west1-a, and its `gpu_runs.json` uses the us-central1 L4 price, so its cost is approximate:

| Machine | GPU | On demand | Spot |
|---|---|---|---|
| g2-standard-8 | 1 x L4, 24 GB | $0.85 | $0.51 |
| a2-highgpu-1g | 1 x A100, 40 GB | $3.67 | $2.20 |
| a2-ultragpu-1g | 1 x A100, 80 GB | $5.07 | $3.04 |
| a3-highgpu-8g | 8 x H100, 80 GB | $88.49 | $52.70 |

An H100 costs about $11.06 per GPU-hour on demand and $6.59 on spot (the 8-GPU machine divided by 8); the 1-, 2- and 4-GPU H100 machines (a3-highgpu-1g, -2g, -4g) are sold as spot or flex-start only ([machine types](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines)). These are several times the prices the course's estimates assume, so `NOTES.md` sets the GPU budget and the order of work.

## Which GPU each lab needs

From the course (hardware and cost are its estimates, not measurements) and what has run. `gpu/BACKLOG.md` has every step.

| Lab | Tier 1 needs | Course estimate | Status |
|---|---|---|---|
| 01 GPU | one H100, with Nsight Systems | about 5 GPU-hours | not written |
| 02 Attention | one H100 with 80 GB | 4 to 6 h | not written |
| 03 MoE | one H100 | 5 to 7 h | not written |
| 04 Pretraining | one GPU | about 8 GPU-hours | ran on A100 40GB machines: 8.53 machine-hours, about $27.38 (spot, then on demand after a preemption, then spot again for a second attempt at step 8) |
| 05 Training | a node with 2 to 4 GPUs (H100s for Float8) | 3 to 5 h | not written |
| 06 Serving | one H100 | 5 to 8 h | not written |
| 07 Post-training | one H100 | 8 to 12 GPU-hours | not written |
| 08 Thinking | one H100 | about 15 GPU-hours | not written |
| 09 RL | one or two H100s | about 20 GPU-hours | not written |
| 10 Loops | one H100 | about 15 GPU-hours | not written |
| 14 Computer use | one H100 | about 10 GPU-hours | not written |
| 15 Images | one GPU | about 4 h | ran on one L4: 0.88 machine-hours, $0.45 |
| 16 Diffusion LM | one H100 | about 6 GPU-hours | not written |
| 17 World models | one A100 or H100 | about 6 GPU-hours | not written |
| 18 Robots | one GPU | 4 to 6 h | not written |
| 19 Continual | one H100 | about 15 GPU-hours | not written |
| 20 Interpretability | one GPU | about 8 GPU-hours | not written |
| 21 Safety | one GPU | 3 to 4 h | not written |

Labs 11, 12 and 13 need API credit for Tier 1, not a GPU.
