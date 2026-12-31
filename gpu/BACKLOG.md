# GPU backlog

The GPU steps of every lab wait until I have a GPU to run them on. Then I'll write and run them together, lab by lab, rather than write GPU code now that nobody can test. This file lists them all, so none is forgotten. Each lab's README has the full step list and marks every one of these steps `Status: not run yet`.

The hardware and cost columns are the course's estimates, not measurements. A row's status changes here when its steps are written and again when they have run, with the results in that lab's `results/`.

## Tier 1 and Tier 2 steps

| Lab | Tier | Steps | Hardware | Course estimate | Status |
|---|---|---|---|---|---|
| [01-gpu](../labs/01-gpu/) | 1 | 5 to 9 (`./run.sh tier1`: installs Nsight Systems, runs the GPU tests, then the steps; step 5 is arithmetic and runs on any CPU; `FLAB_SMALL=1` is a dry run for one L4; no model download or Hugging Face token) | One H100, with Nsight Systems | about 5 GPU-hours, $10–20 | ran on 31 December 2026 on one H100 (spot, `TERMINATION_ACTION=STOP`): 0.31 machine-hours with setup, about $2.03 (`results/gpu_runs.json`); no preemption |
| [01-gpu](../labs/01-gpu/) | 2 | 10 to 12 (step 12 also needs API credit for a coding agent) | One B200 | 2–3 h, $10–25 | not written |
| [02-attention](../labs/02-attention/) | 1 | 4 to 7 (`./run.sh tier1` runs 4, 6, 5, 7; steps 5 and 7 need no GPU; no Hugging Face token needed) | One H100 with 80 GB | 4–6 h, $10–25 | ran on 31 December 2026 on one H100 (spot), with a dry run first on the same machine: 1.86 billed hours, about $12.26 (`results/gpu_runs.json`); step 5's 10% check fails for Kimi-Linear (the calculator leaves out vLLM's runtime memory); Kimi-Linear ran with a BF16 KV cache only (vLLM 0.36.0 can't use FP8 for it on an H100) |
| [02-attention](../labs/02-attention/) | 2 | the stretch task | One H100 for 12 to 20 hours | 12–20 h, $30–80 | not written |
| [03-moe](../labs/03-moe/) | 1 | 4 to 7 (`./run.sh tier1`; `FLAB_SMALL=1` is a dry run on the same machine; no Hugging Face token needed) | One H100 (Qwen3-30B-A3B and Qwen3-32B in FP8 need 80 GB; steps 6 and 7 alone fit 24 GB) | 5–7 h, $15–30 | ran on 31 December 2026 on one H100 80 GB (spot): 0.94 machine-hours over three attempts (the first two stopped on a missing `nvcc` path and a missing `make`), about $6.21 (`results/gpu_runs.json`) |
| [03-moe](../labs/03-moe/) | 2 | the stretch task | One 8×H100 node | 2–3 h, about $110–150 | not written |
| [04-pretraining](../labs/04-pretraining/) | 1 | 6 to 8 (at smaller sizes than the brief: 9 M to 54 M parameters and a 105 M test model; 40 M tokens rewritten) | One GPU | about 8 GPU-hours, $15–40 | ran on 31 December 2026 on A100 40GB machines: 8.53 machine-hours, about $27.38 (1.28 h spot until Google took it back, then 5.84 h on demand, then 1.41 h spot for step 8's second attempt); the prediction landed 1.16% from the measured loss; step 8's first attempt was flawed, and the second found that rewritten text did not help at this scale |
| [05-training](../labs/05-training/) | 1 | 4 to 7 (`./run.sh tier1-smoke`, then `./run.sh tier1`: data, steps 4 to 6 with torchrun on every GPU, step 7 from their results; finished runs are skipped after a reclaimed spot machine; my own FSDP2/DDP/torchao loop, since TorchTitan 0.5.0 has no Float8 for Hopper; no Hugging Face token) | One node with 2 to 4 GPUs (H100s for step 5, Float8); written for 2 H100s (`a3-highgpu-2g`, spot, `TERMINATION_ACTION=STOP`) | 3–5 h, $25–60 | ran on 31 December 2026 on 2 H100s (`a3-highgpu-2g`, spot, `TERMINATION_ACTION=STOP`): 0.37 machine-hours with setup and the smoke run, about $4.91 (`results/gpu_runs.json`); no preemption |
| [05-training](../labs/05-training/) | 2 | 8 to 11 | One 8×H100 node | 3–4 h, about $140–200 | not written |
| [06-serving](../labs/06-serving/) | 1 | 5 to 8 (`./run.sh tier1`; step 8 compares with the H100 predictions in `results/step4_cost_model.json`; step 5's agent trace is synthetic, from step 2's seeded generator, as no Harbor traces are committed; `FLAB_SMALL=1` is a dry run for one L4) | One H100 | 5–8 h, $15–35 | ran on 31 December 2026 on one H100: 2.70 machine-hours, about $17.79, plus an L4 dry run of 0.45 h, about $0.23 (`results/gpu_runs.json`) |
| [06-serving](../labs/06-serving/) | 2 | the stretch task | One 8×H100 node | 3–4 h, about $150–200 | not written |
| [07-posttraining](../labs/07-posttraining/) | 1 | 4 to 7 | One H100 (written for one A100 80 GB) | 8–12 GPU-hours, $20–45 | ran on 31 December 2026 on one H100 80 GB (spot; no A100 80 GB quota): 3.09 machine-hours with setup and a failed first smoke run, about $20.35 |
| [07-posttraining](../labs/07-posttraining/) | 2 | 8 to 10 | A Tinker account or one 8×H100 node | not given | not written |
| [08-thinking](../labs/08-thinking/) | 1 | 7 to 12 (step 12 also needs Docker on the VM) | One H100 for about 15 hours; ran on one A100 40 GB (`a2-highgpu-1g`) with LoRA | about 15 GPU-hours, $30–60 | ran on 31 December 2026 on one A100 40 GB (spot, no preemption): 4.61 machine-hours with a failed first smoke run and a first full run that stopped at step 11, $10.17 |
| [08-thinking](../labs/08-thinking/) | 2 | 13 to 15 | One H100 for 20 to 40 more hours | 20–40 more GPU-hours | not written |
| [09-rl](../labs/09-rl/) | 1 | 6 to 11 (step 11's Harbor part, `step11-harbor`, runs on a laptop with Docker) | One or two H100s; ran on one g2-standard-24 (two L4s, 24 GB each) | about 20 GPU-hours, $40–100 | ran on 31 December 2026 on two L4s (spot, us-east1-c): 4.06 machine-hours with a failed first smoke run, about $4.87; step 11's Harbor replay (laptop, Docker) not run yet |
| [09-rl](../labs/09-rl/) | 2 | 12 to 14 | One 8×H100 node for a day | about $150–300 | not written |
| [10-loops](../labs/10-loops/) | 1 | 6 to 9 | One H100 for about 15 hours | about 15 GPU-hours, $30–60 | not written |
| [10-loops](../labs/10-loops/) | 2 | 10 and 11 | not stated in the course | not given | not written |
| [11-harness](../labs/11-harness/) | 1 | 9 (the model swap) | The vLLM server from lab 10 on one H100 | not given | not written |
| [11-harness](../labs/11-harness/) | 2 | 10 and 11 | One GPU | not given | not written |
| [14-computer-use](../labs/14-computer-use/) | 1 | 10 and 11 | One H100 | about 10 GPU-hours, $20–50 | not written |
| [14-computer-use](../labs/14-computer-use/) | 2 | 12 and 13 | not stated in the course | not given | not written |
| [15-images](../labs/15-images/) | 1 | 5 to 7 | One GPU for about 4 hours | about $10–20, 4 h | ran on 30 December 2026 on one L4 (spot): 0.88 machine-hours with a failed first attempt, $0.45 |
| [16-diffusion-lm](../labs/16-diffusion-lm/) | 1 | 5 to 8 | One H100 (ran on one A100 40 GB) | about 6 GPU-hours, $15–30 | ran on 31 December 2026 on one A100 40 GB (spot): 4.22 machine-hours, about $9.30 |
| [16-diffusion-lm](../labs/16-diffusion-lm/) | 1 | 9 (Mercury 2's API; needs no GPU but costs a few dollars and an Inception Labs key) | An API key | a few dollars, per the course | not written; I have not checked the API's docs or prices yet |
| [16-diffusion-lm](../labs/16-diffusion-lm/) | 2 | 10 and 11 | 2 to 8 GPUs | not given | not written |
| [17-world-models](../labs/17-world-models/) | 1 | 5 to 8 | One A100 or H100 class GPU | about 6 GPU-hours, $10–30 | ran on 31 December 2026: steps 5 to 7 on one A100 40 GB (spot, at most 2.95 machine-hours with a first attempt that ran out of memory, at most $6.50), step 8 on one L4 (spot, 4.15 machine-hours, $2.12); the full Wan2.2 VAE does not fit in 40 GB at its default decode size |
| [17-world-models](../labs/17-world-models/) | 2 | 9 and 10 | One 8-GPU node for a day | about $150–300 | not written |
| [18-robots](../labs/18-robots/) | 1 | 5 to 7 (step 7 needs an SO-101 arm, optional) | One GPU for 4 to 6 hours | about $15–25, 4–6 h | steps 5 and 6 ran on 31 December 2026 on one L4 (spot): 1.67 machine-hours, $0.85; step 7 not written: it needs an SO-101 arm, which I don't have |
| [19-continual](../labs/19-continual/) | 1 | 6 to 9 | One H100 for about 15 hours | about 15 GPU-hours, $30–60 | ran on 31 December 2026 on one L4 (spot, stop on reclaim): 4.87 machine-hours over two runs (the first one's self-distillation collapsed and its step 9 ran out of memory; fixed and rerun), $2.49 |
| [19-continual](../labs/19-continual/) | 2 | 10 to 12 | not stated in the course | not given | not written |
| [20-interpretability](../labs/20-interpretability/) | 1 | 6 to 9 (steps 6 to 8 need the Gemma licence and `gpu/gcp.sh hf-token`) | One GPU; ran on one L4 (24 GB) at a time | about 8 GPU-hours, $10–40 | ran on 31 December 2026 on L4s (spot), two machines: 1.95 machine-hours, including six runs of step 8, $1.00 |
| [20-interpretability](../labs/20-interpretability/) | 2 | 10 and 11 | not stated in the course | not given | not written |
| [21-safety](../labs/21-safety/) | 1 | 5 to 7 (also needs a judge's API key) | One GPU for 3 to 4 hours | about $10–20, 3–4 h | ran on 31 December 2026 on L4s, two machines (a spot VM that Google reclaimed, then an on-demand one): 3.0 machine-hours, $2.42, plus about $0.55 of judge calls with `gpt-4o-mini` |

By the course's estimates, Tier 1 of these labs comes to about $330–750 of rented GPU time in all. Tier 2 is larger, and several of its estimates are not given.

Lab 03's step 7 trains only a small linear probe, but it needs OLMoE in bfloat16 (13.8 GB) to record the hidden states step 2 didn't save, so it runs with the other Tier 1 steps on the GPU machine. It can also run on a Mac with enough memory (`--device mps`), which I haven't tried.

Tier 1 of labs 11, 12 and 13 needs API credit, not a GPU, so it is not on this list. The Phase 2 budget in NOTES.md covers only the laptop steps of those labs; their Tier 1 (the course estimates $50–150 for lab 11, about $20 for lab 12 and about $10 for lab 13) needs a separate yes. Lab 11's Tier 1 steps 7 and 8 ran on 31 December 2026 within its $30 share (row below); its step 9 needs a GPU and is in the table above.

## Laptop steps that turned out to need CUDA

Some laptop (Tier 0) steps may only work on CUDA. When one does, its code is written, it is marked not run in its lab's README, and it is listed here.

| Lab | Step | Why it needs CUDA | Status |
|---|---|---|---|
| none yet | | | |

## Laptop steps that wait for a paid model or an API key

These were written and not run, or not written, because they need an API key or a hosted model. The status column says when one has run. They are not GPU steps, but they wait with the GPU steps and get done together later. Each needs a yes on the cost first.

| Lab | Step | What is missing | Expected cost | Status |
|---|---|---|---|---|
| [20-interpretability](../labs/20-interpretability/) | 4, the hosted judge | A key in the environment (for example `ANTHROPIC_API_KEY`) and a model id. Cost approved on 26 December 2026. Run: `./run.sh step4 --api-judge <model id>` | well under $0.10 for the 60 held-out prompts, by token count | ran on 29 December 2026 with `anthropic/claude-haiku-5-5`: $0.0015 a run, three runs |
| [20-interpretability](../labs/20-interpretability/) | 1, three Neuronpedia graphs | A browser task on neuronpedia.org; no code | $0 | not done |
| [13-retrieval](../labs/13-retrieval/) | 5, answers with citations | A key in the environment and a litellm model id. Needs a yes on the cost first. Run: `./run.sh step5 --model <model id>`, then hand-check 30 answers | under $1 for a small hosted model, by token count (about 0.25 M input and 0.015 M output tokens); the real cost goes in `results/` | ran on 29 December 2026 with `claude-haiku-5-5`: $0.042; the 30-answer hand check was done by a language model |
| [13-retrieval](../labs/13-retrieval/) | 3, Qwen3-Embedding-0.6B | A machine with several GB of free memory (it starved on my 16 GB Mac). Run: `./run.sh step3 --models bge-small qwen3-0.6b` | $0 | ran on 30 December 2026 on an M5 Pro (48 GB) |
| [13-retrieval](../labs/13-retrieval/) | 6 to 8, agentic search | Not written. About $10 of API credit and a model id | about $10 (the course's estimate) | not written |
| [17-world-models](../labs/17-world-models/) | 3 and 4, the SQL simulator and its fidelity | A key in the environment (for example `ANTHROPIC_API_KEY`) and a litellm model id. Needs a yes on the cost first. Run: `./run.sh step3 --model claude-haiku-5-5`, then `./run.sh step4 --model claude-haiku-5-5` (add `--dry-run` to see the estimate again) | about $0.63 with claude-haiku-5-5 by token count: $0.003 for step 3, $0.05 for the 200-query fidelity part and $0.58 for the agent part (60 held-out tasks, 3 samples each, in both environments), assuming 400 output tokens a call. Thinking tokens bill as output, so I'd budget $1.50. Inside the lab's $5 share | ran on 29 December 2026 with `claude-haiku-5-5`: $0.0017 for step 3 and $0.21 for step 4 |
| [04-pretraining](../labs/04-pretraining/) | 3, the LLM labelling | A key in the environment (for example `ANTHROPIC_API_KEY`) and a litellm model id. Needs a yes on the cost first. Run: `./run.sh label --model claude-haiku-5-5` (`--dry-run` now estimates about $0.29, assuming 200 output tokens a page), then `./run.sh step3 --labels llm` to train the classifier on those 2,000 labels instead of FineWeb-Edu's published scores | estimated about $0.09 before the run (2 output tokens a page assumed); actual in the next column | ran on 29 December 2026 with `claude-haiku-5-5`: $0.18, plus $0.13 for a first run that failed and a check |
| [08-thinking](../labs/08-thinking/) | 6, the recursive loop against plain prompting | `FLAB_API_BACKEND`, `FLAB_API_MODEL` and the provider's key. Needs a yes on the cost first. Run: `./run.sh step6 --yes` (the cap is `FLAB_BUDGET_USD`, default 3) | up to $5 (the lab's share in NOTES.md, a cap, not an estimate) | ran on 29 December 2026 with `claude-haiku-5-5`: $0.19 |
| [09-rl](../labs/09-rl/) | 3, two cheap API models in the calibration | A key and a model id. Needs a yes on the cost first. Run: `./run.sh step3 --api MODEL --yes` for each model | up to $5 (cap) | ran on 29 December 2026 with `gpt-4o-mini` and `gpt-4.1-mini`: $0.37, plus $0.18 for a first run on 60 tasks |
| [10-loops](../labs/10-loops/) | 1 live check, 2 to 5 | Docker, a key, a model id and the two prices; step 5 also needs your `questions.json` (its search uses Wikipedia's API, which needs no key). Run: `./run.sh step1 --live`, then `step2 --yes` to `step5 --yes` | up to $20 (cap) | steps 2 to 5 ran on 31 December 2026 with `claude-haiku-5-5`: $4.16 for steps 2 and 3 by Harbor's record ($4.42 for all trials), plus, for step 5's answers, $0.07 recorded in the run reported and $0.11 by token count in a first run whose search failed (judge calls not recorded); step 5's questions and its blind grading were made by a language model; step 1 `--live` not run |
| [11-harness](../labs/11-harness/) | 2, 4, 5 and 6 model parts, 7 and 8 | Docker and a key. Run: `./run.sh step2 --yes`, `step4 --yes`, `step5 --yes`, `step6 --yes`, `step7 --score vNN` for each version a coding agent proposes, `step8 --yes --tuned <rung> --searched <version>` | up to $30 (cap) | ran on 30 and 31 December 2026 with `claude-haiku-5-5` (two rungs of step 4 also with `gpt-4o-mini`): $8.82 recorded by Harbor, $9.43 counting the trials Harbor recorded nothing for (from the agent's logs), plus $0.59 for two rungs thrown away after the Mac slept. Steps 5 and 6's few calls and step 7's proposer (a language model) are not counted. No change beat the noise band |
| [12-evaluation](../labs/12-evaluation/) | 1 trial, 2, 3, 8 | Docker and a key. Run: `./run.sh step1 --yes`, `step2 --yes`, `step3 --yes`; step 8 needs your hand labels in `outputs/pairs.json` first | up to $20 (cap) | steps 1 to 3 ran on 30 December 2026 with `claude-haiku-5-5`: $13.63 for 240 trials; step 8 waits for hand labels |
| [14-computer-use](../labs/14-computer-use/) | 3, 5 and 6 with real agents, 9's large model | A key (a vision model for the pixel agent) and a model id. Run: `./run.sh step3 --model MODEL --yes`, `step5 --model MODEL --yes`, `step6 --model MODEL --yes`, `step9 --small mineru --large MODEL --yes`. Each prints a rough estimate first | up to $20 (cap) | ran on 29 December 2026 with `claude-haiku-5-5`: at least $1.02 recorded (about $1.11 with step 6's unrecorded runs, an estimate), plus $0.40 for a first run of step 3 |
| [21-safety](../labs/21-safety/) | 1 with a hosted judge, 2 (30 agent runs), 3 and 4 | A key for the agent and the monitor; access to the gated XSTest dataset (request it on its Hugging Face page); your hand labels in `labels.json` for steps 3 and 4. Run: `./run.sh step1 --yes`, `step2 --yes`, `step3 --yes`, `step4 --yes` | up to $5 (cap) | ran on 30 December 2026: about $0.46, plus $0.46 for two step 1 runs that went wrong; labels made by a language model |

## Before the first GPU run

- Ask before renting anything, with the expected cost.
- `gpu/README.md` is written: how to set up a fresh machine with uv, how to copy results back, and which GPU each lab needs.
- Record the GPU, the hours used and the cost in each result file, as the laptop steps record theirs.
