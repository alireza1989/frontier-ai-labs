# Plan

Run one phase per Claude Code session. Each session starts by reading CLAUDE.md, this file and NOTES.md, and ends by updating the status table in README.md, pushing, and telling me what was done, what was not, and what it cost.

## Repo layout

```
frontier-ai-labs/
  README.md              index: every lab, its course topic, hardware per tier, status
  LICENSE                MIT
  NOTES.md               fixes to the course specs, open questions, known gaps
  common/                the `flab` helper package (timing, results, seeds, plot style)
  labs/
    01-gpu/              one folder per lab, same layout in each:
      README.md          summary, hardware, setup, steps, checks, results
      pyproject.toml     pinned versions for this lab
      run.sh             ./run.sh <step>
      starter/           code with TODOs
      solution/          full code
      tests/             automated checks
      results/           committed logs and small figures from real runs
    02-attention/ ... 21-safety/
  capstone/
  scripts/run_all.sh     every laptop CPU step, small sizes
  .github/workflows/ci.yml
  spec/                  gitignored: the course briefs (input only)
```

Lab folder names follow `spec/labs/`: 01-gpu, 02-attention, 03-moe, 04-pretraining, 05-training, 06-serving, 07-posttraining, 08-thinking, 09-rl, 10-loops, 11-harness, 12-evaluation, 13-retrieval, 14-computer-use, 15-images, 16-diffusion-lm, 17-world-models, 18-robots, 19-continual, 20-interpretability, 21-safety.

## Phase 0: scaffold (first session)
1. This folder becomes the repo. Run `git init`, add `.gitignore` first (so `spec/` is never staged), then create the public repo and push over HTTPS: `gh repo create alireza1989/frontier-ai-labs --public --source=. --remote=origin --description "Code, solutions and checks for the labs in the free course Frontier AI from zero"`.
2. Add LICENSE (MIT, copyright Ali Darbehani), `.gitignore` (Python, uv, `.env`, `spec/`, data and weights folders), NOTES.md, and `common/` with `flab` and its tests.
3. Make all 21 lab folders with the layout above. Each README has the summary, hardware per tier, setup with pinned versions, the step list with the course's checks, and `Status: not run yet` on every step. `run.sh` lists the steps and exits with a clear message for steps not written yet.
4. Write the root README: what the repo is, a link to the course, how to run a lab, and the status table.
5. CI: ruff, and pytest for `common/` and any lab tests marked `cpu`, on Ubuntu. Keep it under five minutes.
6. Commit, check that the commit is signed, push, and stop.

## Phase 1: laptop labs, no API spend
Write and run the starters, solutions and tests for the Tier 0 steps that need only my Mac. Go in this order, one commit per lab:
1. 02-attention: KV cache calculator from real configs, then MHA, GQA, MLA and sliding window from scratch.
2. 05-training: memory calculator, the picotron CPU walk-through, Muon against AdamW.
3. 07-posttraining: GRPO and DPO by hand (test DPO against TRL), then LoRA SFT with mlx-lm.
4. 15-images: the two-moons flow model, guidance on MNIST, few-step distillation.
5. 03-moe: build and balance a small MoE; log routing (Qwen3-30B-A3B if my Mac has 32 GB or more, otherwise OLMoE or gpt-oss-20b as the brief says).
6. 01-gpu: GPU Puzzles (numba's CUDA simulator runs on a CPU), the Metal kernel and the bandwidth check. Triton Puzzles run in CI on Linux in interpreter mode, since Triton has no macOS wheels.
7. 20-interpretability: induction heads with TransformerLens, the injection probe.
8. 13-retrieval: corpus, BM25, hybrid and re-ranker with local models. The answering steps wait for Phase 2.
9. 17-world-models: the CarRacing world model and the MiniGrid agents.
10. 04-pretraining: the corpus pipeline and the quality classifier on a small shard. Run the twin training at a size that finishes in under two hours, and say it is smaller than the brief.
11. 16-diffusion-lm, 06-serving, 19-continual, 18-robots: the Tier 0 steps that run on Apple silicon or the CPU. If a step only works on CUDA, write it and mark it not run.

Before each lab, tell me roughly how long its runs will take on my Mac.

Status (31 December 2026): done. Every lab's laptop steps are written and have run, apart from the gaps each lab README lists (for example lab 20's browser step 1 and the Llama-3.1-8B row of lab 02, which is gated).

## Phase 2: API and Docker labs
Ask me for the budget first. Labs: 08-thinking, 09-rl (Tier 0), 10-loops, 11-harness, 12-evaluation, 14-computer-use, 21-safety, the answering steps of 13-retrieval, the SQL simulator in 17-world-models, and the labelling step of 04-pretraining. Use LiteLLM so any provider works, read keys from the environment, and record model ids and dollar cost in `results/`.

Status (31 December 2026): done. The paid laptop steps of these labs ran between 29 and 31 December 2026; each lab README gives its cost, and `gpu/BACKLOG.md` lists them. Each lab README says what was not done, for example lab 10's step 1 `--live` check and lab 14's QuarantineReader. Lab 13's Tier 1 (agentic search), which needs its own yes on cost, is not written.

## Phase 3: GPU tiers
Deferred on 2026-12-26: GPU steps are written and run together once I have a GPU, not written now. Until then, go on with Phase 1 and Phase 2. `gpu/BACKLOG.md` lists every waiting step; add any laptop step that turns out to need CUDA to it.

Write the Tier 1 and Tier 2 scripts so they run on a rented GPU with one command. Add `gpu/README.md`: which GPU each lab needs, how to set up a fresh box with uv, how to copy results back, and an estimate of GPU-hours per lab taken from the course. Mark every script not run until it has been run. I will run them later, or start a Claude Code session on the GPU box.

Status (31 December 2026): the GPU budget was set on 29 December (NOTES.md), and Tier 1 has been written and run, each lab on its own rented Google Cloud machines, several at once, for every lab with a GPU Tier 1 except lab 14, whose run is in progress. Lab 11's GPU step 9 is not written. No Tier 2 is written. `gpu/README.md` has the machines and what they cost, and `gpu/BACKLOG.md` the status of every GPU step.

## Phase 4: capstone
Scaffold `capstone/` from `spec/capstone.md`: the pipeline that chains the lab code (train, serve, run, inspect), configs, and the model card template. Mark it not run.

Status (31 December 2026): the four stage commands are written (`capstone/stages/`, `capstone/drivers/`) and their `--small` mode ran end to end on my Mac with a tiny random model. The full run is not run yet: it needs one H100 and the pre-registered values in `capstone/configs/`.

## Done means
- Every lab folder exists and its README states honestly what runs, what has run, and on what hardware.
- Every laptop step has a solution, a starter, tests, and committed results from a real run.
- `scripts/run_all.sh` passes on my Mac and CI passes on Linux.
