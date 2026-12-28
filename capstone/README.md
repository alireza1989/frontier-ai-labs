# Capstone · One small model through the whole stack

This is the last part of [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/): take one small open model from base weights to a scored agent, in four stages that reuse the labs. The full brief is in the course; the course is free and needs a subscription on my site.

## Status

**Scaffold only. No stage has been run, and the four stage commands are not written.** What exists and works on a laptop: the config files (every value that I could not choose yet is left empty or zero, on purpose), the model card template, a status command that lists what each stage needs, and a dashboard that turns a list of runs into the one-page table, with tests. The training, serving, run and inspect stages need a GPU (about 40 to 60 GPU-hours on one H100 in the course's estimate, not a measurement of mine) and wait with the GPU steps in `gpu/BACKLOG.md`.

## Hardware

One H100 for about 40 to 60 hours, plus a few dollars of API calls for the baselines (the course's estimate).

## The four stages

| Stage | Course week | Reuses | What it hands over |
|---|---|---|---|
| train | 21 | `07-posttraining`, `08-thinking`, `09-rl`, `19-continual` | distilled and RL-trained checkpoint, gated on the forgetting suite |
| serve | 22 | `01-gpu`, `06-serving`, `16-diffusion-lm` | FP8 vLLM server with speculative decoding, TTFT, TPOT, throughput and cost per million tokens, checked against a roofline estimate |
| run | 23 | `10-loops`, `11-harness`, `12-evaluation` | the SQL tasks, private tasks and a Terminal-Bench subset in Harbor, three runs each, base model against trained model against one API model |
| inspect | 24 | `20-interpretability`, `21-safety` | probes for evaluation awareness and injection detection, and a feature diff against the base |

Each stage has a config in `configs/`. The model is Qwen3-4B-Base (the 1.7B base on a tight budget). The configs leave out numbers that should be written before the run, such as the latency target and the allowed drop on the forgetting suite, because the course's check is that they are set in advance.

## Commands

```bash
cd capstone
uv sync
./run.sh status     # what each stage needs, and how many result files each reused lab has
./run.sh check      # parse every config
./run.sh test       # 7 tests of the dashboard and the stage table
./run.sh report     # the dashboard, from results/runs.json (stops: there are no runs yet)
./run.sh train      # not written: exits with code 3 (same for serve, run and inspect)
```

`status` only counts committed files under `labs/*/results/`. It does not say whether they are good.

## What you hand in, and where it is

- A reproducible repository with training, serving, harness and Harbor configurations: the lab folders and `configs/`. The stage commands that tie them together are not written.
- A model card: `MODEL_CARD.md`, a template with every number marked `TODO`.
- A one-page dashboard: `dashboard.py`. It computes the pass rate of each model on each suite with its noise band (the 95% interval over the repeats), cost per resolved task and mean time, and says whether the trained model beats its base by more than the wider band. The tests use made-up numbers to check the arithmetic; no real run has gone through it.
- A short write-up of what you found: not started, because nothing has been measured.

## The course's checks

None is met yet.

- [ ] The trained model beats its base on held-out Harbor tasks by more than your measured noise band.
- [ ] Serving meets a latency target you wrote down before measuring, at a stated concurrency.
- [ ] Every number has a cost attached: GPU-hours, dollars per million tokens, dollars per resolved task.
- [ ] At least one result surprised you, and the write-up explains why.

## Not done

The stage commands, the data of `runs.json` (it needs lab 10 to 12's Harbor runs of a served model), a CI job for these tests (CI only looks for tests under `labs/`), and everything that needs the GPU.
