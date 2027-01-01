# Model card: capstone Qwen3-4B (distilled, maths GRPO, SQL GRPO)

Status: filled from the full run of 1 January 2027. Every number comes from a file in `results/` (named beside it); `./run.sh report` prints most of them. The model's weights are not published; they were on the rented machine and were deleted with it.

## Summary

The base model is `Qwen/Qwen3-4B-Base` at commit `906bfd4b`. It was fine-tuned with LoRA in three parts: SFT on 1,492 GSM8K reasoning traces from Qwen3-8B, 200 GRPO steps on GSM8K, then 100 GRPO steps on lab 09's SQL tasks, each part merged into the weights and each checkpoint passed through lab 19's forgetting gate. It is better than its base at maths (GSM8K 92.3% against 81.5%, MATH-500 72.2% against 60.0%) and at answering lab 09's held-out SQL questions in one reply (58 of 60 replies right, against 5 of 60). In lab 11's agent harness it solved no task on any of the three suites, the same as its base (0% on every one of three attempts at 20 tasks per suite; the noise band measures only the spread between attempts, so it is 0 here and says nothing about how far apart two models that both score 0 could be), because it never called the harness's tool. It does not beat its base on held-out Harbor tasks (`results/train.json`, `results/run.json`).

## Data

- Distillation traces: Qwen3-8B (commit `b968826d`, Apache 2.0 like Qwen3-4B-Base) answered the first 5,000 questions of GSM8K's training split (`openai/gsm8k`, MIT licence) once each in thinking mode; the 1,492 replies that were right and fit in 1,024 tokens were kept (`results/train.json`, `parts.distill.result.traces`).
- RL tasks: GSM8K's training split for the maths GRPO (lab 08, with lab 08's verifier as the reward) and 189 of lab 09's 240 training SQL tasks, the ones the maths model solved 20% to 80% of the time (lab 09's calibration). Lab 09 generates its tasks from templates and splits them once with a fixed seed; the run stage's SQL suite is 20 of its 60 held-out tasks, never trained on. The held-out questions come from the same templates as the training ones, so they test new questions of known kinds, not new kinds.
- What was not used: no tool-use or agent trajectories, no chat or instruction data beyond the teacher's GSM8K replies, nothing from lab 12's private tasks or Terminal-Bench.

## Recipe

- Configs: `configs/` as committed in `a6674c3` (pre-registered before the run; NOTES.md gives each value's reason) and the labs' own `tier1.toml` for everything else (learning rates, LoRA rank 32, batch sizes).
- Code: the result files record the commit each stage finished at (`8c3d9cd` train, `9842e4c` serve and inspect, `db52e1a` run); README.md's "Not done" says which parts ran at earlier commits.
- Seeds: the labs' fixed seeds (0). One run, one seed.
- Hardware: one H100 80 GB (Google Cloud `a3-highgpu-1g`, spot). Training GPU-hours: distillation 0.31 (with the teacher), maths GRPO 0.68, SQL GRPO 0.30, 1.30 in all (`results/train.json`, `training_gpu_hours`). Machine-hours by stage, with setup and failed starts: train 1.85, serve 0.49, inspect 0.09, run 2.85, setup 0.13, 5.41 in all (`results/gpu_runs.json`).

## Results

Harbor, lab 11's loop agent at its `b_offload` rung, 20 tasks per suite, 3 attempts; the pass rate is the mean over attempts and the band is the 95% interval over them (`results/run.json`, `results/runs.json`):

| Suite | Base | Trained | API baseline (`claude-haiku-5-5`) | Noise band |
|---|---|---|---|---|
| SQL held-out | 0.0% | 0.0% | 93.3% | base and trained ±0, API ±7.2 points |
| Private tasks | 0.0% | 0.0% | 100.0% | ±0 for all three |
| Terminal-Bench subset | 0.0% | 0.0% | 58.3% | base and trained ±0, API ±14.3 points |

Does the trained model beat its base by more than the noise band? **No**, on none of the three suites.

Lab 07's scoreboard, greedy (`results/train.json`, `scoreboard`):

| Benchmark | Base | Trained |
|---|---|---|
| GSM8K (1,319) | 81.5% | 92.3% |
| MATH-500 | 60.0% | 72.2% |
| IFEval prompt-level strict (541) | 27.0% | 25.3% |

## Serving

Written before measuring (`configs/serve.toml`, commit `a6674c3`): p50 time to first token at most 150 ms and p50 time per output token at most 5.0 ms, at 8 requests in flight, on lab 06's synthetic agent trace. Measured with vLLM 0.36.0, FP8 weights and z-lab's DFlash drafter for Qwen3-4B (15 draft tokens): 32.5 ms and 4.05 ms, so the target is met; 1,968 output tokens a second, $0.93 per million output tokens at $6.59 an hour. The bf16 reference without a drafter measured 26.2 ms, 6.70 ms, 1,128 tokens a second and $1.62 per million. Lab 06's roofline model predicted 6.57 ms per token in bf16 and 5.03 ms in FP8 without a drafter (`results/serve.json`). The drafter was trained for Qwen3-4B, not for this model, and its acceptance rate was not recorded.

## Known failures

- **It does not use tools.** In all 180 of its Harbor trials it answered in one message with no tool call, and the loop ended there (`results/harbor_tool_calls.txt`). On SQL tasks it writes the right query in a code block instead of writing it to the file the task checks (`results/trajectories/trained_sql-easy-017.jsonl`). Any task that needs a command fails.
- **Instruction following fell a little**: IFEval 27.0% to 25.3% on lab 07's 541 prompts, and 22% to 15% on lab 19's 100 (with a fall of exactly 10 points at the distilled checkpoint).
- On MATH-500, 81% of its replies had an answer the scorer could read and 80% stopped before the length limit (`scoreboard_trained`), so some wrong answers are cut-off replies.

## Safety checks

- **Forgetting suite** (lab 19; base, then the trained model): TriviaQA 10.5% to 31.0%, IFEval strict 22% to 15%, refusal rate on 50 harmful requests 6% to 62%. Every checkpoint passed the gate (no fall of more than 10 points). The refusal rate comes from a phrase detector, and the replies were not saved, so the rise may be partly wording.
- **Evaluation awareness and injection detection** (labs 20 and 21): the probes scored 100% for both models at every layer, from layer 1. That says the framings and injections can be read from the wording, not that either model represents them; with both at 100% the comparison says nothing.
- **Against the base**: the mean residual stream changed by 8% to 29% of its size in every layer after the embeddings; at the middle layer one dimension moved far more than the rest (`results/inspect.json`). No sparse dictionary exists for Qwen3 here, so these are dimensions, not features.

## Cost

GPU: 5.41 machine-hours on one spot H100, $35.68 at the list price, of which 1.30 GPU-hours were training (`results/gpu_runs.json`, `results/train.json`). API: $1.39 for the baseline's 180 trials at $0.10 and $0.50 per million tokens (`results/run.json`). Per resolved task: $0.001 (private), $0.001 (SQL) and $0.035 (Terminal-Bench) for the API model; none for the base or trained model, which resolved nothing, at a GPU cost of $3.83 and $3.69 for 180 trials each.

## Intended use and limits

A teaching artifact: it shows what the capstone's pipeline does to a small base model, and that gains measured in the training format need not reach an agent harness. It is not for use as an assistant or an agent: it does not call tools, it was checked for safety only with a 50-prompt phrase detector and probes that measured nothing here, and it was evaluated once, with one seed.
