# Lab 10 · One loop, two agents, one overnight run

Course chapter 21, "The agent loop", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `loops`.

This lab writes a minimal agent loop, scores it against mini-SWE-agent on Terminal-Bench tasks in Harbor, and measures what each autonomy feature (a done check, a progress file, an evaluator, compaction, guardrails) adds per dollar. It then reuses the loop as a research agent, and on a rented GPU runs it on an open model and overnight on a real spec.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Tier 0 steps 1 to 5 have run. Step 1 ran with a scripted model in a real Docker container. Steps 2 to 5 ran on 31 December 2026 on my newer Mac (M5 Pro, 48 GB), with `claude-haiku-5-5` through the API at $0.10 per million input tokens and $0.50 per million output tokens (the prices I gave the harness), Harbor 0.31.0, mini-swe-agent 3.1.0 and the Terminal-Bench 2 tasks in Docker. Steps 2 and 3 cost $4.16 by Harbor's record and $4.42 once the trials Harbor recorded nothing for are added from the loop's own logs (`results/step4_audit.json`). Step 5 ran twice: the answers of the run reported here cost $0.07 by its own record, and those of a first run, whose search failed, $0.11 by their token counts; neither recorded the judge's calls. Step 1's `--live` mode ran on the evening of 1 January 2027, my local time (2 January in UTC, the time the result file records), with the same model: two model calls, 979 input and 99 output tokens, $0.00015 at those prices (`results/step1_live.json`). I ran it three times, because the first two recorded no cost, and only the last run's files are kept; if the other two used about as many tokens, the three cost about $0.0004 together, an estimate. Tier 1 ran on a rented H100 (see below); Tier 2 is not written and waits in [gpu/BACKLOG.md](../../gpu/BACKLOG.md).

**With 20 tasks, no difference in this lab is larger than the noise.** Two runs of the unchanged loop solved 11 and 12 tasks, but they disagreed on 5 of the 20. Two of the five ingredients, compaction and guardrails, never acted in their runs, so those runs were in effect two more runs of the same loop: the four solved 11, 12, 11 and 14 tasks. mini-SWE-agent solved 15, 20 points above the loop's first run, so the course's 10-point check failed in this run, but even that gap is not clearly larger than the noise (step 2).

Two faults in the code affected these runs:

- A command that ran past its 120-second limit ended the whole trial, because Harbor raises an error for it and the loop's `HarborShell` did not catch it. This ended 15 of the 140 loop trials (step 4). `HarborShell` now returns exit code 124 for such a command, as lab 11's does, so the model sees the time-out and the trial goes on. All of Tier 0's results (steps 2 to 4) predate that fix, and I have not rerun them. Tier 1's step 6 ran the 2 trials that hit it again with the fix.
- In the first run of step 5 the research agents' web search most likely failed on every call, because the search function sent [httpx's default User-Agent](https://github.com/encode/httpx/blob/0.29.0/httpx/_client.py) (`python-httpx/0.29.0`), which [Wikimedia's User-Agent policy](https://meta.wikimedia.org/wiki/User-Agent_policy) refuses. The search function now sends its own name with this repository's URL as a contact, and step 5 was run again with it; that rerun is the step 5 result (step 5).

Step 5's 15 questions are not from my own field, as the brief asks: I delegated them, and a language model wrote them, public-knowledge questions about computing history with reference answers. The blind grading of step 5 was also done by a language model, not by me.

Tier 1 (steps 6 to 9) ran on 31 December 2026 on one spot H100 (`a3-highgpu-1g`), over two sessions of the same machine: 7.95 machine-hours, $52.40 at the spot list price (`results/gpu_runs.json`). The open model was Qwen3-Coder-30B-A3B-Instruct in FP8, served by vLLM. On step 2's 20 tasks the loop solved 4 with it and mini-SWE-agent 2, against 11 and 15 with `claude-haiku-5-5`. Left for 3 hours on a spec with 50 acceptance tests, the loop reached 23 passing at its best and ended at 10. The curve measures the working tree, and almost nothing was committed: most drops are half-finished edits from sessions that ran out of tokens, left for the next session. In autoresearch's ratchet it kept no change that beat the baseline by more than the spread between runs of the unchanged model. I scaled the two eight-hour runs of the brief down to 3 hours each. Details and what failed are under each step.

What step 1 shows is only that the loop, the Docker shell and the log work. The scripted model plays back two fixed replies, so it says nothing about how good a model is inside the loop.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop with Docker and $20 to $50 of API credit. | $20–50 in API calls, about 14 hours |
| Tier 1 | One rented H100 for about 15 hours. | about 15 GPU-hours, $30–60 |
| Tier 2 | Not stated in the course. | not given |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

Before the run I sized Tier 1 for one spot H100 (`a3-highgpu-1g`) for about 9 to 10 hours, which at $6.59 an hour is about $60 to $66 if Google does not take the machine back. That is my estimate, not a measurement. To get there I cut the two eight-hour runs: step 7 and step 9 run 3 hours each by default (`--hours 8` gives the brief's full night). Why an H100 and not a cheaper GPU is in the Tier 1 section below. It took 7.95 machine-hours, $52.40, including a first session whose step 9 was killed (`results/gpu_runs.json`).

## Setup

`uv sync` and step 1 worked on my M1 Pro with Docker Desktop, and steps 2 to 5 ran on my M5 Pro with Docker Desktop. Most Terminal-Bench 2 images are built for x86, so on an Apple silicon Mac Docker runs them under Rosetta. I have not tried Linux.

```bash
cd labs/10-loops
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: openai 3.76.1, harbor 0.31.0, mini-swe-agent 3.1.0, litellm 1.115.0. Each lab also installs `flab`, the shared helpers in `common/`.

Tier 1 runs on a rented Linux machine with an NVIDIA GPU. vLLM lives in its own environment, `tier1/` (torch 2.14.0, vllm 0.36.0, transformers 5.27.1), because it pins its own CUDA build of torch. The steps themselves run in the lab's main environment, which has Harbor and the openai client, and start `vllm serve` from `tier1/.venv`. The course lists vllm 0.35.0; I use 0.36.0, which the other Tier 1 labs in this repo pin. Step 9 clones karpathy/autoresearch at a pinned commit and uses its own uv project. `./run.sh setup` does the one-time setup on the GPU machine (see Tier 1 below). Tier 2 is not written.

Steps that call a model API read the key from the provider's environment variable, such as `OPENAI_API_KEY`, and the model from `FLAB_API_MODEL` in Harbor's `provider/model` form. The loop speaks the OpenAI-compatible chat format, so `OPENAI_BASE_URL` can point it at another endpoint. Set `FLAB_PRICE_IN` and `FLAB_PRICE_OUT` (dollars per million input and output tokens); without them the loop records every cost as $0 and its dollar cap does nothing. Never put a key in a file in this repo. My calls were routed differently from a plain provider key; the note "Hosted model calls and the cost they record" in NOTES.md applies.

Docker must be installed and running for the steps that use it. Keep the machine awake while steps 2 and 3 run; I started them under `caffeinate -i` on the Mac.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it is a test in `tests/`.

Pass rates in steps 2 to 4 are out of 20 tasks, so one task is 5 points. "Cost per solved" is all the money a run spent divided by the tasks it solved. "Recorded" means Harbor's record; "all trials" adds the trials Harbor recorded nothing for, from the loop's own log (step 4 explains why there are such trials).

### Tier 0 · Laptop

#### Step 1 · Write the loop

Status: run (scripted model, and live with `claude-haiku-5-5`). Needs: Docker, and an API key for `--live`. Run: `./run.sh step1`; `./run.sh step1 --live` does the same task with a real model (paid, a fraction of a cent; set `FLAB_API_MODEL`, `OPENAI_BASE_URL` if you use a gateway, and `FLAB_PRICE_IN` and `FLAB_PRICE_OUT` so the cost is recorded). The live run with `claude-haiku-5-5` wrote the file and stopped after two model calls, with the log's events in order: start, model_call, model_reply, tool_result, model_call, model_reply, end (`results/step1_live.json`).

Check: Run one trivial task by hand ("create hello.txt") and read the JSONL log. Every model call, tool call and result should be there in order.

The loop is `solution/loop.py`. It sends the conversation to a model, runs the bash command the model asks for in a container (`python:3.12-slim`, started with `docker run` and used with `docker exec`), appends the output and repeats until the model answers without a command, or a step, token or cost budget runs out. Every event goes to a JSONL log. Result, from `results/step1_run.json` and `results/step1_log.jsonl`: the log has the events `start, model_call, model_reply, tool_result, model_call, model_reply, end` in that order, `hello.txt` in the container contains `hello`, and the run took 2 steps and 1.08 seconds. The brief asks for a loop under 200 lines. The `Agent` class is 147 lines, but `loop.py` as a whole is 340 because it also holds the Docker shell, the OpenAI-compatible client and the config.

#### Step 2 · Get a baseline

Status: ran on 31 December 2026 with `claude-haiku-5-5`, 40 trials, $1.44 (by Harbor's record and for all trials alike, to the cent). Needs: laptop with Docker and an API key. Run: `./run.sh step2` picks the tasks (free); `./run.sh step2 --yes` runs both agents.

I wrote the agent as a Harbor agent (`solution/harbor_agent.py`, `harbor run -a solution.harbor_agent:LoopAgent`). `bench.py` picks 20 Terminal-Bench 2 tasks with seed 0 from those that ask for 1 CPU, 2,048 MB and no GPU, and writes them to `tasks20.json`. Harbor then runs each agent on those 20 tasks, 4 at a time, and the task's own tests decide whether a task is solved. Both agents use the same tasks and the same `FLAB_API_MODEL`. The loop runs with its defaults: at most 60 steps and 400,000 tokens a task, and 120 seconds a command.

Result (`results/step2_baseline.json`; the "all trials" column and the paired counts are from `results/step4_audit.json`):

| Agent | Solved | Pass rate | Cost per task, recorded | Cost per solved, recorded | Cost per solved, all trials | Tokens per task | Seconds per task |
|---|---|---|---|---|---|---|---|
| this loop | 11 of 20 | 55% | $0.0225 | $0.0409 | $0.0412 | 137,496 | 158 |
| mini-SWE-agent | 15 of 20 | 75% | $0.0495 | $0.0660 | $0.0660 | 409,845 | 145 |

The gap is 20 points, so the course's check (the loop within 10 points of mini-SWE-agent) failed in this run. mini-SWE-agent used about three times the tokens per task and spent about 60% more per solved task. Seconds per task is the agent's own time inside a trial; the two jobs took 19.6 and 22.5 minutes.

What the noise allows me to say: mini-SWE-agent solved 6 tasks that the loop did not (`chess-best-move`, `kv-store-grpc`, `mailman`, `path-tracing`, `polyglot-rust-c`, `schemelike-metacircular-eval`) and the loop solved 2 that mini-SWE-agent did not (`git-multibranch`, `sanitize-git-repo`). If each of those 8 tasks were a coin toss between the two agents, a split of 6 to 2 or more uneven, in either direction, would come up 29% of the time (an exact sign test, p = 0.29). The loop's second baseline run in step 3 solved 12, 15 points below mini-SWE-agent (4 tasks to 1, p = 0.375). So I can't tell from these runs whether the real gap is below or above 10 points, or even that mini-SWE-agent is better on these tasks. Telling a 10-point gap apart would take many more tasks or several runs of each agent.

One mini-SWE-agent trial (`caffe-cifar-10`) ended with Harbor's `NonZeroAgentExitCodeError`, exit code 137, which means the process was killed; Harbor still recorded its cost. One loop trial, on the same task, ended because a command ran past 120 seconds (step 4).

The result file has a field `"paid_runs": "not run yet"`. It is wrong: `step2.py` set it before the paid runs and never removed it. The code no longer writes it.

Check: `-l 20` caps the run at 20 tasks. Use the same 20 tasks and the same model for both agents so the gap is the loop, not the sample.

#### Step 3 · Add the ingredients one at a time

Status: ran on 31 December 2026 with `claude-haiku-5-5`, 6 runs of the same 20 tasks (120 trials), $2.72 by Harbor's record, $2.98 for all trials. Needs: laptop with Docker, an API key, and step 2's `tasks20.json`. Run: `./run.sh step3 --yes`

The variants are in `harbor_agent.VARIANTS`: a baseline rerun, a done check, a progress file, an evaluator, compaction and guardrails. Each variant is the baseline plus one ingredient, not the variant before it plus one more, so each run measures one ingredient alone. The ingredients are in `solution/ingredients.py`. The progress file is told to the agent in its system prompt, and its history is committed to a git directory outside the work tree (`/tmp/agent-git`), so a task's own repository is not touched. The done check is `pytest`, `unittest` or `make test`; an edit after a passing check makes the agent run it again before it can finish. The evaluator is a second call to the same model that must answer APPROVE before the agent may stop. Compaction summarises the middle of the history once a prompt reaches 70% of a 128,000-token window. The guardrails are a denylist of destructive commands and a $2 cap per task.

The table is in step 4. What each ingredient did in its run, from the loop's logs (`log_events` in `results/step4_audit.json`):

- Done check: it refused the agent's attempt to finish 18 times over the 20 tasks, each time because no passing test run (`pytest`, `unittest` or `make test`) had come after the agent's last change to files.
- Progress file: the loop's log does not record these writes, so the audit has nothing to count. I have not checked that the commit after each step worked in every task's container; it needs git there.
- Evaluator: it was called 129 times and approved 2 of them. 16 of the 20 trials ran until the 400,000-token budget, and only 2 ended because the agent finished. The evaluator still scored 14 solved tasks, because Harbor's tests check the files the agent left, not whether it stopped on its own.
- Compaction: it never ran. The largest prompt of any call in that run was 48,241 tokens, below the 89,600 at which compaction starts. Most likely the 400,000-token budget, counted over all calls of a task, ends a trial before one prompt grows that large. As configured, this run was the baseline again.
- Guardrails: the denylist blocked no command, and the whole run cost $0.37, so no task came near the $2 cap. This run was also the baseline again.

Check: Rerun the baseline once before adding anything, so you know how much the score moves with no change at all.

#### Step 4 · Build the ablation table

Status: ran on 31 December 2026 (free), on the jobs of steps 2 and 3; the audit (`--audit`) ran the same day. Needs: the job folders of steps 2 and 3. Run: `./run.sh step4`, `./run.sh step4 --audit`

`./run.sh step4` builds the table of pass rate, cost per solved task (total cost divided by tasks solved, not attempted), tokens and seconds per task, and names the ingredient with the largest pass-rate gain per extra dollar over the baseline's first run (step 2's loop run). It prints the baseline's second run next to the table, so you can see how much the score moves with nothing changed. If several variants cost no more than the baseline and gain anything, their score is infinite and the first one listed wins, so read the table, not only the name. `--audit` reads every job folder again and writes `results/step4_audit.json`: errors by type and task, cost and tokens for all trials from the loop's logs, what each ingredient did (above), and each run's solved tasks compared task by task with both baseline runs.

Result (`results/step4_table.json` for the recorded columns, `results/step4_audit.json` for the rest). "Gained / lost" counts the tasks a run solved that the baseline's first run did not, and the other way round, and p is the exact sign test on those two counts:

| Variant | Solved | Pass rate | Cost per solved, recorded | Cost per solved, all trials | Tokens per task, recorded | Tokens per task, all trials | Seconds per task | Gained / lost vs first baseline | p |
|---|---|---|---|---|---|---|---|---|---|
| baseline, first run (step 2) | 11 | 55% | $0.0409 | $0.0412 | 137,496 | 138,605 | 158 | | |
| baseline, second run | 12 | 60% | $0.0260 | $0.0287 | 106,090 | 118,050 | 113 | 3 / 2 | 1.0 |
| done check | 14 | 70% | $0.0258 | $0.0330 | 120,883 | 164,168 | 157 | 3 / 0 | 0.25 |
| progress file | 12 | 60% | $0.0336 | $0.0365 | 127,606 | 141,007 | 135 | 1 / 0 | 1.0 |
| evaluator | 14 | 70% | $0.0668 | $0.0708 | 337,802 | 360,732 | 249 | 4 / 1 | 0.375 |
| compaction (never ran) | 11 | 55% | $0.0311 | $0.0339 | 115,099 | 126,701 | 116 | 3 / 3 | 1.0 |
| guardrails (never acted) | 14 | 70% | $0.0260 | $0.0262 | 124,494 | 125,074 | 108 | 3 / 0 | 0.25 |

Against the second baseline run instead, the counts are: done check 3 / 1 (p = 0.625), progress file 2 / 2, evaluator 3 / 1 (p = 0.625), compaction 3 / 4, guardrails 4 / 2 (p = 0.69).

The step names `done_check` as the ingredient that bought the most per dollar. That name does not mean much. By Harbor's record the done check, the progress file and the guardrails all cost less per task than the first baseline run and solved more, so all three score "infinite", and the done check wins only because it is listed first. Counting all trials, the done check cost $0.0005 more per task than the first baseline run, while the progress file cost $0.0007 less and the guardrails $0.0043 less, so the same rule would name the progress file (one task more) and score the guardrails, which did nothing, as infinite too. Against the second baseline run, which happened to be the cheapest run of all, every variant costs more.

What the noise allows me to conclude with 20 tasks:

- Two runs of the same code differ by several tasks. The two baseline runs solved 11 and 12 tasks, but 5 of the 20 tasks changed between them. With compaction and guardrails, which did not act, four runs of the same loop solved 11, 12, 11 and 14 tasks: a spread of 3 tasks, 15 points, with no change at all.
- Cost moves too. The two baseline runs cost $0.45 and $0.34 for the same 20 tasks, counting all trials.
- No variant beats both baseline runs by more than that spread. The done check and the evaluator solved 14, 2 to 3 tasks more than the baselines, and the best sign test against either baseline gives p = 0.25. The guardrails run solved 14 as well while running the same loop as the baseline, which shows that a 14 can come from noise alone.
- 7 tasks were solved by all 7 loop runs and 3 by none (`loop_runs_that_solved_each_task` in the audit), so every difference in the table comes from the other 10 tasks.
- The one difference I trust is cost: the evaluator run cost two to three times as much per task as either baseline run, in dollars and in tokens, because the evaluator rejected almost every attempt to finish. That is one run, but the difference is far larger than the one between the two baseline runs.

So this table does not name a most cost-effective ingredient. To do that I would need more tasks, several runs of each variant (lab 12 measures this kind of noise band), and compaction and guardrails set so that they act on these tasks.

Commands that ran past their time limit. When a command in a trial runs longer than its time limit, Harbor 0.31.0's Docker environment raises `RuntimeError("Command timed out after 120 seconds")` ([`docker.py`, line 924](https://github.com/laude-institute/harbor/blob/v0.31.0/src/harbor/environments/docker/docker.py#L924)). The loop's `HarborShell` in `solution/harbor_agent.py` did not catch it in these runs, so the error ended the agent's part of the trial. The loop's own `DockerShell` returns such a command to the model with exit code 124 instead. In the 7 loop runs of steps 2 and 3, 15 of the 140 trials ended this way: `caffe-cifar-10` in all 7 runs, `mailman` in 5, and `distribution-search`, `sanitize-git-repo` and `sqlite-with-gcov` once each (`command_timeouts` in the audit). Harbor's tests still ran after the error, so 4 of the 15 trials count as solved (`mailman` twice, `sanitize-git-repo`, `sqlite-with-gcov`) and 11 count as unsolved. Those 15 are also all the trials for which Harbor recorded no tokens and no cost, because the agent never handed over its totals; the "all trials" columns add them from the loop's `trajectory.jsonl`, which logs every model reply with its tokens and cost. The log is complete: in every loop job its total cost equals Harbor's record plus those trials (`cost_usd_from_agent_logs` equals `cost_usd_all_trials`), and a fit of the logged costs gives exactly $0.10 and $0.50 per million tokens (`implied_prices_of_loop_replies`). mini-SWE-agent had no such trial. `HarborShell` now returns the time-out to the model as exit code 124, as lab 11's does; every Tier 0 result here predates that fix, and I have not rerun them.

Check: Divide by solved tasks, not attempted ones, when you compare cost.

#### Step 5 · Turn it into a research agent

Status: ran on 31 December 2026 with `claude-haiku-5-5` on 15 questions written by a language model, $0.07 for the answers by the run's own record; the judge's calls were not recorded. This is the second run; the first is described at the end of this section. The rerun ran on code that was not committed yet (its result file names the commit with `-dirty`): the committed code plus the User-Agent and price fixes described in this section, which are committed now. Its User-Agent was `flab-research/1`, without the contact URL the code now adds. The blind grading (`--blind`, `--compare`, free) was done the same day by a language model. Needs: laptop and an API key. Run: `./run.sh step5 --yes`, then `./run.sh step5 --blind` and `./run.sh step5 --compare`

The step needs 15 questions with answers you know, in `questions.json` (the format is in `questions.example.json`; `questions.json` itself is ignored by git, because a reader's questions may name their field). The brief asks for questions from your own field. I delegated this, and a language model wrote 15 public-knowledge questions about computing history with short reference answers, for example who created Python and when its first release came out. They are not from my field and not checked by me; the questions and references are in `results/step5_research.json`.

`--yes` answers each question with a single agent and with a lead agent that splits the question into three sub-questions, runs three sub-agents on them in parallel and merges their findings. Each agent has two tools, `web_search` (Wikipedia's search API) and `fetch_page`, and at most 12 steps. A citation check then compares the URLs each answer cites with the pages its agents fetched, and a judge grades both answers together from 1 to 5 on accuracy, citations, completeness and source quality, shown as A and B in a seeded random order, without saying which system wrote which. The judge is the same model that wrote the answers, which may favour its own style, and the result file says so. `--blind` writes the answers again as X and Y in a second random order (`results/step5_blind_answers.json`) with the labels in a separate file (`results/step5_blind_key.json`). It now draws the seed of that order when it runs and keeps it only in the key file. The version that made the committed blind files used a fixed seed in the code (`random.Random(1)`), so anyone with the code could rebuild the key, and the separate file hid nothing from them. Someone grades the first file before opening the second and writes the grades to `results/step5_blind_grades.json`; `--compare` then puts those grades next to the judge's and adds the citation check and the token counts (`results/step5_blind_compare.json`).

The blind grades are a language model's, not mine, given from the answer text and its own knowledge, without opening the cited pages. It says it wrote them before it opened the key, but nothing in the files can show that. The grading was not fully blind. The grader read none of this run's answers or judge grades first, but it saw the result file's per-system totals, among them that the multi-agent answers cite more URLs (39 against 22). That alone tells the systems apart: in 10 of the 11 questions where the two answers cite a different number of URLs, the one with more is the multi-agent's (`results/step5_blind_compare.json`). It had also graded the first run's answers to the same questions, two merged answers here give themselves away by their wording ("One of the findings contains an error"), and the seed in the code made the key reproducible (above). The grades file records what the grader had seen.

Mean grades from 1 to 5 (`results/step5_research.json` for the judge, `results/step5_blind_compare.json` for the rest):

| Grader | System | Accuracy | Citations | Completeness | Source quality |
|---|---|---|---|---|---|
| judge | single agent | 4.93 | 3.33 | 4.33 | 3.13 |
| judge | multi-agent | 5.00 | 3.40 | 4.27 | 3.07 |
| blind (a language model) | single agent | 4.93 | 4.00 | 5.00 | 3.00 |
| blind (a language model) | multi-agent | 4.93 | 4.07 | 5.00 | 3.20 |

Per question, by the sum of the four scores, the judge preferred the single agent's answer 8 times, the multi-agent's 5 times, and scored 2 as ties. The blind grades preferred the multi-agent twice, both times because it cited a primary source (the NeurIPS proceedings, ACM's page on LeCun), and tied the other 13. The two graders picked the same winner or tie on 4 of the 15 questions. Their grades for the same answer differed on average by 0.10 points on accuracy, 0.73 on citations, 0.70 on completeness and 0.33 on source quality. Both systems answered all 15 questions correctly or nearly so (both say the sources call Python's first release 0.9.1 rather than the reference's 0.9.0), and most cited only Wikipedia, so the grades cannot separate them.

| | Single agent | Multi-agent |
|---|---|---|
| answers whose every cited URL was fetched | 12 of 15 | 7 of 15 |
| cited URLs, and those not fetched | 22, 7 | 39, 13 |
| model calls | 53 | 168 |
| tokens in, out | 117,894, 10,928 | 333,390, 41,469 |
| mean tokens per question | 8,588 | 24,991 |
| cost, recorded | $0.0173 | $0.0541 |

The multi-agent version used about 2.9 times the tokens and 3.1 times the money for answers that both graders scored about the same, so I read this as no measurable difference in quality at three times the cost. With 15 easy questions that is all it can show; harder questions, where a single agent runs out of steps, might separate them.

The citation check flags more now than in the first run. Both systems cite Wikipedia pages they never fetched (20 URLs in all), most likely seen in search results, and the multi-agent version, which merges three sub-agents' sources, does it more: 8 of its 15 answers fail the check, against 3 of the single agent's.

Did the search work this time? The run kept no log of the agents' tool calls, so I can't count the searches that returned results against those that failed. The signs are that it worked: several answers say they relied on search-result snippets, 20 cited URLs are Wikipedia pages the agents did not fetch, most likely seen in search results (none in the first run), and no answer says its search failed. `research.py` now counts searches and fetches that worked or raised an error, and step 5 saves the counts with each answer, for the next run.

The first run, earlier the same day, is kept in `results/step5_first_attempt/`. In it the web search most likely failed on every call, because `search` sent [httpx's default User-Agent](https://github.com/encode/httpx/blob/0.29.0/httpx/_client.py) (`python-httpx/0.29.0`), which [Wikimedia's User-Agent policy](https://meta.wikimedia.org/wiki/User-Agent_policy) refuses: when I tried such a request after the run, Wikipedia's API answered HTTP 403 ("Please set a user-agent"). The run logged no tool results, so I can't show a 403 from the run itself. The agents could only fetch pages by URL, and no cost was recorded because `step5.py` gave the model no prices. Its `step5_research.json`, with the per-question judge grades and token counts, is lost: it was overwritten by the rerun, because the command meant to move it to that folder first did nothing. Only its blind answers, key, blind grades and comparison remain. That grading was less blind than the rerun's: before the blind file existed, its grader had seen the judge's mean grades and the first question's two answers with their labels; there, too, both graders scored the two systems about the same on the 14 questions both answered (the single agent returned one empty answer, having used all 12 steps), and the multi-agent version used 2.75 times the tokens.

One quirk remains: several first-run answers blamed the failed search on passing the argument as `command` instead of `query`. That comes from the loop, which writes every tool call back into the history with its argument named `command`, the bash tool's name. The search handler takes the value whatever its name, so it was not the cause, and I have not changed it.

Check: Grade blind: hide which system wrote each answer from the judge and from yourself.

### Tier 1 · One rented H100

Status: ran on 31 December 2026 on one spot H100 (`a3-highgpu-1g`, us-central1-a), in two sessions of the same machine, 7.95 machine-hours, $52.40 at $6.59 an hour (`results/gpu_runs.json`). The first session (commit 7c93891) ran steps 6 to 8, with two faults in step 6 described there, and its step 9 was killed by a SIGTERM whose sender I did not find. After fixes (commit a73a9a2) the second session reran the failed parts of step 6 and all of step 9; steps 7 and 8 only rewrote their result files from the saved state. Needs: Linux, one H100 80 GB, Docker, and room on disk for 31 GB of model weights, two Python environments, the Terminal-Bench images and autoresearch's data (the VM that `gpu/gcp.sh` makes has 200 GB). No step calls a paid API. The model, autoresearch's dataset and its attention kernels are public on Hugging Face (I checked with my token through the Hub API on 31 December 2026), so no token is needed.

#### Why one H100, and what I scaled

The model is the brief's example, Qwen3-Coder-30B-A3B-Instruct, in Qwen's own FP8 build: 31 GB of weights. On an A100 40 GB that leaves about 5 GB for the KV cache, about 50,000 tokens at 96 KiB a token, shared by up to 8 agents whose conversations grow with every step. The project has no A100 80 GB quota, and an L4 has 24 GB. Step 9 also wants an H100: autoresearch says it was tested on one, its `train.py` picks a Hopper-only attention kernel, and its five-minute budget is tuned for one. NOTES.md has the details.

My estimate of the GPU time, not a measurement:

| Part | GPU hours |
|---|---|
| `./run.sh setup`: Docker, the two environments, the 31 GB download | about 0.3 |
| Step 6: two Harbor jobs of 20 tasks, 8 at a time | about 2 to 2.5 |
| Step 7: the overnight run | 3 (the brief says 8) |
| Step 8: reads step 7's files | 0 |
| Step 9: install, data, the manual baseline, then the agent | about 3.3 (the brief says 8) |
| Total | about 9 to 10, so about $60 to $66 at $6.59 an hour on spot |

A preemption adds the time to restart.

#### How to run it

From my laptop, after committing, with `gpu/gcp.sh` (see `gpu/README.md`):

```bash
TERMINATION_ACTION=STOP MAX_RUN=14h gpu/gcp.sh create lab10 a3-highgpu-1g us-central1-a
gpu/gcp.sh setup lab10
gpu/gcp.sh run lab10 10-loops setup   # Docker, both environments, the model weights
gpu/gcp.sh log lab10 10-loops         # wait for "setup done" or "run ./run.sh setup again ..."
gpu/gcp.sh run lab10 10-loops setup   # only after the second message: a new ssh session
gpu/gcp.sh log lab10 10-loops         #   picks up the docker group; wait for "setup done"
gpu/gcp.sh run lab10 10-loops tier1   # steps 6, 7, 8 and 9, one after the other
gpu/gcp.sh log lab10 10-loops         # repeat until it prints "wrote results/step9_ratchet.json"
gpu/gcp.sh fetch lab10 10-loops
gpu/gcp.sh delete lab10
```

`TERMINATION_ACTION=STOP` makes a spot VM that Google takes back stop and keep its disk instead of deleting it. Then `gpu/gcp.sh start lab10` and `gpu/gcp.sh run lab10 10-loops tier1` again carry on: step 6 resumes an unfinished Harbor job with `harbor jobs resume` and skips a finished one, steps 7 and 9 continue from their state files with their clocks where they stopped, and a step that is already finished does not start vLLM again. `MAX_RUN=14h` gives the nine to ten hours some room before the VM stops itself.

On the machine itself the same commands are `./run.sh setup` (twice the first time), then `./run.sh tier1`, or one step at a time with `./run.sh step6` to `./run.sh step9`. `./run.sh tier1 --hours 8` gives steps 7 and 9 the brief's full night.

`./run.sh setup` installs Docker because Harbor (step 6) and the overnight sandbox (step 7) need it, and I have not checked whether Google's GPU image has it. It installs Ubuntu's `docker.io` and `docker-compose-v2` only if `docker` is missing. This is in `tier1/setup_vm.sh` rather than in `gpu/gcp.sh`, because only this lab needs it.

On a laptop, `./run.sh tier1 --smoke` (or `./run.sh step7 --smoke` and so on) runs the same code with a scripted server and no GPU, Docker or Harbor, and writes to `outputs/smoke/`.

#### Step 6 · Run on your own model

Status: ran on 31 December 2026 on one H100; mini-SWE-agent's job and 2 of the loop's trials ran a second time after fixes, as described below. Needs: one H100 80 GB and Docker, after `./run.sh setup`. Run: `./run.sh step6` (`--loop-only` skips the mini-SWE-agent job and saves about an hour).

It starts vLLM with Qwen3-Coder-30B-A3B-Instruct-FP8 at a pinned revision, a 131,072-token context and tool calling (`solution/serve.py`, which lists each flag and the vLLM 0.36.0 file I checked it in). Then it runs step 2's two Harbor jobs on step 2's 20 tasks: this loop with the `baseline` variant, and mini-SWE-agent. The job folders go to `outputs/jobs/tier1-*`. The result, `results/step6_own_model.json`, has for each agent the pass rate, tokens and seconds per task (as in step 4's table), the GPU hours the job took, the GPU cost at an assumed $6.59 an hour, the cost per solved task, and the tasks it solved. If `results/step2_baseline.json` exists, it also has the gap in points between the API model and the open model.

What differs from step 2, on purpose: the model, the job names, 8 trials at a time instead of 4, and one agent kwarg for mini-SWE-agent, its context window (128,000 tokens). mini-SWE-agent 3.1.0 asks LiteLLM for the context window and stops with "Please set `model.context_window`" when LiteLLM does not know the model, which is the case for a local vLLM name; that made all 20 trials of the first mini-SWE-agent job fail. The token prices are 0, because this model costs GPU time, not tokens. mini-SWE-agent runs inside each task's container, where `localhost` is the container itself, so it gets the host's address on Docker's bridge (usually `172.17.0.1`) instead; for that, vLLM listens on all interfaces, with a random API key.

Check: Point the loop's base URL at `http://localhost:8000/v1` and keep everything else identical to the Tier 0 run. Two tests check this: the loop's base URL, and that step 6's Harbor commands are step 2's with only the model, the job name and the number of parallel trials changed.

Harbor 0.31.0 raises a RuntimeError when a command outlives its time limit, which ended a trial instead of telling the model. `harbor_agent.py` now returns exit code 124 for it, as lab 11 does; this fixes Tier 0 too. A rerun of step 6 moves a job in which every trial failed to `outputs/jobs/failed/` and starts it again, and runs the loop's trials that ended with that RuntimeError once more (`harbor jobs resume -f RuntimeError`); the result records both.

What happened, from `results/step6_own_model.json` and, for the API model, `results/step2_baseline.json` (the same 20 tasks):

| Agent | Model | Solved (of 20) | Tokens per task | Seconds per task |
|---|---|---|---|---|
| this loop | claude-haiku-5-5 (Tier 0) | 11 | 137,496 | 158 |
| this loop | Qwen3-Coder-30B-A3B FP8 (vLLM) | 4 | 114,219 | 72 |
| mini-SWE-agent | claude-haiku-5-5 (Tier 0) | 15 | 409,845 | 145 |
| mini-SWE-agent | Qwen3-Coder-30B-A3B FP8 (vLLM) | 2 | 259,673 | 75 |

- The open model costs the loop 35 points (55% to 20%) and mini-SWE-agent 65 points (75% to 10%). The step's own `compared_with_tier0` field says "no results/step2_baseline.json yet", because the GPU machine had the code from before Tier 0's results were committed; I took these two gaps from the two files.
- With the open model the loop solved more than mini-SWE-agent, the reverse of Tier 0. Tier 0 showed how wide the noise is on 20 tasks (two runs of the unchanged loop disagreed on 5 tasks), so 4 against 2 says nothing about which agent is better here. The loop solved constraints-scheduling, hf-model-inference, pypi-server and sqlite-with-gcov; mini-SWE-agent solved hf-model-inference and log-summary-date-ranges.
- GPU time: 0.65 hours for the loop's job, which includes the rerun of its 2 timed-out trials, and 0.27 hours for mini-SWE-agent's second job, so $4.28 and $1.78 at the assumed $6.59 an hour, or $1.07 and $0.89 per solved task. The trials shared one GPU, 8 at a time, so these are the jobs' wall-clock hours, not GPU work per task.
- What failed. In the first session all 20 mini-SWE-agent trials stopped at once with "Please set `model.context_window`" (0.09 GPU-hours, recorded in `gpu_hours_of_failed_runs`), and 2 of the loop's trials ended on Harbor's command time-out error. Both are fixed as described above; the failed mini-SWE-agent job is kept in `outputs/jobs/failed/` on the machine, not committed. One loop trial of the final job ended on a `VerifierTimeoutError` (the task's tests took too long) and counts as unsolved.

Not done: the comparison is on one run of each, so it carries the noise described above. The Tier 0 numbers come from my Mac with 4 trials at a time and predate the time-out fix; these come from the GPU machine with 8 at a time.

#### Step 7 · Run overnight

Status: ran on 31 December 2026 on one H100, for the planned 3 hours, in the first session of the machine (commit 7c93891). Needs: one H100 80 GB and Docker, after `./run.sh setup`. Run: `./run.sh step7` (3 hours) or `./run.sh step7 --hours 8`.

The spec is `overnight/SPEC.md`: notesync, a command-line tool in plain Python that turns a folder of Markdown notes into a static HTML site (front matter, a Markdown subset, wiki links with backlinks, an index, tag pages, assets) and keeps the site in sync when notes change. Its 50 acceptance tests are in `overnight/tests/test_acceptance.py`; they run the tool as a user would. `overnight/reference/` is my own implementation, written only to show that all 50 tests can pass. A CPU test runs the tests against it (all 50 pass) and against an empty folder (none pass).

The harness is `solution/overnight.py`. The first session, the initializer, writes no features: it writes `features.json`, `init.sh`, `PROGRESS.md`, a skeleton package and a first commit. Every later session, a worker, starts with an empty context and has up to 40 steps (model replies), reads those notes and the git log, makes one feature or a small group pass, commits and updates the notes. The agent's commands run in a Docker container that sees only its workspace and a read-only copy of the tests, and has no network. After every session the harness, not the agent, runs the 50 tests in a separate container, from the copy in this repo, and adds a point to the curve. It tests the workspace as the session left it, committed or not; each point's `commit` field is HEAD at that moment. It stops when the time is up or all 50 pass. The results are `results/step7_overnight.json` (each session, the curve with the names of the passing tests at each point, and the hashes of the spec and the tests) and `results/step7_sessions.jsonl.gz` (every session's log).

Check: Commit the spec and the 50 tests before the run starts, and don't edit them during it, or the curve measures your edits. `overnight/MANIFEST.sha256` holds the hashes of both files, and a CPU test checks that they match it. The step refuses to start if they don't, or if `overnight/` has uncommitted changes in a git checkout (on the GPU machine the code is an export of one commit, so it is committed by construction). A resumed run refuses to go on if they changed, and the result records whether they were unchanged at the end. The agent cannot change the copy that is measured: it only sees a read-only one.

Each session's model calls share a token budget (`loop.Config.max_tokens`, 400,000 input plus output tokens summed over the calls, the same as Tier 0). `--session-tokens N` changes it, and `--tag NAME` keeps a second run beside the first (`outputs/overnight-NAME/`, `results/step7_*-NAME.*`; step 8 takes the same `--tag`).

What happened, from `results/step7_overnight.json`:

- The run took 3.23 hours by its own clock, with 192 sessions: the initializer and 191 workers. The last session started before the 3-hour mark, and the measurement after it took 18 minutes, because the agent's code of that moment made many tests hang until their own 60-second limits.
- Tests passing went from 0 to 12 within the first 0.04 hours, reached 23 of 50 at its best (after session 143, at 2.27 hours) and ended at 10. 37 of the 50 tests passed at some point. 29 of the 192 measurements found 0 passing: a session had left the package unable to run at all, and a later one repaired it.
- 158 of the 192 sessions stopped because they used up the 400,000-token budget; 34 ended on their own; sessions took 31 steps on average and none reached the 40-step limit. The budget counts the input tokens of every call, and each call resends the whole conversation, so a session of about 30 steps with a growing history reaches it. That limit, taken over from Tier 0 where it capped API cost, cut most sessions in the middle of a change. In all, the run used 74.1 million input and 1.1 million output tokens.
- The spec and the tests were unchanged at the end (their hashes match `MANIFEST.sha256`). The result file was rewritten from the saved state by the second session, so its `committed` field and `git_commit` name commit a73a9a2; the run itself used commit 7c93891.

Not done: the brief's eight hours; this ran three. I did not try a larger token budget (`--session-tokens`), which is the first thing I would change. The 50 tests are mine and were written together with the reference, so they check my reading of my own spec.

#### Step 8 · Keep a failure log

Status: ran on 31 December 2026 on step 7's results (the second session rewrote its files from the same data), and again on my Mac later the same evening (1 January 2027 in UTC, as the result file records it) to add the commit audit below; the stalls and modes did not change, and the fix texts for two modes are the corrected ones. Needs: step 7's results, no GPU (it runs as part of `./run.sh tier1`, and also on a laptop after `gpu/gcp.sh fetch`). Run: `./run.sh step8`.

It plots tests passing against hours, with the stalls shaded (`results/step8_curve.png`), and writes `results/step8_failures.json`. A stall is a run of consecutive worker sessions after which the best count so far did not rise. Each session in a stall gets signals from its log (the share of commands that failed, the longest run of one command, how it stopped, whether it wrote code or touched the tests, which tests stopped passing) and a mode from those signals; the stall takes its sessions' most common mode. The six modes and the one-line fix I would add to the loop for each (`solution/failures.py`):

| Mode | What it looks like | The fix I would add |
|---|---|---|
| regression | Tests that passed before the session fail after it (committed or not: the harness measures the working tree). | At the end of each session, commit the changes if the tests pass as well as before, else reset them. |
| tool_error | Half or more of the session's commands failed. | Start every tool result with the working directory and the exit code, in one line. |
| loop | The same command ran three times in a row, or five times in the session. | When a command repeats three times in a row, reply with "repeated command" instead. |
| budget | The session ran out of steps, tokens or time, or the model call failed, mid-change. | Warn the agent before its step or token budget runs out, so it commits or undoes. |
| early_stop | The agent changed code and said it was done, but no new test passes. | Refuse to end a session until a test that failed at its start passes (step 3's check). |
| off_task | The agent stopped without changing the code, or tried to change the tests. | Put the names of the failing tests in each session's first message. |

The brief asks for the six failure modes from the chapter's summary, which the brief does not list, so these six are mine (see NOTES.md).

What it found, from `results/step8_failures.json` and `results/step8_curve.png`:

- 6 stalls covering 2.78 of the 3.23 hours. Because a stall ends only when the best count so far rises, the curve's long plateaus make long stalls: one ran from 0.77 to 2.26 hours over 82 sessions. By their most common session mode, 4 stalls are budget, 1 is regression and 1 is early_stop.
- The 183 sessions inside stalls: budget 98, regression 59, early_stop 19, off_task 4, loop 3, tool_error 0.
- Almost nothing was committed, and the curve measured the working tree (`commit_audit` in the file, computed from `results/step7_sessions.jsonl.gz` and `results/step7_overnight.json`). Only 15 of the 192 sessions moved HEAD (the initializer and 14 workers), and the logs hold 16 `git commit` commands in all. 56 of the 59 regression sessions made no commit, and 52 of those 56 ended on the token budget. All 29 measurements at 0 passing came with HEAD unchanged from the point before. One commit, 6bd03e6, was measured at 0 and at 23 in different points; 7747df9 at 0 and at 21. So the regressions are half-finished edits left by sessions that ran out of tokens and inherited by the next session, not bad commits.
- The fixes I would add first follow from that: at the end of each session the harness commits the changes if the tests pass as well as before and resets them otherwise, or the agent is warned before its step or token budget runs out so that it commits or undoes its edit; and raise or drop the summed token budget (the budget mode is mostly that limit, see step 7). Refusing a commit that lowers the count would not have caught these, because they were never committed.

The modes come from the rules in `failures.classify`, not from reading the logs. I have not read the 183 sessions' logs (`results/step7_sessions.jsonl.gz`), so the labels are a first sort, not a checked failure log. A few commands in those logs use `/home/user`, a home folder the model made up inside its container; it is not a real path.

#### Step 9 · Run a ratchet loop

Status: ran on 31 December 2026 on one H100 for the planned 3 hours of agent sessions, in the second session of the machine. The first session's step 9 prepared the data and ran the manual baseline, then was killed by a SIGTERM during its agent sessions; the fixes described above (commands in their own session, kill commands refused) went in before the second try, but I did not find what sent the signal. Needs: one H100 80 GB, after `./run.sh setup`. Run: `./run.sh step9` (3 hours of experiments) or `./run.sh step9 --hours 8`.

In order, it checks for an NVIDIA GPU with `nvidia-smi` and uses only the first one; clones autoresearch at commit `228791f` and runs `uv sync` and `uv run prepare.py` once; runs `uv run train.py` by hand for the baseline, and stops if that prints no val_bpb; makes the branch `autoresearch/flab` and a `results.tsv` holding that baseline; then starts vLLM with sleep mode and gives this lab's loop autoresearch's `program.md`, with a short preface (the setup is done, nobody will answer questions), in sessions of up to 40 steps (model replies) until the time is up. Each new session sees the current `results.tsv` and git log.

The model and the training share one GPU. When a command runs `train.py`, the shell puts vLLM to sleep (its weights go to CPU memory and its KV cache is freed) and wakes it when training ends; the agent is waiting for that command's output anyway. The shell also records each training run itself: the commit, whether `train.py` had uncommitted changes, and val_bpb. The agent runs on the GPU machine, not in a container, because it needs the GPU, so the loop's denylist is on. Each of its commands starts in a session of its own, and the shell refuses `kill`, `pkill` and `killall`: `pkill python` or `pkill -f "uv run"` would match the harness itself. The agent doesn't need them, because the shell kills a training run, and everything it started, when it outlives its 11-minute limit. If a session is cut off anyway, a rerun keeps its log as `NNN-interrupted-*.jsonl` and starts the session again.

The result, `results/step9_ratchet.json`, lists every training run with a status (kept, reverted, crash, uncommitted or baseline). Kept and reverted come from the branch's history at the end, not from the agent's `results.tsv`, which is recorded next to them. Each kept change has its diff and a label: hyperparameter if every changed line sets a module-level constant such as `MATRIX_LR = 0.04`, structural if any other line changed. It also has the manual baseline's val_bpb and the best kept one.

Check: Autoresearch needs a single NVIDIA GPU and `uv`; its README says to run `uv run prepare.py` once, then `uv run train.py` for a manual baseline before you start the agent. Tests check that the baseline runs before any agent and must print val_bpb, that the step stops without `nvidia-smi`, and that vLLM sleeps while training runs and wakes after it.

What happened, from `results/step9_ratchet.json`:

- The manual baseline reached val_bpb 0.995692 in 300 seconds of training, with 45,060 MB of peak GPU memory (`program.md`'s example run on an H100 shows 0.997900 and the same memory).
- vLLM's sleep mode worked with this model: the served model and the training runs shared the GPU (a training run used up to 68,083 MB of peak memory), over 11 sessions and 3.04 hours in the second try (8 sessions ended at 40 steps, 2 on the token budget, 1 at the deadline). Each training run took 328 to 368 seconds.
- There were at least 28 training runs. The file lists 27, because the code that ran kept one record per commit (3017cf7 was trained twice; only its later run is listed), and it counts them as 17 kept (their commit is still in the branch's history at the end), 8 reverted, 1 uncommitted and 1 baseline. The baseline run, the agent's rerun of the unchanged code at 346 seconds on the clock, comes from the killed first try: step 9 saves its clock only at the end of a session, so the second try's clock started again from zero and its runs were appended to the same record (efb68ab at 376 seconds can't follow a 330-second run that ended at 346). The code now lists every run and tags each with the try it came from.
- The agent did not follow `program.md`'s "git reset back" when a run was not better. Kept here means still in the branch's history, and the agent often undid a change with a new commit instead of a reset: 5a130c3, titled "switch MLP activation from relu^2 to gelu", removes GELU and restores `ASPECT_RATIO` 64, and fb48850 and cbde07c are both titled "baseline". So the kept counts and `kept_kinds` include undo commits. 12 of the 17 kept commits scored worse than the manual baseline: 5 within or at the edge of the noise band below (0.995736, 0.995825, 0.995843, 0.995851, 0.995912) and 7 clearly worse (1.001243 to 1.031169, all size or activation changes). The last commit it trained, cbde07c (`ASPECT_RATIO` 48, 33.0 million parameters), scored 1.01162, against the 0.995692 it started from. Its own `results.tsv` has 27 rows: 12 keep, 10 discard, 2 repeated header lines and 3 rows it wrote in the wrong format.
- No change beat the noise. 13 runs had the baseline's model size (the same 45,060.2 MB of peak memory) and scored from 0.995463 to 0.995851. The best kept run, 0.995463, is the lowest of those 13, and `improvement` (0.000229) is smaller than that spread of 0.000388.
- Structural or hyperparameter? The step's rule labels 9 kept changes structural, 6 hyperparameter and 2 none. Reading the diffs, most of the structural ones change the defaults of the `GPTConfig` class (`n_layer`, `n_head`), which do nothing, because `build_model_config` sets every one of those fields from `DEPTH` and `ASPECT_RATIO`; the two "none" changes left `train.py` as it was. The changes that did change the model were sizes (`DEPTH` 6 and 10, `ASPECT_RATIO` 48 and 32; all worse except 7abbf25, `DEPTH` 10 with `ASPECT_RATIO` 48 at 0.995912, at the edge of the noise band) and one swap of the MLP activation from squared ReLU to GELU (worse). So the agent's real attempts were hyperparameter tweaks, one small structural change, and none of them won. This reading is mine; the labels in the file are the rule's.

Not done: the brief's eight hours; this ran three. The structural rule is wrong for edits that don't reach the model, as above, so the file's labels need the reading next to them. autoresearch downloads its data from the main branch of `karpathy/climbmix-400b-shuffle` (the run recorded revision 915333b) and its attention kernel without a revision, which the step does not record. I did not find what killed the first try.

### Tier 2 · Stretch

#### Step 10 · Scale out

Status: not run yet. Needs: not stated. Run: `./run.sh step10`

#### Step 11 · Close the loop with training

Status: not run yet. Needs: not stated. Run: `./run.sh step11`

## Lab checks

The course's success criteria for the whole lab.

- [ ] A loop under 200 lines that scores within 10 points of mini-SWE-agent on the same model and tasks. Not met. The `Agent` class is 147 lines (the file, with the shells and the client, is 340). It solved 11 of 20 tasks to mini-SWE-agent's 15, a gap of 20 points (step 2); its second run solved 12, 15 points behind. With 20 tasks I can't tell whether the real gap is below or above 10 points.
- [ ] An ablation table that names the most cost-effective autonomy ingredient, with numbers. Partly: the table is there with numbers (step 4), and the code names the done check, but no ingredient beat the noise, two of them never acted, and the name changes with the baseline run and the cost record used. So it names no ingredient I would trust.
- [x] A single-versus-multi-agent research comparison with quality scores and token counts. Step 5: the multi-agent version used about 2.9 times the tokens and 3.1 times the money, and the judge and a blind grading scored the two about the same. Its limits: the questions came from a language model, not my field, and are easy; the blind grading was done by a language model, not by me; and the run did not log how many searches worked.
- [x] An overnight log with a tests-passing curve and a classified list of failures and fixes. Partly: steps 7 and 8, for 3 hours instead of a night, with the curve and every stall sorted into one of six modes with a fix. The modes are mine, not the chapter's, and the sorting is a rule I have not checked against the logs.

## Tests

`./run.sh test` runs the 92 tests in `tests/` that are marked `cpu`, the same ones CI runs. They use scripted models and a `RecordingShell` that records commands without running them, so the guardrail tests never execute a dangerous command. They cover the loop's stop conditions, the budgets, the done check, the log, compaction, the denylist, the ablation maths, the sign test, the research agent's citation check, its count of searches and fetches, and that an HTTP error counts as a failed search or fetch. `tests/test_results.py` checks the committed result files: that they hold no home folder, user name or machine name, that both agents in step 2 ran the same 20 tasks, that cost is divided by solved tasks, that the audit agrees with the table and prices the logged replies at $0.10 and $0.50, that the blind answers file names no system, that the comparison reproduces the judge's means, that the step 5 rerun recorded the cost of every answer at those prices, and that the first attempt's blind files are complete.

The 32 tests in `tests/test_tier1.py` run Tier 1 on a CPU with a scripted server (`solution/fakeserver.py`) in place of vLLM: the four smoke runs end to end, and each check listed under the Tier 1 steps. They show that the harness code works. They say nothing about how the real model does, and they don't exercise vLLM, Docker or Harbor. `tests/test_results.py` also checks the committed Tier 1 result files: step 6 ran step 2's 20 tasks against the local server, step 7's spec and tests match their committed hashes, step 9's counts add up, and no result file, the gzipped session logs included, names a home folder, user name or machine.

## Results

Each JSON file records the date, hardware, OS, Python version and package versions.

- `results/step1_run.json` and `results/step1_log.jsonl`: the scripted step 1 run and its log.
- `results/step1_live.json` and `results/step1_live_log.jsonl`: step 1 with `claude-haiku-5-5`, and its log.
- `results/step2_baseline.json`: the 20 tasks, the model id, and the loop's and mini-SWE-agent's pass rate, cost, tokens and time (its `paid_runs` field is wrong, see step 2).
- `results/step3_variants.json`: the second baseline run and the five ingredients, one row each.
- `results/step4_table.json`: the ablation table, the second baseline run and the name the step picked.
- `results/step4_audit.json`: every job of steps 2 and 3 read back: errors by type and task, the trials that ended on a command time-out, cost and tokens as recorded and for all trials, what each ingredient did, wall time, each run compared task by task with both baseline runs, how many loop runs solved each task, and the prices the logged replies were charged at.
- `results/step5_research.json`: the rerun of step 5: questions, references, both systems' answers, citation checks, tokens and cost, and the judge's grades with the position each system had.
- `results/step5_blind_answers.json` and `results/step5_blind_key.json`: the rerun's answers as X and Y, and which system each label stands for.
- `results/step5_blind_grades.json`: the blind grades of the rerun, by a language model, with a note on what it had seen before grading.
- `results/step5_blind_compare.json`: the blind grades next to the judge's, the citation check, and tokens and cost per system.
- `results/step5_first_attempt/`: the same four blind files for the first run of step 5, whose search failed. Its `step5_research.json` was overwritten by the rerun and is not kept.
- `results/step6_own_model.json`: Tier 1's baseline on the open model: both agents' pass rate, tokens, time, GPU hours and cost, solved tasks and trial exceptions.
- `results/step7_overnight.json` and `results/step7_sessions.jsonl.gz`: the overnight run's sessions and curve, and every session's log.
- `results/step8_failures.json` and `results/step8_curve.png`: the stalls with their modes and fixes, and the curve.
- `results/step9_ratchet.json`: the ratchet's training runs with their status, the kept diffs, the manual baseline and the agent's own `results.tsv` counts.
- `results/gpu_runs.json`: the GPU machine's hours and cost, written by hand.

The Harbor job folders, with every trial's `trajectory.jsonl`, are in `outputs/jobs/`, which git ignores.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 21
- vLLM: https://github.com/vllm-project/vllm
- Harbor: https://github.com/laude-institute/harbor
- Terminal-Bench 2.0: https://github.com/laude-institute/terminal-bench
- mini-SWE-agent: https://github.com/SWE-agent/mini-swe-agent
- Qwen3-Coder-30B-A3B: https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct
- autoresearch: https://github.com/karpathy/autoresearch (step 9 uses commit [228791f](https://github.com/karpathy/autoresearch/tree/228791fb499afffb54b46200aca536f79142f117))
- Qwen3-Coder-30B-A3B-Instruct-FP8, the build step 6 serves: https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8
