# Lab 11 · Tune a harness, then prove the gains are real

Course chapter 23, "Context engineering: what the model sees", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `harness`.

This lab measures the noise floor of an agent benchmark first, then applies context and tool changes to the agent from lab 10 one at a time and keeps only those that beat the noise. An agent then searches for a better harness, and a sealed split of tasks decides which gains were real.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Steps 1 to 9 have run. Step 1 ran on 27 December 2026 on my M1 Pro. Steps 2 to 8 ran from 30 December 2026 to 1 January 2027 on my newer Mac (M5 Pro, 48 GB), with `claude-haiku-5-5` through the API at $0.10 per million input tokens and $0.50 per million output tokens (the prices I gave the harness), Harbor 0.31.0, and the Terminal-Bench 2 tasks in Docker. Step 4 also ran two rungs with `gpt-4o-mini`. The runs cost $18.23 by Harbor's record and $19.28 once the trials Harbor recorded nothing for are added from the agent's own logs, plus $0.59 for two rungs I threw away (see "Cost" below). Step 9 ran on 1 January 2027 on one rented H100 with lab 10's open model, Qwen3-Coder-30B-A3B-Instruct FP8 on vLLM 0.36.0: 4.17 machine-hours, $27.49. Dates in this README are my local dates; the result files record UTC, which for runs late in the evening is the next day.

**No change beat the noise band.** The band is 17.2 points on 30 dev tasks, so a change had to solve at least 6 more tasks than the rung below it to count. No rung of step 4 did, and no version of the search in step 7 beat any other by that much. On the sealed split, the best hand-tuned rung solved 19 of 30 tasks and the best searched version 16, a drop of 16.7 points from its dev score, just inside the band; both solved all 10 private tasks in every run. With the open model in step 9, the same searched harness solved 2 to 6 of 30 dev tasks, and neither any single feature nor the whole harness moved that by more than the open model's band, so every feature is on the list to delete. What this means is in "What the results show" below.

Not done: Tier 2 (steps 10 and 11) needs a GPU and is not written; it waits in [gpu/BACKLOG.md](../../gpu/BACKLOG.md).

The lab depends on lab 10 (the loop is copied here and extended in `solution/loop.py`, `context.py` and `tools.py`) and on lab 12 (its stats code, and its 20 private tasks, of which step 1 copies 10 into `tasks/`).

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop with Docker and $30 to $80 of API credit. | $30–80 in API calls, about 14 hours |
| Tier 1 | $50 to $150 more of API credit for the automated search. | $50–150 in API calls |
| Tier 2 | One GPU. | one GPU |

Tiers 0 and 1 run on a laptop and need only API credit (Docker for the tasks), except step 9, which needs a GPU for the open model. Tier 2 needs a GPU. The estimates are the course's, not measurements of mine. My runs of steps 2 to 8 cost far less than the course's estimate (see "Cost"), mainly because I used a cheap model. Step 9 needs one H100 80 GB with Docker; it took 4.17 machine-hours, $27.49.

## Setup

Step 1 ran on my M1 Pro and steps 2 to 8 on my M5 Pro, both with macOS. Most Terminal-Bench 2 images are built for x86, so on an Apple silicon Mac Docker runs them under Rosetta. I have not tried Linux.

```bash
cd labs/11-harness
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: harbor 0.31.0, openai 3.76.1, litellm 1.115.0. Each lab also installs `flab`, the shared helpers in `common/`.

Step 9 runs on a rented GPU machine: it serves the open model from its own environment, `tier1/` (torch 2.14.0, vLLM 0.36.0, transformers 5.27.1, huggingface-hub 2.9.0, lab 10's pins; Linux only), which `./run.sh step9` syncs with `uv sync --project tier1`, and runs Harbor from the lab's main environment. Tier 2 will also run on rented hardware; the course pins the Context Language Models code (facebookresearch on GitHub) for it. Its setup is not written yet.

The paid steps read four environment variables: `FLAB_API_MODEL` (the model, as `provider/model`), `FLAB_PRICE_IN` and `FLAB_PRICE_OUT` (dollars per million input and output tokens; the steps refuse to start without them, because the cost would read $0), and the provider's key, such as `OPENAI_API_KEY`. The agent's client speaks the OpenAI-compatible chat completions format, so it can also talk to your own vLLM server in step 9; set `OPENAI_BASE_URL` to point it at another endpoint. Never put a key in a file in this repo.

To run Claude through Anthropic's own OpenAI-compatible endpoint, set `OPENAI_BASE_URL=https://api.anthropic.com/v1/`, `FLAB_API_MODEL=openai/claude-haiku-5-5` and your Anthropic key in `OPENAI_API_KEY`, plus the two prices. I have not tried this; my calls were routed differently (the note "Hosted model calls and the cost they record" in NOTES.md applies). Anthropic's page on that endpoint ([OpenAI SDK compatibility](https://platform.claude.com/docs/en/api/openai-sdk)) says it does not support prompt caching and that `usage.prompt_tokens_details` is always empty, so on that endpoint the cache hit rate will read 0 and nothing is cached.

Docker must be installed and running for steps 2, 4, 6 (with `--yes`), 7 and 8. Keep the machine awake while they run (on a Mac, start them under `caffeinate -i`); see step 4 for what happened when mine went to sleep.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it is a test in `tests/`.

Pass rates are out of 30 tasks, so one task is 3.3 points. "Cost per solved" is all the money spent on a run divided by the tasks it solved.

### Tier 0 · Laptop

#### Step 1 · Split the tasks before touching anything

Status: ran on 27 December 2026 (free). Needs: Docker is not needed. Run: `./run.sh step1`

It downloads Terminal-Bench 2 (89 tasks), draws 60 with seed 0 from the tasks with 1 CPU and 2,048 MB (so one memory override fits them all), and writes `splits.json`: 30 dev and 30 sealed names, with no overlap (`results/step1_splits.json`). It copies 10 of lab 12's private tasks into `tasks/` (4 SQL, 3 log, 3 CSV). The sealed names are fixed now and nothing runs on them until step 8. They sit in `splits.json` next to the dev names, so a coding agent in step 7 could read them. I tell the proposer not to and cannot enforce it; for a strict split, run the proposer in a copy of the lab without that file. Do not regenerate `splits.json` after a run. Step 8 runs the 10 private tasks as a third check, after checking that each one's reference solution passes.

Check: Write the 30 sealed task names to a file now and don't run them until you open the sealed split.

#### Step 2 · Measure the noise floor

Status: ran on 30 December 2026 with `claude-haiku-5-5`, 6 runs of the 30 dev tasks, $3.26 by Harbor's record ($3.53 for all trials). Needs: Docker and an API key. Run: `./run.sh step2 --yes`

The unmodified agent (variant `naive`) three times at the tasks' own memory limit and three times at half of it (`--override-memory-mb 1024`). The spread of each set of three is the noise band, written to `results/step2_noise.json` before any change is tried. The brief's noise band is the spread; the 95% interval of the mean is another measure of noise, and with three runs it can be wider or narrower than the spread, so step 4 uses the larger of the two.

| Setting | Run 1 | Run 2 | Run 3 | Mean | Spread | Half-width of the 95% interval |
|---|---|---|---|---|---|---|
| default (2,048 MB) | 46.7% | 60.0% | 56.7% | 54.4% | 13.3 points | 17.2 points |
| half memory (1,024 MB) | 63.3% | 63.3% | 60.0% | 62.2% | 3.3 points | 4.8 points |

The band that steps 4, 7 and 8 use is 17.2 points: the larger of the spread and the half-width at the default setting. With only three runs, the interval uses a t value of 4.3, which is why it is wider than the spread.

The first default run is the odd one. It took 157 minutes where the other five took 23 to 36, and 12 of its 30 tasks hit Harbor's time limit for the agent (`results/step3_job_audit.json`). Its logs show long waits on both model replies and commands. I don't know the cause; it was the first run on this Mac. Without it the other five runs, at both settings, lie between 56.7% and 63.3%. Half memory scored higher on average than the default, but the difference is inside the band, so I read nothing into it.

Check: The noise band is the spread across the three runs at each setting. Write it down as a number in points before you change anything.

#### Step 3 · Instrument everything

Status: ran on 30 December 2026 (free), on the three default runs of step 2; the audit (`--audit`) last ran on 1 January 2027 over every job of steps 2, 4, 7 and 8. Needs: step 2's job folders. Run: `./run.sh step3`, `./run.sh step3 --audit`

The harness records input tokens, cache-read tokens, cost, tool calls, tool errors and steps for every task (`solution/metrics.py`). Cache hit rate is cache-read tokens divided by all input tokens. Cost per solved task is the money spent on all tasks divided by the tasks solved, not attempted.

The three default runs of step 2 (`results/step3_instrumented.json`; the "all trials" column is from `results/step3_job_audit.json`, explained below):

| Run | Pass rate | Cache hit rate | Cost per solved, recorded | Cost per solved, all trials | Tool error rate | Steps per task | Input tokens per task |
|---|---|---|---|---|---|---|---|
| 1 | 46.7% | 0 | $0.0253 | $0.0344 | 9.5% | 6.0 | 71,724 |
| 2 | 60.0% | 0 | $0.0300 | $0.0327 | 10.4% | 8.8 | 93,909 |
| 3 | 56.7% | 0 | $0.0394 | $0.0420 | 10.7% | 10.1 | 111,751 |

Two things in this table are not what they look like.

The cache hit rate is 0 on every run with Claude, in every step. This finding depends on how the calls reach the model; the note "Hosted model calls and the cost they record" in NOTES.md applies. The agent's client uses the OpenAI-compatible chat completions route, so that the same code can talk to vLLM. In a few direct calls I made to check, that route did not report cached tokens for Claude, even for an identical long prompt sent twice and with `cache_control` set, while the Anthropic Messages API did report a cache read for the same kind of prompt, and `gpt-4o-mini` on the OpenAI-compatible route did too. So with Claude the cache hit rate reads 0 here whatever the harness does, and I can't tell from these runs whether anything was cached. Those direct calls are not in a result file. If you use Anthropic's own OpenAI-compatible endpoint instead, its documentation ([OpenAI SDK compatibility](https://platform.claude.com/docs/en/api/openai-sdk)) says prompt caching is not supported there and `usage.prompt_tokens_details` is always empty, so nothing is cached. Step 4 runs two rungs with `gpt-4o-mini` to see the cache at all. The harness also prices every input token at the full input price, so its recorded cost would not show a provider's discount for cached tokens either.

The recorded cost, steps and tokens leave out every trial that ended in an error. When a task ends because Harbor stopped it, the agent never hands its totals to Harbor, so Harbor stores no usage for that trial and `metrics.py` reads it as zero. This happened in two ways. Harbor 0.31.0's Docker environment raises a `RuntimeError` when a command runs past its time limit ([`docker.py`, line 924](https://github.com/laude-institute/harbor/blob/v0.31.0/src/harbor/environments/docker/docker.py#L924)), and my `HarborShell` in `solution/harbor_agent.py` did not catch it, so the whole trial ended and the task counted as unsolved. After the runs I changed `HarborShell` to return such a command to the model with exit code 124, as lab 10's `DockerShell` does (with a test); every result here comes from the code before that change, and I have not rerun them. In the 15 dev runs with Claude (6 noise runs, 6 rungs, 3 search versions), 10 different tasks ended this way, 0 to 4 trials per run: `caffe-cifar-10` 14 times, `extract-moves-from-video` 13 times, `mailman` and `circuit-fibsqrt` 3 times each, and six others once or twice. Run 1 of step 2 had none, because its long tasks hit the agent time limit first. The second way is Harbor's own time limit for the agent, which is what happened to 12 tasks in run 1. The audit takes these trials' cost from the agent's own log (`trajectory.jsonl`, one line per model reply with its cost) and keeps Harbor's number for every other trial; that sum is the "all trials" column. Keeping Harbor's number matters for one reason: in these runs the log left out the replies of the explore helper, whose cost Harbor's record includes. The log now includes them, marked `who: explore`. That is also why run 1 shows only 6.0 steps a task: 12 of its tasks count as 0 steps.

Check: Cache hit rate = cache-read tokens ÷ all input tokens, from the usage fields on every response.

#### Step 4 · Apply context changes one at a time

Status: ran on 30 and 31 December 2026 with `claude-haiku-5-5`, 6 rungs on the 30 dev tasks, $3.08 by Harbor's record ($3.18 for all trials); then naive and `a_stable_prefix` with `gpt-4o-mini` ($0.15/$0.60 per million tokens), $0.18 recorded. Needs: Docker, an API key, and step 2. Run: `./run.sh step4 --yes`; for other rungs or another model, `./run.sh step4 --yes --rungs naive,a_stable_prefix --tag gpt-4o-mini`

The ladder in `harbor_agent.LADDER` adds one change per rung to the previous one: a stable prompt prefix (the `naive` start puts the step number and time in the system prompt, which breaks the cache), long outputs written to a file, a to-do list recited at the end of the request, compaction at phase boundaries, and a read-only `explore` sub-agent. The rungs stack: each starts from the one below, whether or not that change counted. `counts` in the result only reports which rungs beat the noise band; to keep only those, build the settings by hand from them. Each rung is a single run compared with a band from three, which understates single-run noise, so treat a gain just over the band with care. Set `FLAB_PRICE_IN` and `FLAB_PRICE_OUT` (dollars per million tokens), or the cost is recorded as zero; the steps refuse to start without them. `--rungs` runs only the rungs you name (it stops on a name that is not a rung), and `--tag` adds a suffix to the job names and the result file, so a second model's runs don't overwrite the first's.

With `claude-haiku-5-5` (`results/step4_ladder.json`; the cost for all trials is from `results/step3_job_audit.json`):

| Rung | Change it adds | Pass rate | Gain over the rung below | Beats the 17.2-point band? | Cost per solved, recorded | Cost per solved, all trials | Input tokens per task | Tool error rate |
|---|---|---|---|---|---|---|---|---|
| naive | the start: step number and time in the system prompt | 63.3% | | | $0.0290 | $0.0316 | 106,117 | 11.5% |
| a_stable_prefix | a system prompt that stays the same | 63.3% | 0.0 points | no | $0.0286 | $0.0289 | 99,229 | 9.0% |
| b_offload | tool outputs over 8,000 characters go to a file | 70.0% | +6.7 points | no | $0.0272 | $0.0275 | 98,960 | 10.9% |
| c_todo | a to-do list recited at the end | 53.3% | -16.7 points | no | $0.0268 | $0.0273 | 74,148 | 10.1% |
| d_phase_compaction | compaction at phase boundaries | 43.3% | -10.0 points | no | $0.0418 | $0.0426 | 104,370 | 6.5% |
| e_explore | a read-only explore sub-agent | 53.3% | +10.0 points | no | $0.0276 | $0.0288 | 71,244 | 9.8% |

The cache hit rate is 0 on every rung (see step 3 for why). No gain is larger than the band. The largest move, `c_todo`'s drop of 16.7 points, is about half a point inside it. The best rung, `b_offload`, is 6.7 points above naive; even against the 6.7-point spread of the five normal runs of step 2 (56.7% to 63.3%), that is not larger. Naive itself scored 63.3%, higher than any of the three default runs of step 2, which shows how far one run can land from three others. The explore rung measures little: in `e_explore` the model never called the `explore` tool (`tool_calls` in `results/step3_job_audit.json`), so that rung differs from `d_phase_compaction` only by one more tool definition in the prompt.

With `gpt-4o-mini` (`results/step4_ladder-gpt-4o-mini.json`):

| Rung | Solved | Cache hit rate | Cost per task | Input tokens per task | Tool error rate |
|---|---|---|---|---|---|
| naive | 0 of 30 | 0 | $0.0023 | 12,720 | 46.6% |
| a_stable_prefix | 1 of 30 | 19.3% | $0.0036 | 20,856 | 52.8% |

On this route the API caches a repeated prefix by itself. The naive prompt changes on every turn, so nothing is cached; with a stable prefix, 19.3% of input tokens were cache reads. That is the effect the first rung is meant to have, and it shows here only because this model's cached tokens are reported. But `gpt-4o-mini` solved almost nothing, so these two rows show the cache, not a better agent, and I did not run the other rungs with it.

My first attempt at `a_stable_prefix` and `b_offload` failed: the Mac went to sleep during the night, Docker's task containers stopped ("service main is not running"), and 21 tasks of `a_stable_prefix` ended in agent time-outs. I moved those two jobs out of `outputs/jobs` (to `outputs/invalid-mac-slept`) and ran both rungs again the next morning under `caffeinate`. The thrown-away jobs cost $0.14 by Harbor's record and $0.59 for all trials. The naive rung had finished before the Mac slept except for one task, `schemelike-metacircular-eval`, which was still running and ended in an agent time-out (`results/step3_job_audit.json`). I kept the rung; that task counts as unsolved, so naive's 63.3% may be one task low. Its last command ran two loops under `timeout 300` and `timeout 600`, so it would probably have hit the 120-second command limit and ended the same way even if the Mac had stayed awake.

Check: A change only counts if its gain is larger than your noise band on the dev split.

#### Step 5 · Apply tool changes

Status: the offline part and the rewrite ran; the rewrite on 30 December 2026 with `claude-haiku-5-5`, cost not recorded (see below). Run: `./run.sh step5` (and `--yes` to have a model rewrite the tool descriptions)

Results, from `results/step5_tools.json`. These are characters, not tokens (roughly 4 characters to a token):

| Tool definitions | Characters |
|---|---|
| This harness's two tools (`bash` and `explore`) | 608 |
| 40 made-up tools, every definition loaded | 8,180 |
| The same 40 tools as a one-line-per-tool index | 899 |

The 40 tools are stand-ins I generated, not a real MCP server. I did not write the comparison against GitHub's MCP server: it needs a GitHub token and the server running.

With `--yes`, the model rewrote the descriptions of `bash` and `explore` from one failure I gave it (a multi-line heredoc that broke on quoting); its reply is in the result file. It added to `bash` that a command should stay on one line and that file contents should be written another way. I did not put the rewritten descriptions into the harness, so no run measured them. The result records the cost as $0.0 because step 5 did not pass the prices to the model client; I have fixed that: with `--yes` it now stops unless `FLAB_API_MODEL` and both prices are set, and the next run will record the cost.

Fix-it hints (the last rung, `f_fixit_hints`, in `solution/tools.py`) did not run as a rung of step 4. The search turned them on in version v02 of step 7, together with other changes, and v07 took them out of v06 alone: v07 solved 20 dev tasks against v06's 21, a difference well inside the noise band, so their effect is not measurable here.

Check: Compare tokens spent on tool definitions per task, not just pass rate. Loading every definition up front costs tokens on every call.

#### Step 6 · Package one skill

Status: ran on 31 December 2026 with `claude-haiku-5-5`, offline part and model check; cost not recorded (see below). Run: `./run.sh step6` (and `--yes` for the two-request check, in Docker)

The skill is `skills/run-evals/SKILL.md`. Only its name and description go into the prompt (199 characters, from `results/step6_skill.json`); the body (552 characters) loads through a `load_skill` tool when the model asks for it.

| Request | Skills the model loaded |
|---|---|
| "What is the capital of France? Answer in one word." | none |
| "Run the evals and summarize the failures." | `run-evals` |

The check passed: the unrelated request did not load the skill and the matching one did. Each request ran once, so this shows the skill can load only when it is relevant, not how often it does. Step 6 did not record its cost then; it does now, and with `--yes` it stops unless `FLAB_API_MODEL` and both prices are set.

Check: Ask for something unrelated and confirm the skill does not load, then ask for the procedure and confirm it does.

### Tier 1 · Automated search

#### Step 7 · Run a small Meta-Harness

Status: ran on 31 December 2026 and 1 January 2027 with `claude-haiku-5-5`: v00 and 14 proposed versions, v01 to v14, $10.25 by Harbor's record ($10.75 for all trials), not counting the proposer. The proposer was a language model, not me. Needs: Docker, an API key, and a coding agent such as Claude Code or Codex. Run: `./run.sh step7`, `./run.sh step7 --score vNN`, `./run.sh step7 --summary`

It sets up `search/v00` from the top rung and prints the request for the proposer. You run the coding agent on the `search/` folder; it writes the next version's `harness.json` (settings, and its reason in `notes`) and, if no setting can express the change, a `hooks.py` with up to three hooks the loop calls: `SYSTEM_EXTRA` (text added to the end of the system prompt, the same every turn), `may_finish` (called when the model replies with no tool call, which would end the run; it can send a message back instead) and `shape_output` (called on every tool result). Then `./run.sh step7 --score vNN` runs the version on the 30 dev tasks, copies every trial's trajectory into `search/vNN/traces/` and writes `tasks.json` (solved, why the run stopped, steps) and `score.json`, so the next proposal can read them, failures included. The budgets (60 steps and 400,000 tokens a task) and the model are fixed; a version cannot change them. The search folder is ignored by git, so `./run.sh step7 --summary` copies every version's settings, `hooks.py`, notes, score, solved tasks and stop reasons into `results/step7_search.json`, with the best version on dev.

Every version after v00 was proposed by a language model acting as the proposer, not by me: a coding agent that read the search folder and wrote each new version with its reasoning. v01 and v02 were settings only; until 31 December a version could not carry code and scoring copied no traces into the folder, so those two were proposed from the Harbor job folders. From v03 on, versions could add `hooks.py`, and the traces were in the folder. The proposer was not isolated: besides the search folder, it had this lab's code, this README and the per-task results of steps 2 and 4 in view, which the request says not to read (one note that first cited step 2 and 4 runs was corrected to use only the search folder). It did not look at the sealed tasks' names or results before step 8, but nothing enforced that; for a strict search, run the proposer in a copy of the lab that holds only `search/`. Versions v03 onward also ran after I fixed the shell's handling of Harbor's command time-out (step 3), so a long command now returns exit code 124 instead of ending the trial. That makes v03 onward not strictly comparable with v00 to v02, and it made long tasks such as `caffe-cifar-10` run until Harbor's time limit, which is one reason those runs cost more.

The noise band is 17.2 points, so any two versions within 5 tasks of each other are not distinguishable. "Hooks" names the hooks the version's `hooks.py` defines; the full code of each is in the result file. Cost is for all trials (step 3's audit: a trial Harbor stopped has its cost from the agent's log); tokens and steps are Harbor's record, which leaves those trials out.

| Version | Settings (all keep the stable prefix) | Hooks | Pass rate on dev (solved) | Cost, all trials | Cost per solved, all trials | Input tokens per task | Steps per task |
|---|---|---|---|---|---|---|---|
| v00 | offload over 8,000, to-do list, phase compaction, explore | |  53.3% (16) | $0.54 | $0.0338 | 100,574 | 10.8 |
| v01 | offload over 8,000, explore | |  53.3% (16) | $0.57 | $0.0355 | 86,054 | 9.5 |
| v02 | offload over 4,000, keep 4,000 chars, explore, compact at 30%, fix-it hints | |  56.7% (17) | $0.59 | $0.0346 | 91,451 | 11.0 |
| v03 | offload over 4,000, keep 4,000 chars, compact at 30%, fix-it hints | may_finish | 60.0% (18) | $0.78 | $0.0435 | 113,916 | 13.2 |
| v04 | offload over 4,000, keep 4,000 chars, compact at 12%, fix-it hints | may_finish, shape_output | 63.3% (19) | $0.60 | $0.0317 | 102,287 | 15.0 |
| v05 | offload over 4,000, keep 4,000 chars, compact at 12%, fix-it hints | SYSTEM_EXTRA, may_finish, shape_output | 63.3% (19) | $0.77 | $0.0406 | 132,110 | 18.3 |
| v06 | offload over 8,000, compact at 12%, fix-it hints | SYSTEM_EXTRA, may_finish, shape_output | 70.0% (21) | $0.76 | $0.0362 | 132,866 | 17.5 |
| v07 | offload over 8,000, compact at 12% | SYSTEM_EXTRA, may_finish, shape_output | 66.7% (20) | $0.83 | $0.0416 | 134,331 | 17.1 |
| v08 | offload over 8,000, compact at 12%, fix-it hints | SYSTEM_EXTRA, may_finish, shape_output | 60.0% (18) | $0.65 | $0.0360 | 99,791 | 13.4 |
| v09 | offload over 8,000, compact at 12%, fix-it hints | SYSTEM_EXTRA, may_finish, shape_output | 66.7% (20) | $0.71 | $0.0354 | 117,746 | 15.7 |
| v10 | offload over 8,000, compact at 12%, fix-it hints | SYSTEM_EXTRA, may_finish, shape_output | 70.0% (21) | $0.77 | $0.0367 | 130,394 | 17.1 |
| v11 | offload over 8,000, compact at 12%, fix-it hints, to-do list | SYSTEM_EXTRA, may_finish, shape_output | 63.3% (19) | $0.82 | $0.0432 | 150,529 | 18.4 |
| v12 | offload over 8,000, fix-it hints | SYSTEM_EXTRA, may_finish, shape_output | 60.0% (18) | $0.80 | $0.0443 | 141,820 | 14.7 |
| v13 | offload over 8,000, compact at 12%, fix-it hints | may_finish, shape_output | 66.7% (20) | $0.88 | $0.0442 | 138,500 | 17.3 |
| v14 | offload over 8,000, compact at 12%, fix-it hints | SYSTEM_EXTRA, shape_output | 66.7% (20) | $0.67 | $0.0335 | 104,442 | 13.8 |

What the proposer did, in short (the full reasons are the `notes` in the result file):

- v01 and v02 (from 31 December): dropped the to-do list and phase compaction, after three of v00's runs ended with a status report right after rewriting the to-do file; then cut tool results to 4,000 characters, compacted at 30% of the window, and added fix-it hints, because runs were stopping at the token budget.
- v03: a `may_finish` hook that sends back a reply which is empty or admits unfinished work ("still open", an unchecked box, "next I'll ..."), at most twice a run. Its note counts 11 of the 22 failed runs in v00 to v02 that the agent ended itself as ending that way, against 1 of 46 solved runs (the proposer's count, from the traces, not a committed result). It also dropped the explore tool, which was called 3 times in 90 trials.
- v04: compaction at 12% of the window instead of 30%, because at 30% it never fired before the budget ran out, and a `shape_output` hook that tells the model when the task's container has stopped, so it stops calling a dead shell.
- v05: one required check of the task's requirements the first time the agent stops, and the 120-second command limit in the system prompt.
- v06: tool results back to 8,000 characters, because the budget-limited runs spent many steps reading 4,000-character pieces.
- v07 to v14: mostly tests of single parts of v06. v07 without the fix-it hints, v08 without the requirement check, v09 v06 again unchanged, v10 with the container's CPU and memory added to the prompt text, v11 with the to-do list, v12 without compaction, v13 without the prompt text, v14 without `may_finish`.

What the search shows. The best versions on dev are v06 and v10, with 21 of 30 (70.0%); step 7 picks v06 because it cost less per solved task. v09, a second run of v06 with nothing changed, solved 20 and differed from v06 in one task, so that harness sits at about 20 or 21 of 30 on dev. No version beats any other by more than the band. The largest gap, v06 over v00, is 16.7 points, just inside it. The single-part tests of v06 (v07, v08, v12, v13, v14) each solved 18 to 20, one to three tasks below v06, so none of those parts is shown to matter on its own, though each one's removal lost a little. The hand-tuned `b_offload` also scored 70.0% on dev in step 4, with none of the search's hooks, so the search did not find anything better than the simplest hand-tuned rung on dev either. The hooks made runs longer: from v05 on, 13 to 18 steps a task and $0.65 to $0.88 a run, against 9.5 to 11 steps and $0.54 to $0.59 for v00 to v02 (which also had the time-out bug cutting some runs short).

Other things in the runs. `caffe-cifar-10`'s container stopped mid-run in every version from v03 to v14 except v09, and the command before it ended with exit code 137 (killed) in the runs I looked at, during builds or training in a container with 1 CPU and 2 GB; telling the model about the limits (v10) did not prevent it. In v09 that task instead ended with an `APIConnectionError` from the model endpoint. Neither task was ever solved.

Check: Keep every version's code, traces and scores in the folder, including the failures; the search learns from them. The folder keeps all 15 versions with their `harness.json`, `hooks.py`, `score.json`, `tasks.json` and traces; the committed summary has everything but the traces.

#### Step 8 · Open the sealed split

Status: ran on 31 December 2026 (`b_offload` and v02 on the sealed split) and 1 January 2027 (v06 on the sealed split, both harnesses on the private tasks) with `claude-haiku-5-5`, $1.47 by Harbor's record ($1.65 for all trials) over both days. Needs: Docker and an API key. Run: `./run.sh step8 --oracle` (free), then `./run.sh step8 --yes --tuned b_offload --searched best`

This is the one time the sealed tasks run. Each harness runs once on the 30 sealed tasks and three times on the 10 private tasks, and the step compares its dev pass rate with each and says whether the drop is larger than the noise band (`results/step8_sealed.json`). The harnesses are `b_offload`, the best hand-tuned rung on dev, and v06, the best searched version on dev (`--searched best` takes it from the search folder). A job that finished earlier is not run again: `b_offload`'s sealed run is the one from 31 December, made before the shell's time-out fix, and its 4 trials that hit that bug (a `RuntimeError`) count as unsolved; v06's sealed run and all private runs are from 1 January, with the fix (2 of v06's sealed trials ended on Harbor's time limit for the agent instead).

The private tasks are lab 12's, copied by step 1: 4 SQL, 3 log and 3 CSV tasks in Harbor's format, each with a reference solution. They are synthetic: lab 12's `solution/taskgen.py` generates them from templates (NOTES.md, "Lab 12's private tasks are synthetic"), so they are not tasks from my own work, as the brief asks. Before any agent ran on them, `--oracle` ran Harbor's `oracle` agent, which runs each task's `solution/solve.sh`, and its `nop` agent, which does nothing: the oracle solved all 10 and doing nothing solved none (`results/step8_private_oracle.json`).

| Harness | Dev | Sealed | Drop from dev to sealed | Larger than the 17.2-point band? | Private, 3 runs | Cost per solved on sealed, all trials |
|---|---|---|---|---|---|---|
| `b_offload` (hand-tuned) | 70.0% | 63.3% (19) | 6.7 points | no | 100%, 100%, 100% | $0.0223 |
| v06 (searched) | 70.0% | 53.3% (16) | 16.7 points | no, by 0.6 points | 100%, 100%, 100% | $0.0418 |

By the brief's test neither harness overfit the dev split, but v06 came within 0.6 points of the line. Both harnesses solved 21 of 30 dev tasks; on the sealed tasks the searched one solved 3 fewer than the hand-tuned one, and cost almost twice as much per solved task. v06 was picked as the best of 15 versions on dev, each scored once, so some of its dev score is expected to be luck; a second run of the same harness on dev (v09) solved 20. The 3 sealed tasks it lost against `b_offload` (`db-wal-recovery`, `largest-eigenval`, `polyglot-c-py`) all ended with the agent ending its turn (stop reason `finished` under `unsolved` in `results/step8_sealed.json`), so the search's finish checks did not save them. On 31 December, v02 (the best searched version then) also solved 19 of 30 sealed tasks, before the fix (`jobs/sealed-v02` in `results/step3_job_audit.json`). The sealed split did not run the naive agent, so I can't say from these runs that any harness beats it.

The private tasks cannot tell the harnesses apart: both solved all 10 in all six runs, so the "drop" from dev to private is a rise of 30 points, which says these tasks are much easier than Terminal-Bench, not anything about overfitting. v06 spent about twice as much on them ($0.029 a run against $0.014), because its requirement check adds steps even to a task that is already done.

Check: A dev-to-test drop larger than your noise band means the search overfit the dev split.

#### Step 9 · Swap the model

Status: ran on 1 January 2027 on one spot H100 80 GB (Google Cloud `a3-highgpu-1g`, Linux, Docker), with Qwen3-Coder-30B-A3B-Instruct FP8 on vLLM 0.36.0, 4.17 machine-hours, $27.49 (`results/gpu_runs.json`). The jobs ran from commit 6468c8a; the analysis in `results/step9_model_swap.json` was rewritten by a second `./run.sh step9` at commit c4ea668, which skipped all 10 finished jobs and did not start vLLM. Needs: one H100 80 GB with Docker, on Linux. Run: `./run.sh step9` on the GPU machine; `./run.sh step9 --smoke` anywhere.

Step 9 puts the tuned harness on lab 10's open model, Qwen3-Coder-30B-A3B-Instruct in Qwen's FP8 build, served by vLLM 0.36.0 with lab 10's settings (`solution/serve.py`, and `tier1/` with lab 10's pins; the tool calls are parsed with `qwen3_coder`). It then takes the harness apart one feature at a time to find which parts earn their place with the new model.

**What it found.** With v06, the best searched harness, the open model solved 2 to 6 of the 30 dev tasks (14.4% on average over three runs), where `claude-haiku-5-5` solved 21 and 20 with the same harness in step 7 (v06 and v09). No run was retried for a server error and no job was incomplete. Across all 10 jobs the open model solved only 9 different tasks, and 5 of them (`hf-model-inference`, `build-pmars`, `constraints-scheduling`, `nginx-request-logging`, `sqlite-with-gcov`) account for most of the passes (`solved_tasks` in the result file).

Each job ran once on the 30 dev tasks, 8 trials at a time. "Stops" counts the runs that the agent ended itself, that hit the 400,000-token budget, and that hit the 60-step budget (a trial Harbor stopped is under exceptions). "Time-outs" are commands the harness cut off at 120 seconds (the agent's own `timeout` commands are not counted). "Checks" counts how often `may_finish` sent a finish back: the requirement check, then the check for replies that admit unfinished work. Stops, Time-outs and Checks come from each job's `trace_summary` (Exceptions comes from `exceptions`), which I added after the run on my Mac by running `step9.trace_summary()` over the job folders copied from the machine (each trial's `trajectory.jsonl` and `result.json`); nothing was rerun, and `step9.py` now computes it itself.

| Job | Pass rate (solved) | Input tokens per task | Steps per task | Tool error rate | Cache hit rate | Stops: self / tokens / steps | Time-outs | Checks: requirement / finish | Exceptions |
|---|---|---|---|---|---|---|---|---|---|
| `full-1` | 16.7% (5) | 187,994 | 32.1 | 14.4% | 96.0% | 28 / 2 / 0 | 4 | 29 / 2 | none |
| `full-2` | 20.0% (6) | 165,882 | 31.0 | 11.7% | 95.8% | 28 / 2 / 0 | 1 | 28 / 4 | none |
| `full-3` | 6.7% (2) | 166,891 | 30.0 | 12.6% | 95.7% | 28 / 2 / 0 | 8 | 28 / 3 | VerifierTimeoutError 1 |
| `no_offload` | 20.0% (6) | 205,440 | 29.7 | 15.4% | 93.8% | 24 / 5 / 0 | 9 | 27 / 2 | VerifierTimeoutError 1, AgentTimeoutError 1 |
| `no_compaction` | 13.3% (4) | 168,902 | 28.7 | 14.2% | 96.6% | 26 / 2 / 1 | 6 | 29 / 7 | RuntimeError 1, AgentTimeoutError 1 |
| `no_fixit_hints` | 20.0% (6) | 190,982 | 33.4 | 14.0% | 95.8% | 27 / 3 / 0 | 2 | 27 / 3 | none |
| `no_hook_SYSTEM_EXTRA` | 16.7% (5) | 144,352 | 27.7 | 15.1% | 95.8% | 29 / 1 / 0 | 1 | 29 / 3 | none |
| `no_hook_may_finish` | 16.7% (5) | 115,305 | 23.1 | 16.0% | 94.4% | 30 / 0 / 0 | 1 | 0 / 0 | none |
| `no_hook_shape_output` | 20.0% (6) | 178,888 | 30.8 | 11.8% | 96.6% | 28 / 1 / 1 | 1 | 28 / 3 | none |
| `bare` | 13.3% (4) | 137,526 | 20.3 | 16.4% | 94.0% | 28 / 1 / 1 | 3 | 0 / 0 | none |

The band, the effects and the verdicts (`analysis` in the result file). A feature's effect is the mean of the three `full` runs (14.4%) minus the run without it; a negative effect means the run without the feature did better. "Tokens saved" is the `full` runs' mean input tokens a task minus the run without it, so a negative number means taking the feature out used more tokens.

| Feature taken out | Pass rate without it | Effect on the open model (points) | Effect with the API model (points, source) | Tokens saved a task by taking it out | Verdict |
|---|---|---|---|---|---|
| offload | 20.0% | -5.6 | +6.7 (step 4's ladder (b_offload)) | -31,851 | delete |
| compaction | 13.3% | +1.1 | +8.3 (step 7: v06 and v09 against v12) | +4,687 | delete |
| fixit_hints | 20.0% | -5.6 | +1.7 (step 7: v06 and v09 against v07) | -17,393 | delete |
| hook_SYSTEM_EXTRA | 16.7% | -2.2 | +1.7 (step 7: v06 and v09 against v13) | +29,236 | delete |
| hook_may_finish | 16.7% | -2.2 | not measured | +58,284 | delete |
| hook_shape_output | 20.0% | -5.6 | not measured | -5,299 | delete |

The open model's band is 17.2 points, and every effect lies between -5.6 and +1.1 points, so every feature reads "delete". That verdict says little about the features: the band is as wide as the whole range of scores. The three `full` runs solved 5, 6 and 2 tasks (4.3 on average), so no `no_` run could have shown that a feature helps: even a run that solved nothing would be only 14.4 points below `full`. To show that a feature hurts, a run without it would have needed 10 or more tasks. The whole harness is worth 1.1 points over the bare loop (`full` 14.4% against `bare` 13.3%), which is also inside the band. On this model, with 30 tasks and these runs, I can't tell any part of the harness from no harness at all. Each ablation is also a single run compared with a band built from three runs of `full`: the band is the half-width of the mean of those three, so it does not describe how far one run can land by itself (the three `full` runs' standard deviation, one run to the next, is about 6.9 points), which is the same weakness as step 4's rungs.

The open model's band is exactly the same number as the API model's, 17.238541264801714 points, and that is not a bug. The band is the larger of the three runs' spread and the 95% half-width of their mean, and both depend only on the differences between the runs. The open model's `full` runs solved 5, 6 and 2 tasks; the API model's three default runs in step 2 solved 14, 18 and 17. Sorted, those are 2, 5, 6 and 14, 17, 18: the same gaps (3 and 1), so the same spread and standard deviation.

What the traces show about why the open model fails. Most runs end with the agent ending the run itself, a reply with no tool call (24 to 30 of 30 in every job), not on a budget: only 0 to 5 runs a job hit the token budget and at most 1 the step budget. The requirement check fired in nearly every run (27 to 29 of 30), and the agent then ran about 5 to 6 more commands before stopping again (5.2 to 6.3 on average a job: `commands_after_requirement_check` divided by `requirement_checks` in each `trace_summary`). But the score with the check (`full`, 14.4% on average) is no better than without `may_finish` (16.7%, 5 tasks), while taking the hook out cut the tokens a task from about 173,600 to 115,305 and the steps from about 31 to 23; that comparison is one run without the hook, and there is no band for tokens or steps. So the checks made the open model work longer without making it right more often. Cached prompt tokens were 93.8% to 96.6% of all input tokens in every job, because vLLM's prefix cache reuses each growing conversation; with Claude in steps 3 and 4 the cache hit rate could not be measured.

So the list of harness code to delete after the swap is every feature of v06 (`analysis.delete`), with the reason that none of them, and not the harness as a whole, moved the open model's score by more than its noise band. The honest reading is weaker than "delete everything": the test could only have seen an effect of more than 5 tasks, and the model's low pass rate leaves little room for one. The API comparison cannot change this: every API effect is inside its own 17.2-point band.

The harness is the best searched version on dev, read from the committed `results/step7_search.json` (the `search/` folder is not committed, so the GPU machine has only that file); `--harness b_offload` or `--harness v05` picks another. The jobs, each on the 30 dev tasks with the same budgets as the API runs (60 steps and 400,000 tokens a task), 8 trials at a time:

| Job | What it runs |
|---|---|
| `full`, three times | the harness as tuned with `claude-haiku-5-5`; the three runs give the open model's own noise band, by step 2's rule |
| `no_<feature>`, once each | the harness with one feature taken out: each setting it turns on (offloading, a shorter output limit, compaction, fix-it hints and so on) and each hook in its `hooks.py` |
| `bare` | the plain loop with a stable prompt and nothing else |

A job whose settings equal another's is left out: with a one-feature harness such as `b_offload`, `no_offload` is already the bare loop, so it runs 4 jobs. The step stops if the harness turns on a setting it has no ablation for.

A feature's effect on the open model is the mean of the three `full` runs minus its `no_<feature>` run, and `full` minus `bare` is the value of the whole harness. The open model's band is step 2's rule on the three `full` runs, and never less than one task (3.3 points). `verdict` in `solution/step9.py` keeps a feature only if taking it out costs the open model more than that band (a difference equal to the band is not beyond it), and lists everything else for deletion. A job that still has server errors after its retries, or whose trials all failed, is listed in the result's `incomplete_jobs`; the verdict of each feature that depends on it is `unknown` (every feature, if a `full` run is incomplete), as is the whole harness's value if `full` or `bare` is, and the step prints what to do about it. Next to each verdict it reports the feature's effect with the API model: from step 7's single-part tests of the same harness where they exist (v06 against v07, v12 and v13: fix-it hints, compaction and the prompt text; a setting counts only if the hooks' code is the same, a hook only if the other hooks' source is the same, so v14, which also changed `shape_output`, does not count), and from step 4's ladder otherwise (offloading, the to-do list, phase compaction, explore, each added to a different harness). The API runs' band is 17.2 points and every one of those effects is inside it: the largest is the to-do list's -16.7 points on the ladder, and for v06's own features the largest is compaction's 8.3. So with this band the API comparison cannot change any verdict. For v06, the features with an API effect read "its effect with the API model was inside the 17.2-point band (not measurable)", and `no_hook_may_finish` and `no_hook_shape_output`, which no single-part test measured, read "its effect with the API model was not measured". Whether a part only props up one of the two models can't be told from these API runs.

One caveat on the hooks: v06's `shape_output` sets a flag when the container has stopped, and its `may_finish` reads it, so `no_hook_shape_output` also changes what `may_finish` does after a stopped container.

If vLLM crashes mid-run, every later trial would fail with a connection error and look like a zero. So before each job the step checks that the server process is alive and `/models` answers, and restarts it if not; after each job it reruns the trials that ended with `APIConnectionError`, `APITimeoutError` or `InternalServerError` (`harbor jobs resume -f ...`) after a restart, at most twice; and a finished job in which every trial failed counts as not done and runs again (as lab 10's step 6 does). If every job is already done, it does not start vLLM at all. The server also reports cached prompt tokens (`--enable-prompt-tokens-details`, which vLLM 0.36.0 has in `vllm/entrypoints/common/cli_args.py` and keeps off by default; lab 10 did not set it), so the cache hit rate is real on this model, unlike with Claude in steps 3 and 4.

The result, `results/step9_model_swap.json`, holds each job's pass rate, tokens, steps, solved tasks, exception counts and server-error retries, the count of tool calls whose arguments the loop could not parse (the loop's fallback for bad JSON exists for open models), the table of verdicts, the list to delete, the whole harness's value, and the GPU hours. A single `no_<feature>` run against a band from three has the same weakness as step 4's rungs.

Why Harbor runs on the GPU machine and not on my Mac through an ssh tunnel: the loop runs in Harbor's own process on the host, so on the GPU machine it reaches vLLM at `http://localhost:8000/v1` with nothing exposed, and the Terminal-Bench images are x86, so they run natively there. On my Mac they run under Rosetta, Docker has 8 GB, which fits about 4 tasks at once, and the Mac must stay awake, while the rented GPU would wait on the laptop. The same code would work through a tunnel by pointing `OPENAI_BASE_URL` at it, but I have not written that path.

How to run it on Google Cloud with `gpu/gcp.sh` (see [gpu/README.md](../../gpu/README.md)):

```bash
TERMINATION_ACTION=STOP MAX_RUN=16h gpu/gcp.sh create lab11 a3-highgpu-1g us-central1-a
gpu/gcp.sh setup lab11                          # the committed code, and uv
gpu/gcp.sh docker lab11                         # Docker, for Harbor's task containers
gpu/gcp.sh run lab11 11-harness step9 --smoke   # a minute: the path, with a scripted server;
gpu/gcp.sh log lab11 11-harness                 # wait until it prints the job names
gpu/gcp.sh run lab11 11-harness step9           # syncs tier1/, starts vLLM (the first start
                                                # downloads 31 GB), then runs the jobs
gpu/gcp.sh log lab11 11-harness
gpu/gcp.sh fetch lab11 11-harness
gpu/gcp.sh delete lab11
```

Running it again resumes: a finished job is skipped and a job that a preemption cut short is resumed with `harbor jobs resume`; after a preemption, `gpu/gcp.sh start lab11` and the same `run` line carry on. The step needs no API key: the open model costs GPU time, so the harness's prices are 0. The result file's GPU hours are each vLLM start (the first includes the 31 GB download if the weights are not already on the machine) plus each job's time from Harbor's trial result files (the union of the trials' start-to-finish intervals, because Harbor keeps a job's first start time when it is resumed, which would count a preemption's downtime), for this harness's jobs only, priced at `FLAB_GPU_USD_PER_HOUR` (default $6.59). That leaves out setup and idle time, so the dollar figure comes from `results/gpu_runs.json`, written from the machine's run times in Google Cloud after the run.

My estimate before the run, not a measurement: step 7's v03 to v14 jobs of 30 dev tasks took 35 to 46 minutes each with 4 trials at a time (the earlier dev jobs mostly took 20 to 36; `minutes` in `results/step3_job_audit.json`), and lab 10's step 6 ran 20 tasks on this model, 8 at a time, in 0.65 GPU-hours (`labs/10-loops/results/step6_own_model.json`), so I expect about 40 to 60 minutes a job. The default harness, v06, has three settings (offloading, compaction, fix-it hints) and three hooks, so the step runs 10 jobs: three `full`, six `no_` and `bare`. That is about 7 to 10 hours of jobs, plus the server's start and setup, so about 7 to 11 machine-hours, or about $46 to $73 on spot at $6.59 an hour (11 × $6.59 = $72.49). `--harness b_offload` would run 4 jobs, about 3 to 4.5 machine-hours. On Terminal-Bench in lab 10's step 6 this model used 114,219 tokens a task on average (the same file), well under the 400,000-token budget the harness keeps, so the budget should rarely end a session here. What it took: the 10 jobs and the server's start came to 3.53 hours by the result file's count (each job 13 to 36 minutes by its trials' times), and the machine ran 4.17 hours in all, $27.49 at $6.59 an hour (`results/gpu_runs.json`), below the estimate of 7 to 11 hours and $46 to $73, because the jobs were shorter than I expected.

Known limitations of the run loop as it ran (the code is kept as it was, so it matches the results):

- A retry round restarts vLLM even when it is healthy.
- Retried `APITimeoutError` and `InternalServerError` trials may be the model's own failures rather than the server's: the harness sends no `max_tokens` and the client times out after 600 seconds, so a very long reply can look like a server error. Retrying those gives the open model extra attempts on those tasks. The result file's `server_error_retries` and `exceptions` for each job show how many jobs this touched.
- `harbor jobs resume -f ...` deletes the trials it reruns, so the record of those first errors is only in `run-step9.log`.
- If vLLM crashes, a child process it started could keep the GPU's memory and stop the restarted server from loading.
- A trial that Harbor stops at its time limit leaves the loop's thread and its model request running. In this run that happened once: in `no_compaction`, `large-scale-text-editing` sent a model call at 15:18:12 UTC with no `max_tokens`, Harbor stopped the trial at 15:28:26, and the request ran on (the OpenAI client's 600-second timeout and its two retries) until 15:48:17, so the next job waited about 20 minutes of GPU time (`results/gpu_runs.json`).

`--smoke` runs every ablation's settings and hooks through the real client and loop against a scripted stand-in for the server (`solution/fakeserver.py`) on a local folder, and prints the Harbor command each job would run. It does not start Harbor or Docker, and it writes nothing to `results/`.

Check: none in the brief; the lab check asks for a list of harness code deleted after the swap, and why. That list is `analysis.delete` in the result file: every feature of v06, because no effect beat the open model's noise band (see above for what that does and does not show).

### Tier 2 · Stretch

#### Step 10 · Let the model manage context

Status: not run yet, not written. Needs: one GPU. Run: `./run.sh step10`

#### Step 11 · Distill the harness

Status: not run yet, not written. Needs: one GPU. Run: `./run.sh step11`

## What the results show

With `claude-haiku-5-5` on 30 Terminal-Bench 2 tasks, no context change, and no version the search proposed, changed the pass rate by more than the noise band. The band is wide: three runs of the unchanged agent at the default setting gave 46.7%, 60.0% and 56.7%, and a change has to add at least 6 solved tasks out of 30 to clear 17.2 points. So this lab can only detect a large effect, and it found none. That does not show that the changes do nothing. Their effect may be smaller than the band, or larger on longer tasks or with a weaker model. Finding a smaller effect would need more tasks, or several runs of each version instead of one.

The ladder's ups and downs (+6.7, -16.7, -10.0, +10.0 points) are the size of the noise, and I would not keep or drop any change on them. Cost per solved task moved little between rungs, except for `d_phase_compaction`, which solved fewer tasks for about the same spend. Cache hit rate could not be measured with Claude through the OpenAI-compatible route; with `gpt-4o-mini` a stable prefix took it from 0 to 19.3%.

The search is the clearest lesson. Over 15 versions its dev scores went from 16 to 21 of 30, which looks like progress, and its best version, v06, tied the hand-tuned `b_offload` at 21. But a second run of v06 with nothing changed gave 20, taking single parts out of v06 cost one to three tasks each, and on the sealed split v06 solved 16 against `b_offload`'s 19, a drop of 16.7 points from dev. That drop is 0.6 points inside the band, so by the brief's rule the search did not overfit; my reading is that the search mostly found noise, and that picking the best of 15 noisy scores on dev chose a version whose dev score was partly luck. The hooks the search added (checks that stop the agent from ending early) made runs longer and about twice as expensive per solved sealed task, without a measurable gain. The private tasks told the two harnesses nothing: both solved all 10 every time.

The model swap in step 9 points the same way. On lab 10's open model the searched harness solved about 4 of 30 dev tasks, and neither any of its six features nor the whole harness (1.1 points over the bare loop) moved that by more than the band, so the list of code to delete is all of it. With so few tasks solved, a run without a feature could not have shown that it helped, so this is "not shown to matter" on either model. The checks that keep the agent from stopping early fired in almost every open-model run and cost about 58,000 tokens a task without a measurable gain, as they did with Claude.

Two problems in my harness affected the earlier runs. A command that runs past 120 seconds ended the whole trial instead of returning an error to the model, and a trial that ends in an error records no cost in Harbor. Both are described in step 3. The first ended 0 to 5 trials in each run before the fix, mostly of the same two tasks (`caffe-cifar-10` and `extract-moves-from-video`), so it lowers those pass rates and adds to the noise. It is fixed from step 7's v03 on, and in step 8's new runs; steps 2 to 6, v00 to v02 and the sealed runs of `b_offload` and v02 are from before the fix. Rerunning them would cost about $10 and many hours of Docker time, and I have not done it.

## Cost

From `totals_by_step` and `totals_by_folder` in `results/step3_job_audit.json`. "Recorded by Harbor" leaves out the trials that ended in errors; "all trials" adds them from the agent's logs. The same file fits the prices the logged replies were charged at (`implied_prices`): $0.10 and $0.50 per million input and output tokens for `claude-haiku-5-5` and $0.15 and $0.60 for `gpt-4o-mini`, the prices I gave the harness.

| Step | Recorded by Harbor | All trials |
|---|---|---|
| 2, 6 runs | $3.26 | $3.53 |
| 4, 6 rungs with `claude-haiku-5-5` and 2 with `gpt-4o-mini` | $3.26 | $3.35 |
| 7, 15 versions (v00 to v02 on 31 December: $1.56 and $1.70) | $10.25 | $10.75 |
| 8, 3 sealed runs and 6 private runs (the 31 December sealed runs: $0.75 and $0.85) | $1.47 | $1.65 |
| Total | $18.23 | $19.28 |
| 4, the two thrown-away rungs | $0.14 | $0.59 |

So the lab cost about $19.87 of API calls counting all trials, plus $27.49 of GPU time for step 9 (`results/gpu_runs.json`: one spot H100 for 4.17 hours, at the list price, not an invoice). The runs of 1 January 2027 (step 7's v03 to v14 and step 8's new runs) cost $9.40 recorded and $9.85 for all trials. Not included: step 5's and step 6's few calls (not recorded, see those steps), a few direct calls I made to check caching, and the language model that acted as step 7's proposer. Step 8's oracle and do-nothing runs make no model calls.

## Lab checks

The course's success criteria for the whole lab.

- [ ] A measured noise band, and an ablation table that reports only changes that beat it, on both dev and sealed splits. Partly: the band is measured (step 2) and the dev ablation is in step 4, where no change beat it, so the table of changes that count is empty. The sealed split ran only the final harnesses (step 8), not each rung.
- [x] Before-and-after numbers for cache hit rate and cost per solved task. From naive to `b_offload` (step 4): cache hit rate 0 to 0 with Claude, because the route reports no cached tokens; cost per solved $0.0316 to $0.0275 counting all trials ($0.0290 to $0.0272 recorded), from one run each and without a noise band for cost. With `gpt-4o-mini`, a stable prefix took the cache hit rate from 0 to 19.3%.
- [x] A dev-to-test gap for the searched harness, with a sentence on whether it overfit. v06, the best of the 15 searched versions on dev, went from 70.0% on dev to 53.3% on sealed, a drop of 16.7 points, 0.6 points inside the 17.2-point band, so by the brief's test it did not overfit, though it came close; the hand-tuned `b_offload` dropped 6.7 points (step 8).
- [x] A list of harness code you deleted after the model swap, and why. Every feature of v06 (offloading, compaction, fix-it hints and its three hooks; `analysis.delete` in `results/step9_model_swap.json`), because on the open model none of them, and not the whole harness (1.1 points over the bare loop), moved the pass rate by more than the 17.2-point band. With the open model solving about 4 of 30 tasks, no run without a feature could have shown that it helped, so this list records "not shown to matter", not "shown to be useless" (step 9).

## Tests

`./run.sh test` runs the 72 tests in `tests/` that are marked `cpu`, the same ones CI runs. They use scripted models and cover the metrics and the step 3 audit, the shell's handling of Harbor's command time-out, the explore helper's log, the splits, each rung of the ladder, offloading, the to-do recitation, phase compaction, the read-only explore sub-agent, hints, skills, the search folder (a version's hooks, its traces, choosing the best version), step 9 (the ablations, the keep-or-delete rule at the band, the open model's band, the API model's effects, the server command, a dropped hook, resuming, retrying and restarting, GPU hours, incomplete jobs, the trace summary, and the smoke run against a scripted server), and the committed result files (no home paths, user names or local addresses; every search version kept; the step 8 drops and the private tasks' oracle).

## Results

Each file records the date, hardware, OS, Python version and package versions.

- `results/step1_splits.json`: the dev and sealed split sizes and the 10 private tasks.
- `results/step2_noise.json`: the six pass rates and the noise band at each setting.
- `results/step3_instrumented.json`: the metrics of the three default runs.
- `results/step3_job_audit.json`: every Harbor job, with errors by type and task, wall time, trials with no recorded usage, the main agent's tool calls by tool, cost recorded by Harbor next to cost for all trials, totals by step, and the prices the logged replies were charged at. It includes the two thrown-away rungs. It replaces the earlier `api_cost.json`, which held only Harbor's record. Since 1 January 2027 the sealed jobs of 31 December are named `sealed-b_offload` and `sealed-v02` (they were `sealed-tuned` and `sealed-searched`).
- `results/step4_ladder.json` and `results/step4_ladder-gpt-4o-mini.json`: the ladder with each model.
- `results/step5_tools.json`: tool definition sizes and the model's rewrite.
- `results/step6_skill.json`: the skill's sizes and the two-request check.
- `results/step7_search.json`: the model id, who proposed the versions, the noise band, the best version on dev, and each version's settings, `hooks.py`, the proposer's notes, score (with cost for all trials), solved tasks and stop reasons.
- `results/step8_private_oracle.json`: the private tasks solved by their reference solutions (all 10) and by doing nothing (none).
- `results/step8_sealed.json`: dev, sealed and private pass rates of the two harnesses, each run's solved tasks and cost, and the drops against the band. It replaces the 31 December file, which held `b_offload` and v02.
- `results/step9_model_swap.json`: the server and model, each ablation's settings, each job's pass rate, tokens, steps, cache hit rate, exceptions, retries, GPU hours, solved tasks and `trace_summary` (added after the run, see step 9), the band, the effects, the verdicts and the list to delete.
- `results/gpu_runs.json`: the rented machine behind step 9, its hours and cost.

The Harbor job folders, with every trial's trajectory, are in `outputs/` and the search versions in `search/`; both are ignored by git; step 9's job folders stayed on the GPU machine, which is deleted.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 23
- vLLM: https://github.com/vllm-project/vllm
- Harbor: https://github.com/laude-institute/harbor
- Terminal-Bench 2.0: https://github.com/laude-institute/terminal-bench
- GitHub MCP server: https://github.com/github/github-mcp-server
- Claude Code: https://code.claude.com/docs/en/overview
- Codex: https://github.com/openai/codex
