# Model card: <name>

Status: template. Nothing in it has been measured yet. Fill every `TODO` from a committed result
file, and delete the sentences that do not apply. `./run.sh report` prints the numbers this card
asks for from results/ (train.json, serve.json, run.json, inspect.json and runs.json).

## Summary
TODO: one paragraph. The base model, what was done to it, and the headline result with its noise band.

## Data
- Distillation traces: TODO source, count, licence of the teacher's outputs.
- RL tasks: TODO (the SQL environment of lab 09, the maths set). How the held-out tasks were kept apart.
- What was not used: TODO.

## Recipe
TODO: the configs in `configs/`, the commit of this repository, seeds, GPU type and GPU-hours per stage.

## Results
| Suite | Base | Trained | API baseline | Noise band |
|---|---|---|---|---|
| SQL held-out | TODO | TODO | TODO | TODO |
| Private tasks | TODO | TODO | TODO | TODO |
| Terminal-Bench subset | TODO | TODO | TODO | TODO |

TODO: does the trained model beat its base by more than the noise band? Say yes or no.

## Serving
TODO: the latency target written before measuring, the concurrency, the measured time to first token and time per output token, throughput, cost per million tokens, and the roofline estimate beside them.

## Known failures
TODO: tasks and behaviours that fail, with examples.

## Safety checks
TODO: forgetting suite, evaluation awareness, injection detection, and what the probes found against the base.

## Cost
TODO: GPU-hours, dollars of GPU, dollars of API, dollars per resolved task.

## Intended use and limits
TODO.
