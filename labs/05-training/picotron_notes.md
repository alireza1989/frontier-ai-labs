# Reading picotron: where DP, TP and PP communicate

These are my notes for step 2 of lab 05. [picotron](https://github.com/huggingface/picotron) is Hugging Face's teaching implementation of 4D parallelism, a few hundred lines per strategy. I read it at commit [59714b1](https://github.com/huggingface/picotron/tree/59714b1bf25541dbeb6f5a721ed15f6d0768e786), and every link below points at that commit.

Reading alone doesn't show which calls really happen, how often or with what sizes, so step 2 also runs picotron's CPU example under each layout and records every `torch.distributed` call each process makes (`solution/picotron_launch.py`). Each record has the training step, whether it came from the forward pass, the backward pass or the optimizer step, the line of picotron's code that made it and the two lines that called that, and the tensor shapes. The numbers below come from that run, in `results/step2_communication.json`. The model is SmolLM-360M's shape cut to 4 layers: hidden size 960, 16 query heads and 4 key-value heads of 60, an MLP of 2,560 and a vocabulary of 49,152. (SmolLM-360M itself has 15 and 5 heads of 64; picotron's config template uses 16 and 4, which split evenly over 2 ranks.) Each step has 2 micro-batches of 4 sequences of 128 tokens per data-parallel rank, and training runs in float32 on the gloo backend.

All four layouts trained 3 steps. Their losses started between 10.88 and 10.98, close to ln 49,152 = 10.80, which is what random weights should give, and fell to between 9.32 and 9.71 by the third step. The tables below are for training step 2, because step 1 also does one-off work. Sizes are in bytes of float32. The wall-clock times on my Mac say nothing about GPUs, so I leave them out.

## One grid of ranks

[`process_group_manager.py` lines 13 to 23](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/process_group_manager.py#L13-L23) puts all ranks in one grid of shape (DP, PP, CP, TP) and reads each rank's coordinates from its position. TP is the last, fastest-changing axis, so the ranks of a TP group are neighbours: with DP=2, PP=2 and TP=2, the TP groups are {0, 1}, {2, 3}, {4, 5} and {6, 7}, the pipeline pairs are {0, 2}, {1, 3}, {4, 6} and {5, 7}, and the data-parallel pairs are {0, 4}, {1, 5}, {2, 6} and {3, 7}. On a real node that keeps TP, which communicates most, between GPUs that sit next to each other. Each axis gets its own process group, plus combined ones like `cp_dp_group` for gradients, which are averaged over both CP and DP.

[`train.py` lines 174 to 193](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/train.py#L174-L193) applies the strategies in a fixed order. On the meta device (no memory yet), TP swaps each linear layer for a split one, then PP keeps only this stage's layers. Then the weights are allocated and initialised, and last DP wraps the whole thing. So DP sees a model that is already split by TP and PP, and averages each rank's gradients only with the ranks that hold the same piece.

## Data parallelism

**Where it communicates:** only in the backward pass, once per gradient bucket, and only on the last micro-batch of a step.

The forward pass of a DP rank has no communication at all; each rank runs the full model on its own micro-batches. picotron's DP is [`DataParallelBucket`](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/data_parallel/data_parallel.py#L62-L85), and its work happens in hooks:

- [Lines 108 to 116](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/data_parallel/data_parallel.py#L108-L116) hook each parameter's gradient accumulator, the autograd node that runs when that parameter's gradient is ready.
- The hook ([lines 122 to 143](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/data_parallel/data_parallel.py#L122-L143)) adds the gradient into `param.main_grad`, an FP32 buffer, and marks the parameter ready.
- [`bucket.py` lines 84 to 121](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/data_parallel/bucket.py#L84-L121) packs the parameters into buckets of up to 25 MB, in model order, and each parameter's `main_grad` is a view into its bucket's one flat tensor.
- When every parameter in a bucket is ready, [`Bucket.sync_gradient`](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/data_parallel/bucket.py#L25-L31) divides the bucket by the group size and starts an asynchronous all-reduce on it. Because the backward pass reaches the last layers first, the last bucket goes first, while the earlier layers are still computing their gradients. That is the overlap of communication with compute that DDP is built on.
- A callback at the end of the backward pass ([lines 153 to 165](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/data_parallel/data_parallel.py#L153-L165)) waits for every bucket's all-reduce and copies `main_grad` into `param.grad` for the optimizer.

With gradient accumulation, there is no point averaging after every micro-batch. [`train.py` line 41](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/train.py#L41) sets `require_backward_grad_sync` only for the last one, and the hook skips marking parameters ready until then.

In the trace, with DP=2 and all 4 layers on each rank, rank 0 makes no call at all in the forward pass. In the backward pass it makes 11 all-reduces, all from `bucket.py` line 31: one per bucket, not two, so only one of the two micro-batches synchronises, as line 41 above says it should:

| Bucket | Floats | Bytes | Calls |
|---|---|---|---|
| The output projection, and last the embedding (each 49,152 × 960, bigger than the 25 MB cap, so alone in a bucket) | 47,185,920 | 188,743,680 | 2 |
| The final norm alone (picotron registers it after the output projection, whose bucket is already over the cap) | 960 | 3,840 | 1 |
| The 4 decoder layers, in 8 buckets that don't follow layer boundaries | 2.5 to 6.3 million | 9.8 to 25.2 million | 8 |

Together the 11 buckets hold 133,087,680 floats, which is every parameter of this model: 47,185,920 each for the embedding and the output projection, 9,678,720 for each of the 4 layers, and 960 for the final norm. So every gradient is averaged exactly once per step. The sizes are what you get by filling 25 MB buckets in the order picotron's model registers its parameters: the embedding; then, for each layer, its two norms, q, k, v, the attention output, up, gate and down; then the output projection; then the final norm. The calls come in the reverse of that order: the output projection's first, since its gradient is computed first, then the final norm's, then the decoder layers' from the last layer back, and the embedding's last. The 4-byte all-reduce of the loss comes after the backward pass.

One more all-reduce per step happens outside the model: [`average_loss_across_dp_cp_ranks`](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/utils.py#L94-L99) averages one number, the loss, over the DP ranks, only so that the log line shows the loss of the whole batch. It doesn't affect training.

## Tensor parallelism

**Where it communicates:** in both passes, inside every attention block and MLP, on activations rather than weights.

[`tensor_parallel.py` lines 35 to 50](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/tensor_parallel/tensor_parallel.py#L35-L50) swaps layers in place: q, k, v, the MLP's gate and up projections are split by output columns; attention's output projection and the MLP's down projection are split by input rows; the embedding is split by vocabulary; and the final projection to the vocabulary is split by columns. Each rank then holds 8 of the 16 query heads and 2 of the 4 key-value heads ([`model.py` lines 95 to 98](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/model.py#L95-L98)), and half of the MLP's hidden units.

The communication is in four small autograd functions in [`tp_communications.py`](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/tensor_parallel/tp_communications.py), which follow the f and g operators of the Megatron-LM paper:

- **Column-parallel layers** (q, k, v, gate, up) start with [`CopyToModelParallelRegion`](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/tensor_parallel/tp_communications.py#L19-L33): nothing in the forward pass, since every rank already has the full input; an all-reduce in the backward pass, because each rank computes only its share of the gradient with respect to that input.
- **Row-parallel layers** (attention output, MLP down) end with [`ReduceFromModelParallelRegion`](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/tensor_parallel/tp_communications.py#L35-L49) ([used here](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/tensor_parallel/tensor_parallel.py#L184-L189)): each rank's output is a partial sum, so the forward pass all-reduces it; the backward pass does nothing.
- **The embedding** looks up only the tokens in its half of the vocabulary, writes zeros for the rest, and all-reduces the result in the forward pass ([lines 246 to 271](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/tensor_parallel/tensor_parallel.py#L246-L271)).
- **The final projection** gathers each rank's half of the logits with an all-gather ([`GatherFromModelParallelRegion`](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/tensor_parallel/tp_communications.py#L51-L72)), so the loss is computed on the full vocabulary. Its backward pass just keeps its own half of the gradient.

So each transformer layer all-reduces its activations twice in the forward pass, after attention and after the MLP. Every one of those is a full (micro-batch, sequence, hidden) tensor, and the next layer can't start until it arrives. That is why TP is kept inside a node.

In the trace, with TP=2, rank 0 makes these calls in one training step of 2 micro-batches. Every all-reduce is one (4, 128, 960) float32 tensor, 1,966,080 bytes, in a group of 2:

| Phase | Call | Where | Count |
|---|---|---|---|
| forward | all-reduce | the embedding (`tensor_parallel.py` line 270) | 2 |
| forward | all-reduce | attention's output projection (`model.py` line 161) | 8 |
| forward | all-reduce | the MLP's down projection (`model.py` line 186) | 8 |
| forward | all-gather | the logits, (4, 128, 24,576) per rank, 50,331,648 bytes | 2 |
| backward | all-reduce | `CopyToModelParallelRegion.backward` (`tp_communications.py` line 32) | 42 |

The forward pass matches the reading: one all-reduce per micro-batch for the embedding, two per layer, and the all-gather of the logits. The backward pass has more than I expected at first: 42 is 21 per micro-batch, which is 5 per layer (q, k, v, gate and up each all-reduce the gradient of their shared input on their own) plus 1 for the output projection. Adding up five all-reduced tensors gives the same result as all-reducing their sum once, so picotron sends 5 tensors per layer where 2 would do. Megatron-LM fuses q, k and v into one layer (`linear_qkv` in [megatron/core/transformer/attention.py](https://github.com/NVIDIA/Megatron-LM/blob/30968f9bbd225ba6d1aeeeb0ee060de394b23083/megatron/core/transformer/attention.py)) and gate and up into another (`linear_fc1`, twice as wide for a gated MLP, in [megatron/core/transformer/mlp.py](https://github.com/NVIDIA/Megatron-LM/blob/30968f9bbd225ba6d1aeeeb0ee060de394b23083/megatron/core/transformer/mlp.py)), so it needs 2 per layer. picotron keeps them separate, which is easier to read.

In one step, a TP rank all-reduces 60 activation tensors of 2 MB, about 118 MB, and all-gathers 2 of 50 MB. A DP rank all-reduces its whole gradient once, 532 MB, but in big pieces and overlapped with the backward pass. TP's traffic sits on the critical path: every layer waits for its all-reduce before the next one starts.

`tp_communications.py` also has [`LinearWithAsyncAllReduce`](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/tensor_parallel/tp_communications.py#L74-L101), which starts the backward all-reduce of the input gradient before computing the weight gradient, so the two overlap. `ColumnParallelLinear` only uses it when built with `async_all_reduce=True`, and `apply_tensor_parallel` never passes that, so this run doesn't use it. The trace agrees: every backward all-reduce comes from line 32, none from line 95.

## Pipeline parallelism

**Where it communicates:** between neighbouring stages only, with point-to-point sends and receives of one activation tensor (forward) or one gradient tensor (backward) per micro-batch.

[`PipelineParallel`](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/pipeline_parallel/pipeline_parallel.py#L13-L25) keeps a contiguous slice of the decoder layers ([`distribute_layers`](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/pipeline_parallel/pipeline_parallel.py#L42-L51)); with 4 layers and 2 stages, stage 0 has layers 0 and 1 and stage 1 has layers 2 and 3. Only the first stage keeps the embedding and only the last keeps the final norm and projection, so only the last stage computes a loss.

Stages talk through [`pipeline_communicate`](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/pipeline_parallel/pp_communications.py#L8-L32) and [`bidirectional_pipeline_communicate`](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/pipeline_parallel/pp_communications.py#L34-L46), which wrap `isend` and `irecv` in `batch_isend_irecv` and wait for them. The receiving side has to allocate a buffer of the right shape before the data arrives, which is why the schedule passes `tensor_shapes` around: (micro-batch, sequence, hidden), the same for every message.

The schedule I ran is 1F1B, [`train_step_pipeline_1f1b`](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/pipeline_parallel/pipeline_parallel.py#L129-L222):

- **Warm-up** ([lines 166 to 179](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/pipeline_parallel/pipeline_parallel.py#L166-L179)): stage r runs PP − r − 1 forward passes before its first backward pass ([line 147](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/pipeline_parallel/pipeline_parallel.py#L147)). With 2 stages, stage 0 runs one and the last stage none.
- **Steady state** ([lines 189 to 209](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/pipeline_parallel/pipeline_parallel.py#L189-L209)): one forward, one backward. A stage sends one way and receives the other way in the same `batch_isend_irecv` (`send_fwd_recv_bwd`, `send_bwd_recv_fwd`). Two neighbours that each have something to send can then post both transfers at once, instead of each waiting for the other to receive first.
- **Cool-down** ([lines 211 to 220](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/pipeline_parallel/pipeline_parallel.py#L211-L220)): the backward passes left over from the warm-up.

The backward pass of a stage is [`PipelineParallel.backward`](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/pipeline_parallel/pipeline_parallel.py#L65-L75): `torch.autograd.backward` on its stored output with the gradient that came from the next stage, which leaves the gradient of its input to send back.

In the trace, with PP=2, each stage makes exactly three transfers per step, every tensor (4, 128, 960), 1,966,080 bytes. In order:

| Stage 0 (rank 0) | Stage 1 (rank 1) |
|---|---|
| warm-up: send micro-batch 1's activations ([line 169](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/pipeline_parallel/pipeline_parallel.py#L169)) | receive micro-batch 1's activations ([line 183](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/pipeline_parallel/pipeline_parallel.py#L183)) |
| steady state: send micro-batch 2's activations and receive micro-batch 1's gradient, together ([line 192](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/pipeline_parallel/pipeline_parallel.py#L192)) | after the backward pass of micro-batch 1: send its gradient and receive micro-batch 2's activations, together ([line 209](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/pipeline_parallel/pipeline_parallel.py#L209)) |
| cool-down: receive micro-batch 2's gradient ([line 218](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/pipeline_parallel/pipeline_parallel.py#L218)) | send micro-batch 2's gradient ([line 207](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/pipeline_parallel/pipeline_parallel.py#L207)) |

So 4 tensors cross the boundary per step, 2 each way, about 8 MB in all: far less than TP's 118 MB. The price is time, not bytes: stage 1 can't start until stage 0 has finished a micro-batch, and stage 0 waits at the end for the last gradients. The usual estimate of that idle time for 1F1B, (stages − 1) / (micro-batches + stages − 1), is a third of the step with 2 stages and 2 micro-batches. I didn't measure it here. The transfers are labelled "between" in the trace, because they happen outside both the model's forward call and its backward call. Only stage 1 all-reduces the loss.

## All three at once

With DP=2, TP=2 and PP=2 on 8 processes, rank 0 (data-parallel replica 0, stage 0, TP rank 0) does all three kinds of communication in one step:

- TP all-reduces within {0, 1}: 2 for the embedding, 8 after attention and the MLP of its 2 layers, and 20 in the backward pass (2 layers × 5 × 2 micro-batches). No all-gather of the logits, which happens on the last stage.
- Pipeline transfers with rank 2, the same three as in the PP run.
- 3 gradient all-reduces with rank 4, its data-parallel twin: buckets of 3.7, 6.0 and 23.6 million floats. The largest is its half of the embedding (24,576 × 960), split by TP.

Rank 2 (stage 1) has 22 backward TP all-reduces (its 2 layers, plus the output projection), the 2 all-gathers of the logits, its 3 transfers with rank 0, its 3 gradient buckets, and the loss all-reduce with its data-parallel twin, rank 6. The peers match the grid in the first section.

With DP and PP together, the gradient all-reduce must wait until a stage has run the backward pass of its last micro-batch, which in 1F1B happens at a different point on each stage: in the steady state for the last stage ([lines 199 to 201](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/pipeline_parallel/pipeline_parallel.py#L199-L201)) and in the cool-down for the others ([lines 213 to 215](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/pipeline_parallel/pipeline_parallel.py#L213-L215)).

## What I changed to run it, and what I didn't read

picotron's own install and its CPU example don't work as written on a Mac with today's packages. NOTES.md lists the six fixes. None edits picotron's files, and none changes what it sends or when: the nearest one makes `torch.cuda.synchronize()`, which picotron calls after each pipeline transfer has already finished, do nothing on a machine without CUDA.

I didn't run or read closely: context parallelism (ring attention in `context_parallel/`), the all-forward-all-backward pipeline schedule (`train_step_pipeline_afab`), `DataParallelNaive`, the asynchronous TP all-reduce, and checkpoint saving. The runs are on one machine with gloo over local sockets, so their timings say nothing about GPUs and NVLink; only the pattern of calls carries over.
