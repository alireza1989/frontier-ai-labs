# Same as solution/mac_decode.py: nothing to write in this file.
"""Measure decode time per token against batch size on this Mac, with mlx-lm's BatchGenerator.

This is the check of the cost model that a laptop allows: the same model of a decode step,
pointed at the M1 Pro and a 4-bit Qwen3-1.7B instead of an H100 and Qwen3-8B.

Method: B prompts of `prompt_len` tokens go in together, and every sequence generates
`steps` tokens with no stop token, so all B stay alive for the whole run. The first calls
cover the prompts and are dropped. Each later call returns one token per sequence, and
(elapsed time over those calls) / (number of calls) is the TPOT at that batch size.
mlx-lm overlaps one step's graph building with the previous step's work, so single calls
vary, and only the mean over many calls means anything.
"""

from __future__ import annotations

import random
import time

from .agent_chat import filler


def prompts(tokenizer, batch: int, prompt_len: int) -> list[list[int]]:
    """`batch` different prompts of exactly `prompt_len` tokens."""
    out = []
    for i in range(batch):
        ids = tokenizer.encode(filler(random.Random(i), prompt_len))
        out.append(ids[:prompt_len])
    assert all(len(p) == prompt_len for p in out)
    return out


def measure_tpot(
    model, tokenizer, batch: int, prompt_len: int = 256, steps: int = 48, skip: int = 2
) -> float:
    """Seconds per decode step with `batch` sequences, measured over `steps - skip` calls."""
    from mlx_lm.generate import BatchGenerator

    gen = BatchGenerator(
        model,
        stop_tokens=None,
        completion_batch_size=batch,
        prefill_batch_size=batch,
        prefill_step_size=2048,
    )
    try:
        gen.insert(prompts(tokenizer, batch, prompt_len), [steps] * batch)
        calls, start = 0, None
        while True:
            responses = gen.next_generated()
            if not responses:
                break
            calls += 1
            if calls == skip:
                start = time.perf_counter()
            if len(responses) != batch:
                break  # a sequence finished: the batch is no longer B
        if start is None or calls <= skip:
            raise RuntimeError("the run ended before it could be timed")
        return (time.perf_counter() - start) / (calls - skip)
    finally:
        gen.close()


def matmul_peak_flops(sizes=(1024, 2048, 4096), repeats: int = 20) -> float:
    """The best FLOP/s that a float16 matrix multiply reaches on the GPU: a measured stand-in
    for the chip's peak, which I do not have from a datasheet I could check."""
    import mlx.core as mx

    best = 0.0
    for n in sizes:
        a = mx.random.normal((n, n)).astype(mx.float16)
        b = mx.random.normal((n, n)).astype(mx.float16)
        mx.eval(a, b, a @ b)
        t0 = time.perf_counter()
        for _ in range(repeats):
            mx.eval(a @ b)
        best = max(best, 2 * n**3 * repeats / (time.perf_counter() - t0))
    return best


def kernel_probe(rows=(1, 2, 4, 8, 16, 32), reps: int = 12) -> dict:
    """Time one 4-bit quantized matmul (group size 64) for a few weight shapes of the model, at
    1 to 32 input rows. Shows how the speed at which a kernel reads weights changes with the
    number of rows, which the roofline does not model. Weight sizes are bytes of 4-bit weights
    plus their scales and biases. The two small shapes (7 MB) fit in cache, so their GB/s is not
    a bandwidth; read them only as a change with the number of rows."""
    import mlx.core as mx

    shapes = {
        "output head, 151936 x 2048": (151936, 2048),
        "MLP up projection, 6144 x 2048": (6144, 2048),
    }
    out = {}
    for name, (n, k) in shapes.items():
        w = mx.random.normal((n, k)).astype(mx.float16)
        wq, scales, biases = mx.quantize(w, group_size=64, bits=4)
        mx.eval(wq, scales, biases)
        nbytes = wq.nbytes + scales.nbytes + biases.nbytes

        def call(x, wq=wq, scales=scales, biases=biases):
            return mx.quantized_matmul(x, wq, scales, biases, transpose=True, group_size=64, bits=4)

        per_row = {}
        for m in rows:
            x = mx.random.normal((m, k)).astype(mx.float16)
            mx.eval(x)
            for _ in range(3):
                mx.eval(call(x))
            t0 = time.perf_counter()
            for _ in range(reps):
                mx.eval(call(x))
            dt = (time.perf_counter() - t0) / reps
            per_row[str(m)] = {"microseconds": dt * 1e6, "gb_per_s": nbytes / dt / 1e9}
        out[name] = {"weight_bytes": nbytes, "rows": per_row}
    return out
