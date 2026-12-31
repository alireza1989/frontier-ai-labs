# Same as solution/nsys_target.py: nothing to write in this file.
"""What step 6 runs under Nsight Systems: the layer on every case, with NVTX ranges.

Step 6 starts this as `nsys profile ... python -m solution.nsys_target --out <file>`.
For each case it makes the inputs, runs the layer a few times untimed (warm-up), then runs
it --calls times inside an NVTX range "case:<name>". Each call has a "layer" range and one
range per op (qwen3_layer.region). profiling.attribute() reads them back.
"""

from __future__ import annotations

import argparse

from . import qwen3_layer, roofline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", required=True, help="name:batch:new:cached, comma-separated")
    parser.add_argument("--calls", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    import torch

    cases = []
    for item in args.cases.split(","):
        name, batch, new, cached = item.split(":")
        cases.append(roofline.Case(name, int(batch), int(new), int(cached)))
    layer = qwen3_layer.Qwen3Layer(roofline.load_shape(), "cuda")
    with torch.inference_mode():
        for case in cases:
            inputs = qwen3_layer.case_inputs(layer, case)
            for _ in range(args.warmup):
                layer.forward(**inputs)
            torch.cuda.synchronize()
            qwen3_layer.TRACE.add("nvtx")
            torch.cuda.nvtx.range_push(f"case:{case.name}")
            for _ in range(args.calls):
                layer.forward(**inputs)
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
            qwen3_layer.TRACE.discard("nvtx")
            del inputs
            torch.cuda.empty_cache()
            print(f"  ran {case.name} under nsys")


if __name__ == "__main__":
    main()
