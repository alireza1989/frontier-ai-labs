# Same as solution/step6.py: nothing to write in this file.
"""Step 6: offloading. Measure Qwen3-30B-A3B's speed in llama.cpp as the expert weights of
more and more layers stay on the CPU.

Status: ran on 31 December 2026 on one H100 80 GB with 26 vCPUs (results/step6_offload.json);
README.md says what the numbers show.

Run with ./run.sh step6 on a Linux machine with an NVIDIA GPU (24 GB or more holds the whole
4-bit model) and the CUDA toolkit. `./run.sh step6 --plan` prints the commands.

1. Build llama.cpp at a pinned release with CUDA (offload.py), once; a few minutes.
2. Download Qwen's 4-bit GGUF of Qwen3-30B-A3B (Q4_K_M, 18.6 GB).
3. Run llama-bench once over N = 0, 8, ..., 48: with `-ngl 99 -ncmoe N`, all of the model is
   on the GPU except the expert weights of the first N of its 48 layers, which stay in CPU
   memory and run on the CPU. Each N gets a 512-token prompt test and a 128-token generation
   test, three times each.

Check (the course's): tokens/s should fall as N rises. The check uses generation, where
every token runs the experts of every layer. I expected prompt processing to fall less,
since llama.cpp can copy CPU weights to the GPU for a large batch; on the H100 it fell much
more (README.md).
"""

from __future__ import annotations

import argparse
import subprocess
import time

from flab import results_dir, write_result

from . import offload

OUT = results_dir(__package__)


def draw(gen: dict[int, float], prompt: dict[int, float], path) -> None:
    from flab import plot

    plot.use_style()
    fig, (left, right) = plot.plt.subplots(1, 2, figsize=(11, 4))
    for ax, data, title in ((left, gen, "Generation"), (right, prompt, "Prompt processing")):
        ns = sorted(data)
        ax.plot(ns, [data[n] for n in ns], marker="o")
        ax.set_xticks(ns)
        ax.set_xlabel(f"layers whose experts stay on the CPU (of {offload.LAYERS})")
        ax.set_ylabel("tokens per second")
        ax.set_ylim(0, None)
        ax.set_title(title)
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--plan", action="store_true", help="print the commands, run nothing")
    args = p.parse_args(argv)

    path = OUT / "step6_offload.json"
    binary = offload.bench_binary()
    if args.plan:
        print("configure:", " ".join(offload.configure_command(offload.cuda_arch())))
        model = f"<{offload.GGUF_REPO}/{offload.GGUF_FILE}>"
        print("bench:", " ".join(offload.bench_command(binary, model)))
        return 0
    if path.is_file():
        print(f"{path} exists, skipping (delete it to measure again)")
        return 0
    started = time.perf_counter()
    binary = offload.build()
    build_s = time.perf_counter() - started
    model = offload.download_model()
    cmd = offload.bench_command(binary, model)
    print("Running:", " ".join(cmd[:1] + ["-m", model.name] + cmd[3:]), flush=True)
    t0 = time.perf_counter()
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        print(out.stderr[-4000:])
        raise SystemExit(f"llama-bench exited with {out.returncode}")
    bench_s = time.perf_counter() - t0
    rows = offload.parse_bench(out.stdout)
    gen, prompt = offload.speeds(rows, "generate"), offload.speeds(rows, "prompt")

    print(f"\n{'N on CPU':>8} {'generate t/s':>13} {'prompt t/s':>11}")
    for n in sorted(gen):
        print(f"{n:>8} {gen[n]:>13.1f} {prompt.get(n, float('nan')):>11.1f}")
    falls = offload.falls_as_n_rises(gen)
    print(
        f"\nCheck {'passed' if falls else 'FAILED'}: generation speed falls as N rises "
        f"(no step up in N faster by more than 5%, and N = {max(gen)} slower than N = 0)."
    )
    result = {
        "step": "03-moe step6",
        "llama_cpp": {"tag": offload.LLAMA_TAG, "commit": offload.LLAMA_COMMIT},
        "model": {
            "repo": offload.GGUF_REPO,
            "revision": offload.GGUF_REVISION,
            "file": offload.GGUF_FILE,
        },
        "checks": {"generation_falls_as_n_rises": falls},
        "generate_tokens_per_s": {str(n): v for n, v in sorted(gen.items())},
        "prompt_tokens_per_s": {str(n): v for n, v in sorted(prompt.items())},
        "tests": rows,
        "command": ["llama-bench", "-m", offload.GGUF_FILE, *cmd[3:]],
        "build_s": build_s,
        "bench_s": bench_s,
    }
    print(f"Wrote {write_result(path, result)}")
    draw(gen, prompt, OUT / "step6_offload.png")
    return 0  # a failed check is a finding, written to the result file, not an error


if __name__ == "__main__":
    raise SystemExit(main())
