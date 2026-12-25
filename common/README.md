# flab

Small helpers that every lab in this repo shares. Each lab installs it from this folder (see `[tool.uv.sources]` in a lab's `pyproject.toml`), so there is nothing to publish.

| Module | What it does |
|---|---|
| `flab.timing` | `time_fn(fn, warmup=3, repeats=10, device="cuda")` runs `fn` a few times untimed, then times it, waiting for the GPU (or MPS, or MLX) to finish before each clock stop. `sync(device)` does just the waiting. |
| `flab.results` | `write_result(path, result)` writes your numbers to JSON with the date, hardware, OS, Python version, git commit and every installed package version. It records no hostname, user name or home path, because result files are public. `results_dir(__package__)` says where a step writes: `results/` for a full run of the solution, `outputs/` (gitignored) for starter code or a run with `FLAB_SMALL=1`. |
| `flab.seed` | `seed_everything(seed)` seeds Python, NumPy, PyTorch (CPU, CUDA and MPS) and MLX, whichever are installed. |
| `flab.plot` | `use_style()` sets one matplotlib style and colour order for every figure; `save(fig, path)` writes a PNG. Needs matplotlib. |

Example:

```python
from flab import seed_everything, time_fn, write_result

seed_everything(0)
timing = time_fn(lambda: sum(range(1_000_000)), warmup=2, repeats=5)
write_result("results/sum.json", {"what": "sum of a million ints", **timing.summary()})
```

## Tests

```bash
cd common
uv run pytest      # creates .venv on first run, then runs tests/
```

The tests use only the CPU and need no network. They do not cover the CUDA, MPS and MLX branches of `sync()`; the labs that use those devices exercise them.
