"""flab: small shared helpers for the frontier-ai-labs labs.

- flab.timing: time a function with warm-up and device sync.
- flab.results: write result files that record the environment they came from, and
  choose the folder they go to (`results_dir`).
- flab.seed: seed every random number generator a lab might use.
- flab.plot: one matplotlib style for every figure (needs matplotlib, so import it
  directly with `from flab import plot`).
"""

from flab.results import env_info, results_dir, write_result
from flab.seed import seed_everything
from flab.timing import Timing, sync, time_fn

__version__ = "0.1.0"
__all__ = [
    "Timing",
    "env_info",
    "results_dir",
    "seed_everything",
    "sync",
    "time_fn",
    "write_result",
]
