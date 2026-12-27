# Same as solution/shared.py: nothing to write in this file.
"""Settings the simulator steps share."""

from __future__ import annotations

import os

from .roofline import H100, QWEN3_8B

SMALL = os.environ.get("FLAB_SMALL") == "1"

MODEL = QWEN3_8B
HARDWARE = H100
N_REQUESTS = 200 if SMALL else 1500
SEEDS = (1,) if SMALL else (1, 2, 3)
# The arrival rate (requests per second) where the simulated H100 is busy but not drowning.
MAIN_RATE = 5.0
RATES = (3.0, 5.0, 7.0, 9.0)
