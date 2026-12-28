# Same as solution/shared.py: nothing to write in this file.
"""Paths the steps share."""

from __future__ import annotations

import os
from pathlib import Path

SMALL = os.environ.get("FLAB_SMALL") == "1"
LAB = Path(__file__).resolve().parents[1]
OUTPUTS = LAB / "outputs"  # downloads and Harbor job folders, ignored by git
