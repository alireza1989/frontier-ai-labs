# Same as solution/step1.py: nothing to write in this file.
"""Step 1: install LeRobot, print what it sees, and download and decode PushT.

Run with ./run.sh step1 (about 1 minute; downloads the 44 MB PushT dataset and ResNet-18
weights). Writes step1_install.json.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from flab import results_dir, write_result

OUT = results_dir(__package__)
DATASET = "lerobot/pusht"


def main() -> None:
    info = subprocess.run(
        [str(Path(sys.executable).with_name("lerobot-info"))], capture_output=True, text=True
    ).stdout
    print(info)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(DATASET, video_backend="pyav")
    sample = ds[0]
    shapes = {k: list(v.shape) for k, v in sample.items() if hasattr(v, "shape")}
    print(f"{ds.num_episodes} episodes, {ds.num_frames} frames at {ds.fps} frames per second")
    print("one sample:", shapes)

    result = {
        "lerobot_info": [line.strip("- ") for line in info.splitlines() if line.startswith("- ")],
        "dataset": DATASET,
        "episodes": ds.num_episodes,
        "frames": ds.num_frames,
        "fps": ds.fps,
        "video_decoder": "pyav (torchcodec finds no FFmpeg on this Mac; lerobot falls back to it)",
        "sample_shapes": shapes,
        "image_range": [
            float(sample["observation.image"].min()),
            float(sample["observation.image"].max()),
        ],
    }
    print(f"wrote {write_result(OUT / 'step1_install.json', result)}")


if __name__ == "__main__":
    main()
