# Same as solution/step1.py: nothing to write in this file.
"""Step 1: split the tasks before touching anything.

Run with ./run.sh step1 (free; downloads Terminal-Bench 2, about 50 MB, if needed). Writes
splits.json (30 dev and 30 sealed task names) and copies 10 private tasks into tasks/.

The sealed names are written now and nothing may run on them until step 8. Keep splits.json
as it is: the brief's check is that the sealed list was fixed before any run.
"""

from __future__ import annotations

from flab import results_dir, write_result

from . import bench, splits

OUT = results_dir(__package__)
LAB12_TASKS = splits.LAB.parents[1] / "labs" / "12-evaluation" / "tasks"


def main() -> None:
    dataset = bench.download_dataset()
    if not bench.SPLIT_FILE.exists():
        names = [d.name for d in dataset.iterdir() if d.is_dir()]
        dev, sealed = splits.split(names, bench.SEED, bench.N_TASKS)
        splits.write_splits(bench.SPLIT_FILE, dev, sealed)
        print(f"wrote {bench.SPLIT_FILE.name}: {len(dev)} dev, {len(sealed)} sealed")
    else:
        print(f"{bench.SPLIT_FILE.name} exists; leaving it as it is")
    private = []
    if LAB12_TASKS.exists():
        (splits.LAB / "tasks").mkdir(exist_ok=True)
        private = splits.copy_private_tasks(LAB12_TASKS, splits.LAB / "tasks")
    else:
        print("lab 12's tasks/ folder is not there; copy private tasks into tasks/ yourself")
    import json

    spec = json.loads(bench.SPLIT_FILE.read_text())
    assert not set(spec["dev"]) & set(spec["sealed"])
    result = {
        "dev": len(spec["dev"]),
        "sealed": len(spec["sealed"]),
        "overlap": 0,
        "private_tasks": private,
        "dataset": bench.DATASET,
    }
    print(f"wrote {write_result(OUT / 'step1_splits.json', result)}")


if __name__ == "__main__":
    main()
