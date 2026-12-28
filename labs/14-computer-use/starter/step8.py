# Same as solution/step8.py: nothing to write in this file.
"""Step 8: label the fields.

Run with ./run.sh step8

For my synthetic pages the labels come from the values the pages were drawn from, so they are exact
and no hand labelling was done. The file `labels.json` has one entry per page: its kind and the
fields to extract. With your own pages, write this file by hand in the same format.
"""

from __future__ import annotations

import json
from pathlib import Path

from flab import results_dir, write_result

from . import docs

OUT = results_dir(__package__)


def main() -> None:
    truth = docs.make_truth()
    Path("labels.json").write_text(json.dumps(truth, indent=1))
    missing = [t["id"] for t in truth if not (Path("pages") / f"{t['id']}.png").exists()]
    fields = sum(len(t["fields"]) for t in truth)
    print(f"{len(truth)} pages, {fields} fields, {len(missing)} pages without an image")
    result = {
        "pages": len(truth),
        "fields": fields,
        "pages_without_image": missing,
        "labels_from": "the values the synthetic pages were drawn from (not hand labels)",
    }
    print(f"wrote {write_result(OUT / 'step8_labels.json', result)}")


if __name__ == "__main__":
    main()
