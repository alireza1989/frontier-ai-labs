# Same as solution/dreamer_train.py: nothing to write in this file.
"""Start DreamerV3's own training script, dreamerv3/main.py, with one extra logger output.

Step 8 runs this as a separate process (`python -m solution.dreamer_train <flags>`), so
that it can stop training at a time limit. The flags go to DreamerV3 unchanged. The only
change to DreamerV3 is that `make_logger` gets one more output, `NpzVideoOutput`, which
saves the open-loop report videos losslessly (see dreamer.py). main() looks up
`make_logger` when it runs, so replacing the module's function is enough.
"""

from __future__ import annotations

import sys

from . import dreamer


def main(argv: list[str]) -> None:
    code = dreamer.fetch_code()
    sys.path.insert(0, str(code))
    import dreamerv3.main as dreamer_main

    original = dreamer_main.make_logger

    def make_logger(config):
        logger = original(config)
        logger.outputs.append(dreamer.NpzVideoOutput(config.logdir))
        return logger

    dreamer_main.make_logger = make_logger
    dreamer_main.main(argv)


if __name__ == "__main__":
    main(sys.argv[1:])
