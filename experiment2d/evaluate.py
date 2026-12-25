"""Evaluate a 2D checkpoint without updates. Defaults to all 442 permitted rules."""
import os
if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import argparse
import json
from pathlib import Path
import numpy as np

from .storage import read_model, fixtures
from .evaluation import evaluate
from .timing import benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--folded", action="store_true")
    parser.add_argument("--skip-timing", action="store_true")
    args = parser.parse_args()
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            net, state = read_model(args.checkpoint)
            config = state["settings"]
            sets = fixtures()
            args.output.mkdir(parents=True, exist_ok=False)
            (args.output/"source.json").write_text(json.dumps(dict(
                source=str(args.checkpoint.resolve()), settings=config, epoch=state["epoch"],
                completed_batches=state["cursor"], monitoring=args.monitor,
                folded=args.folded), indent=2), encoding="utf-8")
            evaluate(net, sets, state["epoch"], config["penalty"], args.output,
                     full=not args.monitor, folded=args.folded, smoke=config["smoke"])
            if not args.skip_timing:
                benchmark(net, sets, args.output)
    except (ValueError, OSError, FloatingPointError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
