"""Read-only 2B.4 fixtures and durable 2D checkpoint files."""
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from experiment2b4.evaluation import Decisions
from experiment2b4.data import SEED, SPLITS, keys
from experiment2c2.data import batches, groups, gather
from .data import CACHE, archive, allowed
from .model import Hypernetwork, finite

BUDGETS = (50, 89, 100, 250, 500, 1000, 2500, 5000)


def fixtures():
    """Check symmetry-aware isolation using only the approved cached arrays."""
    sets, seen = {}, set()
    for i, s in enumerate(SPLITS):
        rows, targets = archive()[s]
        codes = keys(rows)
        if not seen.isdisjoint(codes):
            raise ValueError(f"Afterstate leakage in {s}")
        seen.update(codes)
        sets[s] = Decisions(rows, targets, [SEED, 100+i])
    return sets


def monitoring_rules():
    # Fixed independent subset, sampling pairs so mode comparisons are matched.
    rng = np.random.default_rng(42)
    chosen = set()
    for split, count in (("training", 8), ("validation_b", 4)):
        rules = sorted(c for c, pool in allowed().items() if pool == split and not c[-1])
        for index in rng.choice(len(rules), count, replace=False):
            chosen.update((rules[index], rules[index][:8]+(1,)))
    return chosen


def epoch_plan(by_rule, rng):
    order = batches(by_rule, 50, rng)
    budgets = 50 * np.exp(rng.uniform(0, np.log(100), len(order)))
    return [(c, ids, float(b)) for (c, ids), b in zip(order, budgets)]


def cache_hash():
    return sha256((CACHE/"full.npz").read_bytes()).hexdigest()


def save_model(path, model, state):
    arrays = {"state": json.dumps(state, allow_nan=False)}
    for name, (w, b) in model.params.items():
        arrays[name+"_W"], arrays[name+"_b"] = w, b
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as f:
        np.savez(f, **arrays)
    os.replace(f.name, path)


def read_model(path):
    with np.load(path, allow_pickle=False) as saved:
        state = json.loads(str(saved["state"]))
        settings = state["settings"]
        if settings["experiment"] != "2D" or settings["dataset"] != cache_hash():
            raise ValueError("Checkpoint or dataset mismatch")
        model = Hypernetwork(settings["seed"])
        for name, layer in model.params.items():
            for dest, suffix in zip(layer, ("_W", "_b")):
                src = saved[name+suffix]
                if src.shape != dest.shape:
                    raise ValueError(f"Checkpoint shape mismatch at {name}")
                finite(name, src)
                dest[:] = src
    return model, state


def write_csv(path, rows):
    if not rows:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False,
                                     suffix=".tmp", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    try:
        os.replace(f.name, path)
    except PermissionError:
        alt = Path(f.name).with_suffix(".csv")
        os.replace(f.name, alt)
        print(f"{path} locked. Wrote {alt}", flush=True)
