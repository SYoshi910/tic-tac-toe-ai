"""Read only the exact training data used by the archived 2B.4 run."""
import hashlib
import json
from pathlib import Path

import numpy as np

from experiment2b4.data import CACHE, SEED, SPLITS, audit, split_hash
from experiment2b4.evaluation import Decisions

REFERENCE = Path(__file__).resolve().parents[1] / "runs" / "2b4-full"


def read_data(cache=CACHE):
    # Never call the original dataset() helper: it generates data on a cache miss.
    source = cache / "full.npz"
    expected = json.loads((REFERENCE / "settings.json").read_text())["data"]
    if not source.is_file():
        raise FileNotFoundError(f"Restore the original 2B.4 cache at {source}. No data generated.")
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected["sha256"]:
        raise ValueError("2B.4 cache differs from the archived run")
    if split_hash() != expected["split_hash"]:
        raise ValueError("2B split changed")
    with np.load(source, allow_pickle=False) as f:
        data = dict(f)
    if audit(data)["summary"] != expected["summary"]:
        raise ValueError("2B.4 assignment or label mismatch")
    # Always use the original tie priorities, even with a custom training seed.
    sets = {s: Decisions(data[s], data[s+"_targets"], [SEED, 100+i])
            for i, s in enumerate(SPLITS)}
    return sets, {key: expected[key] for key in ("sha256", "split_hash")}


def groups(training):
    by_rule = {}
    for i, row in enumerate(training.rows):
        by_rule.setdefault(tuple(map(int, row[9:])), []).append(i)
    if len(by_rule) != 382 or any(len(v) != 200 for v in by_rule.values()):
        raise ValueError("Expected 382 groups of 200 decisions")
    return by_rule


def batches(by_rule, size, rng):
    if size <= 0:
        raise ValueError("Batch size must be positive")
    result = []
    for rule, indices in by_rule.items():
        order = rng.permutation(indices)
        for i in range(0, len(indices), size):
            result.append((rule, order[i:i+size]))
    rng.shuffle(result)
    return result


def gather(training, rule, indices):
    """Lay out all moves of each selected board consecutively."""
    if not np.all(training.rows[indices, 9:] == rule):
        raise ValueError("Mixed rules in one training batch")
    starts = training.offset[indices]
    counts = training.offset[indices+1] - starts
    # Map flattened candidate indices back into the original packed arrays.
    local_starts = counts.cumsum() - counts
    take = np.arange(counts.sum()) + np.repeat(starts - local_starts, counts)
    return training.x[take, :9], training.y[take], counts
