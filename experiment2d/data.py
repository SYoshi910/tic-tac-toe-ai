"""Only the three archived 2B.4 arrays are used. Never open the split or regenerate data."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

from experiment2b.game import validate
from experiment2b4.data import CACHE, SPLITS, candidates


@lru_cache(maxsize=1)
def archive():
    settings = Path(__file__).resolve().parents[1] / "runs/2b4-full/settings.json"
    expected = json.loads(settings.read_text(encoding="utf-8"))["data"]
    source = CACHE / "full.npz"
    if not source.is_file() or sha256(source.read_bytes()).hexdigest() != expected["sha256"]:
        raise ValueError("Missing or changed 2B.4 cache. Restore the original full.npz.")
    with np.load(source, allow_pickle=False) as files:
        data = {s: (files[s], files[s+"_targets"]) for s in SPLITS}
    for rows, labels in data.values():
        rows.flags.writeable = labels.flags.writeable = False
    return data


@lru_cache(maxsize=1)
def allowed():
    # Use only previously approved configurations. No test pool is needed.
    lookup = {}
    for split in ("training", "validation_b"):
        for rule in np.unique(archive()[split][0][:, 9:], axis=0):
            lookup[tuple(map(int, rule))] = split
    if len(lookup) != 442:
        raise ValueError("Unexpected 2B.4 configuration count")
    return lookup


def check_rules(rules):
    config = validate(rules)
    if config not in allowed():
        raise ValueError("Configuration locked: absent from approved 2B.4 data")
    return config


def examples(rules, size=50, rng=None):
    """Return board-relative afterstates, exact targets and move counts."""
    rule = check_rules(rules)
    rows, y = archive()[allowed()[rule]]
    indices = np.flatnonzero((rows[:, 9:] == rule).all(axis=1))
    if rng is not None:
        indices = rng.permutation(indices)
    selected = indices[:size]
    parent, cell, x = candidates(rows[selected])
    return (x[:, :9].astype(float), y[selected[parent], cell].astype(float),
            np.bincount(parent))
