"""Generate a reproducible split of whole symmetry groups."""
from itertools import product
import json
from pathlib import Path
import random

from .game import LABELS, LINES

FILE = Path(__file__).with_name("split.json")
COUNTS = {"training": 45, "validation": 10, "test": 10}
MASKS = set(product((0, 1), repeat=8)) - {(0,) * 8}


def transform(cell, rotations, reflect):
    row, col = divmod(cell, 3)
    if reflect:
        col = 2 - col
    for _ in range(rotations):
        row, col = col, 2 - row
    return 3 * row + col


def permutations():
    # Each symmetry moves whole lines to other lines. Ignore cell order.
    indices = {frozenset(line): i for i, line in enumerate(LINES)}
    for reflect in (False, True):
        for rotations in range(4):
            yield tuple(indices[frozenset(transform(c, rotations, reflect) for c in line)]
                        for line in LINES)


SYMMETRIES = tuple(permutations())


def orbit(mask):
    return {tuple(mask[i] for i in permutation) for permutation in SYMMETRIES}


def generate(seed=42):
    representatives = sorted({min(orbit(mask)) for mask in MASKS})
    if len(representatives) != sum(COUNTS.values()):
        raise ValueError(f"Unexpected group count: {len(representatives)}")
    random.Random(seed).shuffle(representatives)
    groups = {}
    start = 0
    for name, count in COUNTS.items():
        groups[name] = []
        for key in representatives[start:start + count]:
            configs = [mask + (mode,) for mask in sorted(orbit(key)) for mode in (0, 1)]
            groups[name].append(configs)
        start += count
    return groups


def verify(groups):
    if set(groups) != set(COUNTS):
        raise ValueError("Expected training, validation and test")
    membership = {}
    for name, count in COUNTS.items():
        if len(groups[name]) != count:
            raise ValueError(f"Wrong group count for {name}")
        for group in groups[name]:
            if not group:
                raise ValueError("Empty symmetry group")
            expected = {m + (mode,) for m in orbit(group[0][:8]) for mode in (0, 1)}
            if set(group) != expected or len(group) != len(expected):
                raise ValueError("Incomplete or mixed symmetry group")
            for config in group:
                if config in membership:
                    raise ValueError(f"Duplicate configuration: {config}")
                membership[config] = name
    if set(membership) != {m + (mode,) for m in MASKS for mode in (0, 1)}:
        raise ValueError("Configuration coverage mismatch")
    return membership


def load():
    data = json.loads(FILE.read_text(encoding="utf-8"))
    groups = {name: [[tuple(c) for c in group] for group in dataset]
              for name, dataset in data["groups"].items()}
    return verify(groups)


if __name__ == "__main__":
    groups = generate()
    verify(groups)
    # One compact row per group, with each configuration in input order.
    data = {"seed": 42, "inputs": LABELS, "groups": groups}
    import re
    text = json.dumps(data, indent=2)
    text = re.sub(r"\[\s*[01](?:,\s*[01]){8}\s*\]",
                  lambda match: json.dumps(json.loads(match.group())), text)
    FILE.write_text(text + "\n", encoding="utf-8")
    membership = load()
    for name, count in COUNTS.items():
        print(name, count, "groups,", list(membership.values()).count(name), "configurations")
    print("All 510 configurations verified. No symmetry overlap.")
