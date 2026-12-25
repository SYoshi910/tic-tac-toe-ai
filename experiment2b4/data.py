"""Build and audit decision sets using the immutable 2B split."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from experiment2b.benchmark import datasets
from experiment2b.game import LINES
from experiment2b.minimax import solver
from experiment2b.split import FILE, SYMMETRIES, transform

SEED = 42
CACHE = Path(__file__).with_name("cache")
SPLITS = ("training", "validation_a", "validation_b")
CELLS = np.array([[transform(i, r, f) for i in range(9)]
                  for f in (False, True) for r in range(4)])
# Pull back cells and lines with the SAME permutation. Reverse stays fixed.
PERMS = np.column_stack((CELLS, 9 + np.array(SYMMETRIES), np.full(8, 17)))
POWERS = 3 ** np.arange(18, dtype=np.int64)
EMPTY = -2  # sentinel at occupied cells, outside the minimax range


def progress(label, done, total, start):
    elapsed = perf_counter() - start
    print(f"{label} {done:,}/{total:,} | elapsed {elapsed:.1f}s | "
          f"ETA {elapsed * (total-done) / done:.1f}s", flush=True)


@lru_cache(maxsize=1)
def reachable(mask):
    """DFS through legal prefixes. Either mode ends on the same completed line."""
    active = [sum(1 << c for c in line) for flag, line in zip(mask, LINES) if flag]
    seen = set()
    boards = []

    def visit(mine, theirs, ply):
        if (mine, theirs) in seen:
            return
        seen.add((mine, theirs))
        if any(theirs & line == line for line in active):
            return
        boards.append([int(bool(mine & (1 << i))) - int(bool(theirs & (1 << i)))
                       for i in range(9)])
        if ply == 7:  # Every descendant has fewer than two legal moves.
            return
        for i in range(9):
            bit = 1 << i
            if not (mine | theirs) & bit:
                visit(theirs, mine | bit, ply + 1)

    visit(0, 0, 0)
    return np.array(boards, dtype=np.int8)


def candidates(decisions):
    """Return parent indices, legal cells and 18-input afterstates."""
    parent, cell = np.nonzero(decisions[:, :9] == 0)
    inputs = decisions[parent].copy()
    inputs[np.arange(len(parent)), cell] = 1
    return parent, cell, inputs


def codes(inputs, canonical=True):
    # Unique base-3 integer for each signed input; minimum over the D4 orbit.
    shifted = inputs.astype(np.int64) + 1
    result = shifted @ POWERS
    if canonical:
        for perm in PERMS[1:]:
            result = np.minimum(result, shifted[:, perm] @ POWERS)
    return result


def keys(decisions):
    return set(codes(candidates(decisions)[2]))


def shuffled(config, rng):
    boards = reachable(config[:8])
    return np.column_stack((boards[rng.permutation(len(boards))],
                            np.tile(np.asarray(config, dtype=np.int8), (len(boards), 1))))


def generate(smoke=False):
    start = perf_counter()
    pools = datasets()
    familiar = pools["training"]
    unseen = pools["validation"]
    ntrain, nval = 200, 50
    if smoke:
        familiar, unseen = familiar[:4], unseen[:2]
        ntrain, nval = 8, 4
    # Independent deterministic permutations let us revisit each population
    # without keeping every configuration's full board space in memory.
    def population(index, config):
        return shuffled(config, np.random.default_rng([SEED, index]))

    held = []
    for i, config in enumerate(familiar):
        held.append(population(i, config)[:nval].copy())
        if (i+1) % 50 == 0:
            progress("Reserving A", i+1, len(familiar), start)
    validation = np.concatenate(held)
    forbidden = keys(validation)
    reserved = set(codes(validation))
    selected = {name: [] for name in SPLITS}
    counts = []
    all_configs = familiar + unseen
    stage = perf_counter()
    for i, config in enumerate(all_configs):
        rows = population(i, config)
        record = dict(rules=list(config), eligible=len(rows), training=0, validation_a=0, validation_b=0)
        if i < len(familiar):
            selected["validation_a"].append(held[i])
            record["validation_a"] = len(held[i])
            accepted = []
            for offset in range(nval, len(rows), 512):
                block = rows[offset:offset+512]
                parent, _, x = candidates(block)
                blocked = {p for p, key in zip(parent, codes(x)) if key in forbidden}
                for j, key in enumerate(codes(block)):
                    if j not in blocked and key not in reserved:
                        accepted.append(block[j])
                        if len(accepted) == ntrain:
                            break
                if len(accepted) == ntrain:
                    break
            record["training"] = len(accepted)
            selected["training"].append(np.array(accepted, dtype=np.int8).reshape(-1, 18))
        else:
            record["validation_b"] = len(rows[:nval])
            selected["validation_b"].append(rows[:nval].copy())
        counts.append(record)
        if (i+1) % 40 == 0 or i+1 == len(all_configs):
            progress("Sampling", i+1, len(all_configs), stage)

    data = {}
    stage = perf_counter()
    done = 0
    for name in SPLITS:
        labels = []
        for block in selected[name]:
            if not len(block):
                continue
            outcomes = solver(tuple(map(int, block[0, 9:])))
            targets = np.full((len(block), 9), EMPTY, dtype=np.int8)
            for j, row in enumerate(block):
                for cell, value in outcomes(row[:9], 1).items():
                    targets[j, cell] = value
            labels.append(targets)
            done += 1
            if done % 50 == 0:
                progress("Minimax labels", done, 2*len(familiar)+len(unseen), stage)
        data[name] = np.concatenate(selected[name])
        data[name+"_targets"] = np.concatenate(labels)
    info = audit(data)
    info.update(seed=SEED, smoke=smoke, seconds=perf_counter()-start, counts=counts,
                split_hash=split_hash(), version=1)
    return data, info


def split_hash():
    return hashlib.sha256(FILE.read_bytes()).hexdigest()


def audit(data):
    pools = datasets()
    summary = {}
    seen = set()
    for name in SPLITS:
        rows, y = data[name], data[name+"_targets"]
        allowed = set(pools["validation" if name == "validation_b" else "training"])
        configs = set(map(tuple, rows[:, 9:].tolist()))
        if not configs <= allowed:
            raise ValueError(f"Outside allowed rules in {name}")
        if len(set(codes(rows, False))) != len(rows):
            raise ValueError(f"Duplicate decisions in {name}")
        legal = rows[:, :9] == 0
        if (legal.sum(1) < 2).any() or not np.array_equal(y != EMPTY, legal) or not np.isin(y[legal], [-1,0,1]).all():
            raise ValueError(f"Invalid candidate targets in {name}")
        unique = keys(rows)
        if seen.intersection(unique):
            raise ValueError(f"Symmetry-equivalent afterstate leakage in {name}")
        seen.update(unique)
        summary[name] = dict(positions=len(rows), candidates=int(legal.sum()),
                             canonical_inputs=len(unique), configurations=len(configs))
    return dict(summary=summary, cross_split_afterstate_overlap=0)


def dataset(smoke=False, cache=CACHE):
    cache.mkdir(parents=True, exist_ok=True)
    stem = "smoke" if smoke else "full"
    path = cache / (stem+".npz")
    report = cache / (stem+".json")
    if path.exists() and report.exists():
        info = json.loads(report.read_text())
        if (info["split_hash"] != split_hash() or info["version"] != 1 or
                info["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()):
            raise ValueError("Cached data mismatch. Use a fresh cache directory.")
        with np.load(path, allow_pickle=False) as arrays:
            data = dict(arrays)
        if audit(data)["summary"] != info["summary"]:
            raise ValueError("Invalid cache summary")
    else:
        data, info = generate(smoke)
        np.savez_compressed(path, **data)
        info["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        report.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info["summary"]), "Zero cross-split afterstate overlap.", flush=True)
    return data, info


if __name__ == "__main__":
    dataset()
