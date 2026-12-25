"""Paired Experiment 2B runs. No training starts on import."""
import argparse
import csv
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

# Avoid a thread pool per tiny matrix multiply on desktop BLAS installations.
if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np

from .benchmark import Benchmark, datasets
from .network import ARCH, DECAY, Network, epsilon, train_game
from .split import FILE


def plan(seed, total):
    configs = datasets()["training"]
    rng = np.random.default_rng([seed, 10])
    ids = rng.integers(len(configs), size=total)
    sides = np.repeat([1, -1], total // 2)
    rng.shuffle(sides)
    return [(configs[i], int(side)) for i, side in zip(ids, sides)]


def settings(seed, smoke):
    return dict(seed=seed, games=20 if smoke else 200000,
                evaluation=5 if smoke else 5000, checkpoint=10 if smoke else 20000,
                positions=24, pairs=4, schedule=[list(p) for p in DECAY],
                split_sha256=hashlib.sha256(FILE.read_bytes()).hexdigest(),
                architectures={k: [18, *v, 1] for k, v in ARCH.items()},
                gamma=0.8, learning_rate=0.1, numpy=np.__version__)


def write_metrics(folder, rows):
    # A reader (e.g. Excel) may prevent Windows from replacing the CSV.
    # Never reuse a previous interrupted run's temporary file.
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, prefix=".metrics-",
                                     newline="", encoding="utf-8", delete=False) as file:
        temp = Path(file.name)
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for delay in (0, .05, .15, .3):
        time.sleep(delay)
        try:
            temp.replace(folder / "metrics.csv")
            return
        except PermissionError:
            continue
    # The unique file already contains the complete history. Publish it under
    # a fresh name and retry the standard filename at the next measurement.
    backup = folder / f"metrics-{rows[-1]['game']:06d}-{temp.name[9:]}.csv"
    try:
        temp.rename(backup)
    except PermissionError:
        backup = temp
    print(f"metrics.csv locked. Saved all metrics in {backup}. Continuing.", flush=True)


def checkpoint(folder, models, opponents, state):
    # Publish the directory only after both .npz files and the run state exist.
    temp = Path(tempfile.mkdtemp(dir=folder, prefix=".saving-"))
    state["rng"] = {}
    for key, net in models.items():
        net.save(temp / f"{key}.npz")
        state["rng"][key] = [net.rng.bit_generator.state, opponents[key].bit_generator.state]
    (temp / "state.json").write_text(json.dumps(state, allow_nan=False), encoding="utf-8")
    temp.rename(folder / f"checkpoint_{state['completed']:06d}")


def restore(folder, models, opponents):
    latest = max(folder.glob("checkpoint_*/state.json"), default=None)
    if latest is None:
        raise ValueError("No completed checkpoint in this run directory")
    state = json.loads(latest.read_text(encoding="utf-8"))
    for key in models:
        models[key] = Network.load(latest.parent / f"{key}.npz")
        models[key].rng.bit_generator.state = state["rng"][key][0]
        opponents[key].bit_generator.state = state["rng"][key][1]
    return state


def evaluate(benchmarks, model, net, step, loss, seconds, condition="correct"):
    results = {name: list(bench.measure(net, condition)) for name, bench in benchmarks.items()}
    rows = []
    for name, measurements in results.items():
        for i, scores in enumerate(measurements):
            train = results["training"][i]
            val = results["validation"][i]
            row = dict(game=step, model=model, condition=condition, dataset=name,
                       training_seconds=seconds, training_loss=loss,
                       epsilon_used=epsilon(step - 1, DECAY) if step else None,
                       max_abs_weight=net.max_weight() if net else None,
                       gap_pp=train["accuracy"] - val["accuracy"],
                       meaningful_gap_pp=train["meaningful_accuracy"] - val["meaningful_accuracy"],
                       **scores)
            rows.append(row)
    return rows


def duration(seconds):
    return str(timedelta(seconds=int(seconds)))


def run(folder, seed=42, smoke=False, resume=False, stop_at=None):
    if resume:
        config = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
        seed, smoke = config["seed"], config["games"] == 20
        if config != settings(seed, smoke):
            raise ValueError("Run settings, split or NumPy version changed. Cannot resume.")
    else:
        config = settings(seed, smoke)
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "settings.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    total = config["games"]
    models = {k: Network(k, [seed, i + 1]) for i, k in enumerate(ARCH)}
    opponents = {k: np.random.default_rng([seed, 3]) for k in ARCH}
    state = dict(completed=0, elapsed=0., seconds={k: 0. for k in ARCH}, rows=[])
    if resume:
        state = restore(folder, models, opponents)
        write_metrics(folder, state["rows"])
        print(f"Restored game {state['completed']:,} per model.", flush=True)
        if state["completed"] == total:
            return
    print("Preparing fixed training and validation samples...", flush=True)
    benchmarks = {name: Benchmark(name, seed+i, config["positions"], config["pairs"])
                  for i, name in enumerate(("training", "validation"))}
    games = plan(seed, total)
    rows = state["rows"]
    if not resume:
        for key, net in [("Random", None), *models.items()]:
            rows.extend(evaluate(benchmarks, key, net, 0, None, 0.))
        write_metrics(folder, rows)
        checkpoint(folder, models, opponents, state)
        print("Recorded random and untrained baselines.", flush=True)

    started = time.perf_counter()
    previous = state["elapsed"]
    losses = {k: [] for k in ARCH}
    first = state["completed"]
    for index in range(first, total):
        step = index + 1
        rules, side = games[index]
        for key, net in models.items():
            before = time.perf_counter()
            try:
                losses[key].extend(train_game(net, rules, side, index, opponents[key]))
            except FloatingPointError as exc:
                raise FloatingPointError(
                    f"Model {key}, game {step}, rules={rules}, side={side}, "
                    f"max|W|={net.max_weight()}: {exc}") from exc
            state["seconds"][key] += time.perf_counter() - before
        if step % config["evaluation"] == 0:
            for key, net in models.items():
                mean = float(np.mean(losses[key]))
                losses[key].clear()
                conditions = ("correct", "shuffled", "constant") if step == total else ("correct",)
                for condition in conditions:
                    try:
                        batch = evaluate(benchmarks, key, net, step, mean, state["seconds"][key], condition)
                    except FloatingPointError as exc:
                        raise FloatingPointError(
                            f"Evaluation of {key}, game {step}, {condition}: {exc}") from exc
                    rows.extend(batch)
                    print(f"{step:,} {key} {condition}  loss={mean:.5g}  "
                          f"train/val accuracy={batch[0]['accuracy']:.2f}/{batch[3]['accuracy']:.2f}%  "
                          f"gap={batch[0]['gap_pp']:+.2f} pp", flush=True)
            write_metrics(folder, rows)
        state["completed"] = step
        if step % 500 == 0 or step % config["evaluation"] == 0:
            elapsed = previous + time.perf_counter() - started
            eta = elapsed * (total - step) / step
            print(f"{step:,}/{total:,} per model  epsilon={epsilon(index, DECAY):.5f}  "
                  f"elapsed {duration(elapsed)}  ETA {duration(eta)}", flush=True)
            state["elapsed"] = elapsed
        if step % config["checkpoint"] == 0:
            checkpoint(folder, models, opponents, state)
            if step == stop_at:
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "full", "resume"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.mode == "resume" and args.seed is not None:
        parser.error("Resume uses the saved seed.")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            run(args.directory, 42 if args.seed is None else args.seed,
                args.mode == "smoke", args.mode == "resume")
    except (ValueError, OSError, FloatingPointError) as exc:
        parser.error(f"Stopped in {args.directory}: {exc}")


if __name__ == "__main__":
    main()
