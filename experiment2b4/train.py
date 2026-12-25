"""Paired supervised runs. Invoke with smoke or full and a fresh output path."""
import argparse
import csv
from datetime import timedelta
import json
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np

from experiment2b.network import ARCH
from .data import CACHE, SEED, SPLITS, dataset
from .evaluation import Decisions, original, overlap
from .network import Supervised


def duration(seconds):
    return str(timedelta(seconds=round(seconds)))


def write_metrics(folder, rows):
    """Publish a complete CSV even when Windows has locked the previous one."""
    temp = folder / "metrics.tmp"
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    try:
        temp.replace(folder / "metrics.csv")
    except PermissionError:
        backup = folder / f"metrics_epoch_{rows[-1]['epoch']:03d}.csv"
        temp.rename(backup)
        print(f"metrics.csv locked. Saved history to {backup}", flush=True)


def fit_epoch(models, training, order, epoch, epochs, seconds, start, evaluation_time):
    """Use a single shared permutation and one update per decision per model."""
    running = dict.fromkeys(models, 0.)
    size = len(order)
    for j, index in enumerate(order, 1):
        x, y = training.board(index)
        for key, net in models.items():
            before = perf_counter()
            try:
                running[key] += net.sgd(x, y)
            except FloatingPointError as error:
                raise FloatingPointError(
                    f"Model {key}, epoch {epoch}, update {j}, decision {index}, "
                    f"input={training.rows[index].tolist()}, max|W|={net.max_weight()}: {error}") from error
            seconds[key] += perf_counter() - before
        if j % 2500 == 0 or j == size:
            fraction = epoch - 1 + j / size
            remaining = sum(seconds.values()) * (epochs - fraction) / fraction
            remaining += evaluation_time / epoch * (epochs - epoch + 1)
            print(f"Epoch {epoch}/{epochs} | {j:,}/{size:,} | "
                  f"loss A {running['A']/j:.6f} B {running['B']/j:.6f} | "
                  f"elapsed {duration(perf_counter()-start)} | ETA {duration(remaining)}", flush=True)
    return {k: value / size for k, value in running.items()}


def run(folder, smoke=False, epochs=10, learning_rate=0.1, cache=CACHE):
    if epochs < 1:
        raise ValueError("Epoch count must be positive")
    models = {k: Supervised(k, [SEED, i+1], learning_rate) for i, k in enumerate(ARCH)}
    folder.mkdir(parents=True, exist_ok=False)
    data, info = dataset(smoke, cache)
    sets = {name: Decisions(data[name], data[name+"_targets"], [SEED, 100+i])
            for i, name in enumerate(SPLITS)}
    print("Preparing original 2B fixtures and overlap labels...", flush=True)
    fixtures = original()
    flags = overlap(data["training"], fixtures["training"], folder / "overlap.csv")
    settings = dict(seed=SEED, smoke=smoke, epochs=epochs, learning_rate=learning_rate,
                    networks={k: model.sizes for k, model in models.items()}, numpy=np.__version__,
                    data=info, original_training_overlap=flags, benchmark_positions=24, pairs=4)
    (folder / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    comparison = folder / "original_2b"
    comparison.mkdir()
    rng = np.random.default_rng([SEED, 200])
    seconds = dict.fromkeys(models, 0.)
    losses = dict.fromkeys(models, None)
    rows, legacy = [], []
    start = perf_counter()
    evaluation_time = 0.
    for epoch in range(epochs+1):
        if epoch:
            order = rng.permutation(len(sets["training"].rows))
            losses = fit_epoch(models, sets["training"], order, epoch, epochs, seconds,
                               start, evaluation_time)
        before = perf_counter()
        checkpoint = folder / f"epoch_{epoch:03d}"
        checkpoint.mkdir()
        for key, net in models.items():
            net.save(checkpoint / f"{key}.npz")
            common = dict(epoch=epoch, model=key, training_seconds=seconds[key],
                          generation_seconds=info["seconds"], online_loss=losses[key],
                          max_abs_weight=net.max_weight())
            for name, decisions in sets.items():
                for metrics in decisions.measure(net):
                    rows.append(dict(**common, dataset=name, **metrics))
                    if metrics["mode"] == "all":
                        print(f"Epoch {epoch} {key} {name}: MSE {metrics['mse']:.5f}, "
                              f"accuracy {metrics['accuracy']:.2f}%, regret {metrics['regret']:.4f}",
                              flush=True)
            # Preserve original 2B rows and denominators, even for shared inputs.
            conditions = ("correct", "shuffled", "constant") if epoch == epochs else ("correct",)
            for name, fixture in fixtures.items():
                for condition in conditions:
                    for result in fixture.measure(net, condition):
                        overlap_count = (flags[result["mode"]]["positions_with_input_overlap"]
                                         if name == "training" else 0)
                        legacy.append(dict(**common, dataset=name, condition=condition,
                                           positions=fixture.positions * result["configurations"],
                                           correct_rule_positions_with_overlap=overlap_count, **result))
        write_metrics(folder, rows)
        write_metrics(comparison, legacy)
        evaluation_time += perf_counter() - before
        print(f"Saved {checkpoint} | elapsed {duration(perf_counter()-start)}", flush=True)
    return rows, legacy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "full"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    args = parser.parse_args()
    smoke = args.mode == "smoke"
    epochs = args.epochs if args.epochs is not None else (1 if smoke else 10)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            run(args.directory, smoke, epochs, args.learning_rate)
    except (OSError, FloatingPointError, ValueError) as error:
        parser.error(f"Stopped: {error}")


if __name__ == "__main__":
    main()
