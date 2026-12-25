"""Train four rule generators in lockstep, checkpointing at epoch boundaries."""
import argparse
import csv
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from time import perf_counter

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from experiment2b4.evaluation import original
from experiment2c.generate import ARCH
from .data import batches, groups, gather, read_data
from .evaluation import Monitor, evaluate
from .model import Generator
from .timing import measure


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def publish(root, models, state, metrics):
    # Do not expose a partial epoch to resume, even after a hard interruption.
    folder = Path(tempfile.mkdtemp(dir=root, prefix=".pending-"))
    for name, model in models.items():
        model.save(folder / f"{name}.npz")
    write_json(folder / "metrics.json", metrics)
    write_json(folder / "state.json", state)
    folder.rename(root / f"epoch_{state['epoch']:04d}")


def snapshot(root, epoch, key, label):
    dest = root / label
    dest.mkdir(exist_ok=True)
    src = root / f"epoch_{epoch:04d}" / f"{key}.npz"
    temp = dest / f"{key}.tmp"
    shutil.copyfile(src, temp)
    temp.replace(dest / src.name)


def summaries(root, state):
    # Regenerate derived artifacts from committed epochs after a restart.
    history = [read_json(root / f"epoch_{n:04d}" / "metrics.json")
               for n in range(state["epoch"]+1)]
    for table in ("metrics", "original_2b"):
        rows = [row for epoch in history for row in epoch[table]]
        tmp = root / (table+".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        try:
            tmp.replace(root / (table+".csv"))
        except PermissionError:
            print(f"{table}.csv locked. Current data available in {tmp}", flush=True)
    for name, record in state["best"].items():
        snapshot(root, record["epoch"], name, "best")
    write_json(root / "best" / "selection.json", state["best"])


def latest(root):
    files = list(root.glob("epoch_*/state.json"))
    if not files:
        return None
    return read_json(max(files, key=lambda f: int(f.parent.name.split("_")[1])))


def duration(seconds):
    return str(timedelta(seconds=int(seconds)))


def fit(models, training, order, epoch, settings, state, start, elapsed):
    monitors = {k: Monitor() for k in models}
    rate = settings["learning_rate"]
    before = perf_counter()
    for j, (rule, ids) in enumerate(order, 1):
        batch = (rule, *gather(training, rule, ids))
        for key, net in models.items():
            t = perf_counter()
            try:
                result = net.step(batch, rate)
                state["seconds"][key] += perf_counter()-t
                monitors[key].add(net, result, len(ids))
            except FloatingPointError as exc:
                raise FloatingPointError(
                    f"{key}, epoch {epoch}, batch {j}, rules={rule}, rate={rate}: {exc}") from exc
        if j % 100 == 0 or j == len(order):
            now = perf_counter()
            fraction = j / len(order)
            total = elapsed + now - start
            # Account for initial evaluation separately from the training rate.
            done = epoch - 1 + fraction
            train_cost = (state["fit_time"] + now - before) / done
            eval_cost = state["eval_time"] / epoch
            eta = (settings["epochs"] - done) * train_cost
            eta += (settings["epochs"] - epoch + 1) * eval_cost
            losses = " ".join(f"{k}={m.loss_sum/m.boards:.5f}" for k, m in monitors.items())
            print(f"Epoch {epoch}/{settings['epochs']}  batch {j}/{len(order)}  {losses}  "
                  f"elapsed {duration(total)}  ETA ~{duration(eta)}", flush=True)
    state["fit_time"] += perf_counter() - before
    return monitors


def run(root, settings, resume=False, stop_at=None):
    sets, hashes = read_data()
    training = sets["training"]
    by_rule = groups(training)
    if resume:
        settings = read_json(root / "settings.json")
        if settings["hashes"] != hashes or settings["numpy"] != np.__version__:
            raise ValueError("Data or NumPy version changed since the original run")
    else:
        if settings["epochs"] < 1 or settings["batch_size"] < 1 or settings["seed"] < 0:
            raise ValueError("Use positive epochs and batch size, and a nonnegative seed")
        if not np.isfinite(settings["learning_rate"]) or settings["learning_rate"] <= 0:
            raise ValueError("Use a positive finite learning rate")
        settings = dict(settings, hashes=hashes, numpy=np.__version__, architectures=ARCH)
        root.mkdir(parents=True, exist_ok=False)
        write_json(root / "settings.json", settings)

    rng = np.random.default_rng(settings["seed"])
    state = latest(root)
    if state is None:
        models = {k: Generator(k, settings["seed"]) for k in ARCH}
        state = dict(epoch=-1, seconds=dict.fromkeys(ARCH, 0.), elapsed=0.,
                     fit_time=0., eval_time=0., best={})
    else:
        folder = root / f"epoch_{state['epoch']:04d}"
        models = {k: Generator.load(folder / f"{k}.npz") for k in ARCH}
        rng.bit_generator.state = state["rng"]
        summaries(root, state)
        print(f"Restored completed epoch {state['epoch']}", flush=True)
    end = settings["epochs"]
    if state["epoch"] < end:
        print("Loading fixed evaluation fixtures...", flush=True)
        fixtures = original()
    start, elapsed = perf_counter(), state["elapsed"]
    for epoch in range(state["epoch"]+1, end+1):
        monitors = {k: Monitor() for k in ARCH}
        if epoch:
            order = batches(by_rule, settings["batch_size"], rng)
            if settings["smoke"]:
                order = order[:4]
            digest = hashlib.sha256()
            for _, indices in order:
                digest.update(np.asarray(indices, dtype="<i8").tobytes())
            state["order_hash"] = digest.hexdigest()
            monitors = fit(models, training, order, epoch, settings, state, start, elapsed)

        evaluation_start = perf_counter()
        metrics = dict(metrics=[], original_2b=[], diagnostics={})
        for key, model in models.items():
            try:
                rows, baseline, diag = evaluate(model, sets, fixtures, epoch,
                                                state["seconds"][key], monitors[key])
            except FloatingPointError as exc:
                raise FloatingPointError(f"{key}, epoch {epoch}, evaluation: {exc}") from exc
            metrics["metrics"].extend(rows)
            metrics["original_2b"].extend(baseline)
            metrics["diagnostics"][key] = diag
            overall = {r["dataset"]: r for r in rows if r["mode"] == "all"}
            score = overall["validation_b"]["meaningful_accuracy"]
            if key not in state["best"] or score > state["best"][key]["score"]:
                state["best"][key] = dict(epoch=epoch, score=score)
            losses = " / ".join(f"{overall[s]['decision_loss']:.5f}" for s in sets)
            print(f"Epoch {epoch} {key}  loss train / VA / VB {losses}  "
                  f"VB meaningful {score:.2f}%  max|W| {diag['max_abs_weight']:.4g}", flush=True)
        state["eval_time"] += perf_counter() - evaluation_start
        state.update(epoch=epoch, rng=rng.bit_generator.state, elapsed=elapsed+perf_counter()-start)
        publish(root, models, state, metrics)
        summaries(root, state)
        if epoch == stop_at:
            return

    for key in ARCH:
        snapshot(root, end, key, "final")
    print("Timing generated specialists and supervised B...", flush=True)
    write_json(root / "latency.json", measure(models, sets["validation_b"]))
    print(f"Completed {root}. Use python -m experiment2c2.results {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for name in ("full", "smoke", "resume"):
        cmd = commands.add_parser(name)
        cmd.add_argument("directory", type=Path)
        if name != "resume":
            cmd.add_argument("--epochs", type=int, default=1 if name == "smoke" else 30)
            cmd.add_argument("--batch-size", type=int, default=50)
            cmd.add_argument("--learning-rate", type=float, default=.03)
            cmd.add_argument("--seed", type=int, default=42)
    options = vars(parser.parse_args())
    mode, root = options.pop("mode"), options.pop("directory")
    options["smoke"] = mode == "smoke"
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            run(root, options, resume=mode == "resume")
    except (FloatingPointError, OSError, ValueError) as exc:
        parser.error(f"Stopped: {exc}")


if __name__ == "__main__":
    main()
