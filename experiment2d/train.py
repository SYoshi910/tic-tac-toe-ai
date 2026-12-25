"""Experiment 2D. Start a fresh smoke or full run, or resume an existing run."""
import os
if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import argparse
import csv
from datetime import timedelta
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np

from .model import Hypernetwork, finite
from .storage import fixtures, groups, epoch_plan, gather, cache_hash, save_model, read_model, write_csv
from .evaluation import evaluate
from .timing import benchmark


def settings(smoke=False, penalty="log", folded=False):
    return dict(experiment="2D", version=1, smoke=smoke, penalty=penalty, folded=folded,
                epochs=1 if smoke else 30, batch_size=50, seed=42, rate=.03,
                dataset=cache_hash(), numpy=np.__version__, norm_interval=100,
                recovery_interval=250, budget_range=[50, 5000], sampling="log-uniform")


def duration(seconds):
    return str(timedelta(seconds=round(seconds)))


def update(net, rule, budget, batch, epoch, penalty, detailed):
    parts = {}
    player, losses, gradients = net.gradients(rule, budget, batch, epoch, penalty,
                                              parts if detailed else None)
    norms = {name+"_l2": float(np.sqrt(np.vdot(dw,dw)+np.vdot(db,db)))
             for name, (dw, db) in gradients.items()}
    total = float(np.linalg.norm(list(norms.values())))
    finite("global gradient norm", total)
    gates = player.gates
    widths = (gates >= .5).sum(axis=1)
    net.step(gradients, .03)
    return dict(**losses, **norms, total_l2=total, update_l2=.03*total,
                soft_count=player.soft_count, collapsed=bool(not widths.all()),
                gate_min=float(gates.min()), gate_max=float(gates.max()),
                gate_mean=float(gates.mean()), gate_std=float(gates.std()),
                **parts)


def fit(net, state, order, training, root, stop_after=None):
    config = state["settings"]
    epoch = state["epoch"]
    log = state["log"]
    start = perf_counter()
    previous = state["training_seconds"]
    first = state["cursor"]
    for i in range(first, len(order)):
        rule, ids, budget = order[i]
        step = i+1
        detailed = step == 1 or step % config["norm_interval"] == 0 or step == len(order)
        try:
            values = update(net, rule, budget, gather(training, rule, ids),
                            epoch, config["penalty"], detailed)
        except FloatingPointError as exc:
            raise FloatingPointError(f"epoch {epoch}, batch {step}, rule {rule}, "
                                     f"budget {budget:.8g}, penalty {config['penalty']}: {exc}") from exc
        if detailed:
            values["max_abs_weight_after"] = max(float(np.abs(w).max()) for w, b in net.params.values())
        log.append(dict(epoch=epoch, batch=step, rules="".join(map(str, rule)),
                        budget_requested=budget, **values))
        state.update(cursor=step, training_seconds=previous+perf_counter()-start)
        if detailed:
            done = (epoch-1)*len(order)+step
            elapsed = state["training_seconds"]
            eta = (config["epochs"]*len(order)-done)*elapsed/done
            eta += (config["epochs"]-epoch+1)*state["evaluation_seconds"]/epoch
            contributions = " / ".join(f"{values[k+'_weighted_l2']:.3g}"
                                        for k in ("prediction","budget","binary"))
            print(f"Epoch {epoch}/{config['epochs']} batch {step}/{len(order)}  "
                  f"loss {values['total']:.5g}  grad pred/budget/bin {contributions}  "
                  f"elapsed {duration(elapsed+state['evaluation_seconds'])} ETA ~{duration(eta)}",
                  flush=True)
        if step % config["recovery_interval"] == 0 or step in (len(order), stop_after):
            save_model(root/"recovery.npz", net, state)
            if step == stop_after:
                return False
    return True


def rebuild(root):
    for table in ("training", "metrics", "gradients"):
        rows = []
        for name in sorted(root.glob("epoch_*/"+table+".csv")):
            with name.open(encoding="utf-8", newline="") as f:
                rows.extend(csv.DictReader(f))
        write_csv(root/(table+".csv"), rows)


def commit_epoch(net, root, state, sets, next_rng):
    epoch = state["epoch"]
    cfg = state["settings"]
    folder = Path(tempfile.mkdtemp(prefix=".pending-", dir=root))
    full = epoch == cfg["epochs"] and not cfg["smoke"]
    rows, seconds = evaluate(net, sets, epoch, cfg["penalty"], folder,
                             full=full, folded=cfg["folded"], smoke=cfg["smoke"])
    state["evaluation_seconds"] += seconds
    log = state["log"]
    if log:
        write_csv(folder/"updates.csv", log)
        write_csv(folder/"gradients.csv", [r for r in log if "prediction_raw_l2" in r])
        summary = dict(epoch=epoch, penalty=cfg["penalty"], updates=len(log),
                       training_seconds=state["training_seconds"], evaluation_seconds=state["evaluation_seconds"])
        for k in ("prediction","budget","binary","total","total_l2","soft_count","collapsed"):
            summary["mean_"+k] = float(np.mean([r[k] for r in log]))
        summary["max_gradient"] = max(r["total_l2"] for r in log)
        summary["max_abs_weight"] = max(float(np.abs(w).max()) for w,b in net.params.values())
        write_csv(folder/"training.csv", [summary])
    if full:
        print("Timing real compact models and archived 2B.4 B...", flush=True)
        benchmark(net, sets, folder)
    # Keep one authoritative state per completed epoch. A partial state
    # contains the pre-shuffle RNG and cursor so replay skips finished batches.
    state.update(rng=next_rng, log=[], complete=True)
    save_model(folder/"model.npz", net, state)
    folder.rename(root/f"epoch_{epoch:03d}")
    rebuild(root)
    row = next(r for r in rows if r["dataset"] == "validation_b" and r["mode"] == "all"
               and r["budget"] == 89 and r["form"] == "binary")
    print(f"Saved epoch {epoch}: {row['scope']} VB at 89, meaningful {row['meaningful_accuracy']:.2f}%, "
          f"within budget {row['within_pct']:.1f}%, collapse {row['collapsed_pct']:.1f}%", flush=True)


def restore(root):
    completed = sorted(root.glob("epoch_*/model.npz"))
    done = int(completed[-1].parent.name.split("_")[1]) if completed else -1
    recovery = root/"recovery.npz"
    if recovery.exists():
        net, state = read_model(recovery)
        if state["epoch"] > done:
            return net, state
        del net, state
    if completed:
        return read_model(completed[-1])
    return None


def run(root, config=None, stop_after=None):
    if config is None:
        config = json.loads((root/"settings.json").read_text())
        if settings(config["smoke"], config["penalty"], config["folded"]) != config:
            raise ValueError("Settings, data or NumPy version changed. Cannot resume.")
        restored = restore(root)
        rebuild(root)
    else:
        root.mkdir(parents=True, exist_ok=False)
        (root/"settings.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        restored = None
    rng = np.random.default_rng(config["seed"])
    if restored:
        net, state = restored
        if state["settings"] != config:
            raise ValueError("Checkpoint mismatch")
        rng.bit_generator.state = state["rng"]
        print(f"Restored epoch {state['epoch']}, batch {state['cursor']}", flush=True)
        if state["complete"] and state["epoch"] == config["epochs"]:
            print("Run already complete.")
            return
    else:
        net = Hypernetwork(config["seed"])
        state = dict(settings=config, epoch=0, cursor=0, log=[], complete=False,
                     training_seconds=0., evaluation_seconds=0., rng=rng.bit_generator.state)
    sets = fixtures()
    by_rule = groups(sets["training"])
    if state["epoch"] == 0 and not state["complete"]:
        commit_epoch(net, root, state, sets, rng.bit_generator.state)
    while not state["complete"] or state["epoch"] < config["epochs"]:
        if state["complete"]:
            state.update(epoch=state["epoch"]+1, complete=False, cursor=0)
        order = epoch_plan(by_rule, rng)
        if config["smoke"]:
            order = order[:4]
        if not fit(net, state, order, sets["training"], root, stop_after):
            return
        commit_epoch(net, root, state, sets, rng.bit_generator.state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("smoke", "full", "resume"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("directory", type=Path)
        if mode != "resume":
            cmd.add_argument("--penalty", choices=["log","squared"], default="log")
            cmd.add_argument("--folded", action="store_true")
    args = parser.parse_args()
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            cfg = None if args.mode == "resume" else settings(args.mode=="smoke",args.penalty,args.folded)
            run(args.directory, cfg)
    except (OSError, ValueError, FloatingPointError) as error:
        parser.error(f"Stopped: {error}")


if __name__ == "__main__":
    main()
