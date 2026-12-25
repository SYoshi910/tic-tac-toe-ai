"""Read epoch metrics or export a standalone specialist. Never trains."""
import argparse
import csv
from pathlib import Path
from statistics import median

from .data import REFERENCE
from .model import Generator
from .train import ARCH, latest, read_json


def table(label, rows, mode):
    print(label)
    print("model  dataset           MSE    loss  optimal%  meaningful%  regret   train s")
    for r in rows:
        if r["mode"] != mode:
            continue
        print(f"{r['model']:5}  {r['dataset']:13} {float(r['mse']):7.4f} "
              f"{float(r['decision_loss']):7.4f} {float(r['accuracy']):8.2f} "
              f"{float(r['meaningful_accuracy']):12.2f} {float(r['regret']):7.4f} "
              f"{float(r['training_seconds']):9.2f}")


def report(root, epoch, mode):
    state = latest(root)
    if state is None:
        raise ValueError("No complete epoch")
    if read_json(root/"settings.json")["smoke"]:
        print("SMOKE RUN: technical checks only")
    if epoch is None:
        epoch = state["epoch"]
    metrics = read_json(root/f"epoch_{epoch:04d}"/"metrics.json")
    table(f"2C.2 epoch {epoch}, mode {mode}", metrics["metrics"], mode)
    with (REFERENCE/"metrics.csv").open(newline="") as f:
        table("2B.4 generalists, epoch 10", [r for r in csv.DictReader(f)
                                             if r["epoch"] == "10"], mode)
    print("Best Validation B meaningful accuracy across saved epochs (both modes)")
    for key, record in state["best"].items():
        print(f"{key}  epoch {record['epoch']}  {record['score']:.3f}%")
    if (root/"latency.json").exists():
        print("Final model median times per call (us); break-even in whole calls")
        samples = read_json(root/"latency.json")["measurements"]
        for key in ARCH:
            for size in (1, 50):
                rows = [r for r in samples if r["model"] == key and r["batch"] == size]
                values = [median(r[k] for r in rows) for k in
                          ("generation_us", "specialist_us", "generalist_B_us")]
                costs = [r["break_even_calls"] or "none" for r in rows]
                print(f"{key} batch {size:2}  generation {values[0]:.2f}  "
                      f"specialist {values[1]:.2f}  generalist B {values[2]:.2f}  "
                      f"break-even by rule {costs}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mode", choices=("all", "normal", "reverse"), default="all")
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--export", nargs=3, metavar=("MODEL", "RULES", "OUTPUT"))
    parser.add_argument("--best", action="store_true")
    args = parser.parse_args()
    try:
        if args.export:
            name, mask, path = args.export
            if name not in ARCH or (args.best and args.epoch is not None):
                raise ValueError("Choose B/C/D/E and either --epoch or --best")
            folder = "best" if args.best else "final"
            if args.epoch is not None:
                folder = f"epoch_{args.epoch:04d}"
            model = Generator.load(args.directory/folder/(name+".npz"))
            player = model.generate(tuple(map(int, mask)))
            with Path(path).open("xb") as file:
                player.save(file)
            print(f"Exported {name} from {folder} to {path}")
        else:
            if args.best:
                parser.error("--best selects a model for --export")
            report(args.directory, args.epoch, args.mode)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
