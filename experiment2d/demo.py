"""Inspect a fresh or checkpointed generator on a cached 2B.4 decision."""
import argparse
from pathlib import Path
import numpy as np

from .data import allowed, archive, check_rules, candidates
from .model import Hypernetwork, objective


def demo(args):
    rules = check_rules(tuple(map(int, args.rules)))
    pool = allowed()[rules]
    rows, labels = archive()[pool]
    indices = np.flatnonzero((rows[:, 9:] == rules).all(axis=1))
    if not 0 <= args.index < len(indices):
        raise ValueError(f"Use --index between 0 and {len(indices)-1}")
    idx = indices[args.index]
    _, cells, inputs = candidates(rows[[idx]])
    x = inputs[:, :9].astype(float)
    y = labels[idx, cells].astype(float)
    if args.checkpoint:
        from .storage import read_model
        net, state = read_model(args.checkpoint)
        epoch = max(1, state["epoch"])
        penalty = state["settings"]["penalty"]
        kind = "SMOKE" if state["settings"]["smoke"] else "CHECKPOINT"
        if state["epoch"] == 0:
            kind = "UNTRAINED"
        label = f"{kind} epoch {state['epoch']} batch {state['cursor']}"
    else:
        net = Hypernetwork(seed=args.seed)
        label = f"UNTRAINED seed {args.seed}"
        epoch, penalty = args.epoch, args.penalty
    player = net.generate(rules, args.budget)
    soft = player.batch(x)
    losses, _, _ = objective(player, soft, y, np.array([len(y)]), args.budget, epoch, penalty)
    hard = player.compact()
    binary = hard.batch(x)
    print(f"{label}  |  {args.rules}  |  {pool} decision {args.index}")
    print(f"Requested {args.budget:g}   soft {player.soft_count:.3f}   actual {hard.count}"
          f"   within budget: {hard.count <= args.budget}   payload {hard.nbytes} bytes")
    print("Soft widths:", player.gates.sum(axis=1))
    print("Binary architecture:", (9, *hard.widths, 1), "  collapse:", hard.collapsed)
    if hard.collapsed:
        print("No input-output path. Constant score:", binary[0])
    for i, g in enumerate(player.gates, 1):
        print(f"Layer {i}: {np.count_nonzero(g >= .5)} retained, "
              f"range {g.min():.5f} to {g.max():.5f}")
        if not args.summary:
            print(np.array2string(g, precision=5, max_line_width=92))
    print("Moving player = +1. Cell indices 0..8, row major.")
    print(rows[idx, :9].reshape(3, 3))
    print("cell  target    continuous      binary" + ("      folded" if args.folded else ""))
    compact = player.compact(folded=True) if args.folded else hard
    diagnostic = compact.batch(x) if args.folded else None
    for j, cell in enumerate(cells):
        print(f"{cell:4d}  {y[j]:+6.0f}  {soft[j]:12.6f}  {binary[j]:10.6f}"
              + (f"  {diagnostic[j]:10.6f}" if args.folded else ""))
    print(f"Continuous loss ({penalty}). Epoch {epoch} coefficients.")
    for key, value in losses.items():
        print(f"  {key:12} {value:.9g}")
    if args.export:
        compact.save(args.export)
        print("Saved", label, "folded" if args.folded else "binary", "specialist:", args.export)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rules", help="Nine binary digits, in Experiment 2B order")
    parser.add_argument("budget", type=float)
    parser.add_argument("--checkpoint", type=Path, help="Use saved weights, epoch and penalty")
    parser.add_argument("--epoch", type=int, default=30, help="Penalty coefficients only")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--penalty", choices=["log", "squared"], default="log")
    parser.add_argument("--index", type=int, default=0, help="Decision index within this rule")
    parser.add_argument("--summary", action="store_true", help="Hide individual gate values")
    parser.add_argument("--folded", action="store_true", help="Also score and export folded gates")
    parser.add_argument("--export", help="New standalone specialist NPZ")
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            demo(parser.parse_args())
    except (OSError, ValueError, FloatingPointError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
