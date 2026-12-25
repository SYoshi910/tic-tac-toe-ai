"""Frozen evaluation sets and overlap annotations for the original benchmark."""
import csv
import numpy as np

from experiment2b.benchmark import Benchmark
from .data import candidates, codes, EMPTY, SEED


class Decisions:
    def __init__(self, rows, targets, seed):
        self.rows = rows
        self.targets = targets
        self.parent, self.cell, x = candidates(rows)
        self.x = x.astype(float)
        self.y = targets[self.parent, self.cell].astype(float)
        self.offset = np.r_[0, np.bincount(self.parent).cumsum()]
        self.ties = np.random.default_rng(seed).random(targets.shape)

    def board(self, i):
        start, stop = self.offset[i:i+2]
        return self.x[start:stop], self.y[start:stop]

    def measure(self, net):
        # Limit peak activation memory while scoring the full decision set.
        values = np.concatenate([net.batch(self.x[i:i+8192])
                                 for i in range(0, len(self.x), 8192)])
        scores = np.full(self.targets.shape, -np.inf)
        scores[self.parent, self.cell] = values
        tied = scores == scores.max(axis=1, keepdims=True)
        chosen = np.where(tied, self.ties, -1).argmax(axis=1)
        best = self.targets.max(axis=1)
        regret = best - self.targets[np.arange(len(best)), chosen]
        worst = np.where(self.targets == EMPTY, 2, self.targets).min(axis=1)
        meaningful = best > worst
        errors = (values - self.y) ** 2
        per_board = np.add.reduceat(errors, self.offset[:-1]) / np.diff(self.offset)
        for mode, mask in mode_masks(self.rows):
            relevant = mask & meaningful
            moves = mask[self.parent]
            yield dict(mode=mode, positions=int(mask.sum()), candidates=int(moves.sum()),
                       meaningful_positions=int(relevant.sum()), mse=errors[moves].mean(),
                       decision_loss=0.5 * per_board[mask].mean(),
                       accuracy=100 * (regret[mask] == 0).mean(),
                       meaningful_accuracy=100 * (regret[relevant] == 0).mean() if relevant.any() else None,
                       regret=regret[mask].mean())


def mode_masks(rows):
    return (("all", np.ones(len(rows), bool)), ("normal", rows[:, 17] == 0),
            ("reverse", rows[:, 17] == 1))


def original():
    # Match runs/2b-full/settings.json and its original seed offset exactly.
    return {name: Benchmark(name, SEED+i, positions=24, pairs=4)
            for i, name in enumerate(("training", "validation"))}


def overlap(training, fixture, path):
    """Label individual 2B training fixtures. Do not filter the original metric."""
    rules = np.repeat(fixture.actual, fixture.positions, axis=0)
    rows = np.column_stack((fixture.boards, rules))
    parent, cell, inputs = candidates(rows)
    train_x = candidates(training)[2]
    exact = np.isin(codes(inputs, False), np.unique(codes(train_x, False)), kind="sort")
    related = np.isin(codes(inputs), np.unique(codes(train_x)), kind="sort")
    same_board = np.isin(codes(rows, False), codes(training, False), kind="sort")
    equiv_board = np.isin(codes(rows), codes(training), kind="sort")
    marks = np.full((len(rows), 9), "-", dtype="<U1")
    marks[parent, cell] = np.where(exact, "E", np.where(related, "S", "."))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["fixture_index", "board", "rules", "exact_decision",
                         "equivalent_decision", "candidate_flags", "any_input_overlap"])
        for i, row in enumerate(rows):
            writer.writerow([i, row[:9].tolist(), row[9:].tolist(), bool(same_board[i]),
                             bool(equiv_board[i]), "".join(marks[i]), bool(np.isin(marks[i], ["E","S"]).any())])
    return {mode: dict(exact_decisions=int(same_board[mask].sum()),
                       equivalent_decisions=int(equiv_board[mask].sum()),
                       positions_with_input_overlap=int((mask & np.isin(marks, ["E","S"]).any(axis=1)).sum()),
                       exact_inputs=int(exact[mask[parent]].sum()),
                       equivalent_inputs=int(related[mask[parent]].sum()))
            for mode, mask in mode_masks(rows)}
