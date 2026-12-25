"""Standalone compact inference. Only Python, NumPy and the exported NPZ are needed."""
import numpy as np


class Specialist:
    def __init__(self, layers):
        if len(layers) != 4:
            raise ValueError("Expected four affine layers")
        self.layers = []
        previous = 9
        for w, b in layers:
            if b.ndim != 1 or w.shape != (b.size, previous):
                raise ValueError("Invalid layer shape")
            if not np.isfinite(w).all() or not np.isfinite(b).all():
                raise ValueError("Nonfinite parameters")
            self.layers.append((w.copy(), b.copy()))
            previous = b.size
        if previous != 1:
            raise ValueError("Expected one output")

    @property
    def widths(self):
        return tuple(b.size for _, b in self.layers[:-1])

    @property
    def collapsed(self):
        return 0 in self.widths

    @property
    def count(self):
        return sum(w.size + b.size for w, b in self.layers)

    @property
    def nbytes(self):
        return sum(w.nbytes + b.nbytes for w, b in self.layers)

    def batch(self, boards):
        x = np.asarray(boards, dtype=float)
        if x.ndim != 2 or x.shape[1] != 9:
            raise ValueError("Expected N by 9 afterstates")
        for i, (w, b) in enumerate(self.layers):
            # Empty products yield zero. Later biases still contribute on collapse.
            x = x @ w.T + b
            if i < 3:
                x = np.maximum(x, 0)
        if not np.isfinite(x).all():
            raise FloatingPointError("Nonfinite prediction")
        return x[:, 0]

    def scores(self, board):
        x = np.asarray(board)
        if x.shape not in ((9,), (3, 3)) or not np.isin(x, [-1, 0, 1]).all():
            raise ValueError("Use nine cells from the moving player's perspective")
        legal = np.flatnonzero(x.ravel() == 0)
        trials = np.tile(x.ravel(), (len(legal), 1))
        trials[np.arange(len(legal)), legal] = 1
        return dict(zip(legal.tolist(), self.batch(trials).tolist()))

    def save(self, path):
        arrays = {}
        for i, (w, b) in enumerate(self.layers, 1):
            arrays[f"W{i}"], arrays[f"b{i}"] = w, b
        with open(path, "xb") as file:
            np.savez(file, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != {f"{key}{i}" for i in range(1, 5) for key in "Wb"}:
                raise ValueError("Expected only W1..W4 and b1..b4")
            return cls([(data[f"W{i}"], data[f"b{i}"]) for i in range(1, 5)])


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    parser.add_argument("board", type=json.loads)
    args = parser.parse_args()
    player = Specialist.load(args.file)
    print("Widths", player.widths, "parameters", player.count, "collapsed", player.collapsed)
    print("Candidate scores (zero-based)", player.scores(args.board))
