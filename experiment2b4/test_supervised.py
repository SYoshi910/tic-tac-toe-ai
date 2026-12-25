"""Technical checks only. These tests never start the full training loop."""
import contextlib
import csv
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiment2b.game import Game, LINES
from experiment2b.network import Network
from experiment2b.split import load
from .data import candidates, codes, dataset, reachable, SPLITS
from .evaluation import Decisions
from .network import Supervised
from .train import run


class NetworkTests(unittest.TestCase):
    def setUp(self):
        # An actual decision in a single-active-row game.
        row = np.array([[1,-1,0,-1,1,0,0,0,0, 1,0,0,0,0,0,0,0,0]])
        self.x = candidates(row)[2].astype(float)
        from experiment2b.minimax import solver
        values = solver(tuple(row[0, 9:]))(row[0, :9], 1)
        self.y = np.array(list(values.values()), dtype=float)

    def test_finite_differences(self):
        for key in "AB":
            net = Supervised(key, 31)
            loss, grad = net.gradients(self.x, self.y)

            def objective():
                return .5 * np.mean((net.batch(self.x) - self.y) ** 2)

            self.assertAlmostEqual(loss, objective())
            errors = []
            for pair, w, b in zip(grad, net.weights, net.biases):
                for analytical, param in zip(pair, [w, b]):
                    for idx in np.ndindex(param.shape):
                        value = param[idx]
                        param[idx] = value + 1e-6
                        plus = objective()
                        param[idx] = value - 1e-6
                        minus = objective()
                        param[idx] = value
                        errors.append(abs((plus-minus)/2e-6 - analytical[idx]))
            print(f"Model {key}: {len(errors)} derivatives, max error {max(errors):.3g}")
            self.assertLess(max(errors), 1e-7)

    def test_single_and_averaged_gradients_and_one_update(self):
        for key in "AB":
            reference = Network(key, 9)
            for n in (1, len(self.x)):
                net = Supervised(key, 9)
                loss, gradients = net.gradients(self.x[:n], self.y[:n])
                old = [reference.gradients(x, y) for x, y in zip(self.x[:n], self.y[:n])]
                self.assertAlmostEqual(loss, np.mean([item[0] for item in old]))
                net.sgd(self.x[:n], self.y[:n])
                for i, pair in enumerate(gradients):
                    for j, grad in enumerate(pair):
                        expected = np.mean([g[i][j] for _, g in old], axis=0)
                        np.testing.assert_allclose(grad, expected, atol=1e-12)
                        before = (reference.weights, reference.biases)[j][i]
                        after = (net.weights, net.biases)[j][i]
                        np.testing.assert_allclose(after, before - .1*expected, atol=1e-12)

    def test_nonfinite(self):
        with self.assertRaises(FloatingPointError):
            Supervised("A", 11).sgd(self.x, self.y * np.nan)


class DataTests(unittest.TestCase):
    def test_full_dataset_disjoint_independent_audit(self):
        # Compare literal input bytes after explicit rotations and reflections.
        # This check does not depend on the generator's base-3 encoding.
        with contextlib.redirect_stdout(io.StringIO()):
            data, _ = dataset()
        self.assertEqual([len(data[s]) for s in SPLITS], [76400, 19100, 3000])
        train = set(map(bytes, candidates(data["training"])[2]))
        grid = np.arange(9).reshape(3, 3)
        for name in SPLITS[1:]:
            x = candidates(data[name])[2]
            for base in (grid, np.fliplr(grid)):
                for k in range(4):
                    cells = np.rot90(base, k).flatten()
                    lines = [LINES.index(tuple(sorted(cells[list(line)]))) + 9 for line in LINES]
                    transformed = x[:, [*cells, *lines, 17]]
                    self.assertTrue(train.isdisjoint(map(bytes, transformed)))

    def test_reachability(self):
        # Independent traversal via the actual 2B game, including inactive lines.
        from copy import deepcopy
        config = (1,0,0,0,0,0,0,0,1)
        expected = set()

        def visit(game):
            row = tuple(game.board.flatten() * game.turn)
            if game.result is not None or row.count(0) < 2 or row in expected:
                return
            expected.add(row)
            for i in np.flatnonzero(game.board.ravel() == 0):
                child = deepcopy(game)
                child.play(*divmod(int(i), 3))
                visit(child)

        visit(Game(config))
        actual = reachable(config[:8])
        self.assertEqual(len(actual), len(expected))
        self.assertEqual(set(map(tuple, actual)), expected)

    def test_joint_symmetries(self):
        grid = np.arange(9).reshape(3, 3)
        row = np.array([1,0,1,-1,0,0,-1,0,0, 1,0,0,0,0,0,0,0,1])
        images = []
        for base in (grid, np.fliplr(grid)):
            for k in range(4):
                indices = np.rot90(base, k).flatten()
                rules = [int(set(indices[list(line)]) == {0,1,2}) for line in LINES]
                images.append(np.r_[row[indices], rules, 1])
        self.assertEqual(len(set(codes(np.array(images)))), 1)
        changed = row.copy()
        changed[-1] = 0
        self.assertNotEqual(*codes(np.stack([row, changed])))

    def test_all_tied_and_meaningful_metrics(self):
        # A fixed prediction chooses a losing move on the first board.
        decisions = np.array([[0,0,-1,1,-1,1,-1,1,-1, 1,0,0,0,0,0,0,0,mode]
                              for mode in (0, 1)])
        targets = np.full((2, 9), -2)
        targets[:, :2] = [[-1,1],[0,0]]
        sample = Decisions(decisions, targets, 1)

        class Fixed:
            def batch(self, x):
                return np.array([1.,0.,2.,1.])

        scores = next(sample.measure(Fixed()))
        self.assertEqual(scores["meaningful_positions"], 1)
        self.assertEqual(scores["accuracy"], 50)
        self.assertEqual(scores["meaningful_accuracy"], 0)
        self.assertEqual(scores["regret"], 1)
        self.assertEqual(scores["mse"], 2.5)

    def test_smoke_and_original_benchmark(self):
        with tempfile.TemporaryDirectory(dir=".") as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            cache = root / "cache"
            rows, original = run(root / "run", True, 1, cache=cache)
            arrays, report = dataset(True, cache)
            self.assertEqual(report["cross_split_afterstate_overlap"], 0)
            self.assertEqual(len(rows), 36)
            self.assertEqual(len(original), 48)
            membership = load()
            for split in SPLITS:
                for row in arrays[split]:
                    self.assertEqual(membership[tuple(row[9:])],
                                     "validation" if split == "validation_b" else "training")
            for key in "AB":
                net = Supervised.load(root / "run" / "epoch_001" / (key+".npz"))
                self.assertTrue(np.isfinite(net.batch(arrays["training"])).all())
            path = Path("runs/2b-full/metrics.csv")
            with path.open() as f:
                archived = {(r["model"], r["dataset"], r["mode"]): r for r in csv.DictReader(f)
                            if r["game"] == "0" and r["model"] in ("A", "B")}
            for r in original:
                if r["epoch"] == 0:
                    old = archived[r["model"], r["dataset"], r["mode"]]
                    for k in ("accuracy", "meaningful_accuracy", "win", "draw", "loss"):
                        self.assertAlmostEqual(float(old[k]), r[k])


if __name__ == "__main__":
    unittest.main()
