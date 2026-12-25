"""Milestone 2 technical tests, including short paired smoke runs."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .benchmark import Benchmark, datasets
from .game import Game
from .minimax import solver
from .network import Network, DECAY
from .train import plan, run


class ExperimentTests(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(DECAY, ((0, 1.), (150000, .5), (180000, .2),
                                 (198000, .05), (200000, .05)))
        games = plan(42, 200000)
        self.assertEqual(sum(side for _, side in games), 0)
        self.assertEqual(set(c for c, _ in games), set(datasets()["training"]))
        with self.assertRaises(KeyError):
            Benchmark("test", 42)

    def test_network(self):
        for name, widths in [("A", (18, 32, 16, 1)), ("B", (18, 64, 32, 16, 1))]:
            net = Network(name, 1)
            self.assertEqual(net.sizes, widths)
            config = datasets()["training"][0]
            board = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]])
            x = net.state(board, -1, config)
            np.testing.assert_array_equal(x[:9], -board.flatten())
            np.testing.assert_array_equal(x[9:], config)
            np.testing.assert_allclose(net.batch(np.array([x, x])), net.predict(x))
            row, col = net.choose_move(board, -1, config)
            self.assertEqual(board[row, col], 0)
            _, grads = net.gradients(x, .4)
            for i, (dw, db) in enumerate(grads):
                for param, grad in [(net.weights[i], dw), (net.biases[i], db)]:
                    idx = np.unravel_index(np.argmax(abs(grad)), grad.shape)
                    old = param[idx]
                    param[idx] = old + 1e-6
                    plus = .5 * (net.predict(x) - .4) ** 2
                    param[idx] = old - 1e-6
                    minus = .5 * (net.predict(x) - .4) ** 2
                    param[idx] = old
                    self.assertAlmostEqual(grad[idx], (plus-minus)/2e-6, places=6)
            net.biases[-1][0] = np.nan
            with self.assertRaises(FloatingPointError):
                net.batch(x[None, :])

    def test_solver_against_game_tree(self):
        from copy import deepcopy

        def reference(game):
            values = {}
            for i in np.flatnonzero(game.board.ravel() == 0):
                child = deepcopy(game)
                child.play(*divmod(int(i), 3))
                if child.result is None:
                    values[i] = -max(reference(child).values())
                else:
                    values[i] = game.turn * child.result
            return values

        for mode in (0, 1):
            for mask in [(1, 0, 0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0, 1, 0)]:
                game = Game(mask + (mode,))
                for cell in (0, 3, 1, 4):
                    game.play(*divmod(cell, 3))
                outcomes = solver(game.config)
                self.assertEqual(outcomes(game.board.flat, game.turn), reference(game))
                if mask[0]:
                    self.assertEqual(outcomes(game.board.flat, game.turn)[2], 1-2*mode)

    def test_fixed_benchmark(self):
        bench = Benchmark("validation", 43)
        self.assertTrue((bench.meaningful.sum(axis=1) > 0).all())
        self.assertTrue(((bench.boards == 0).sum(axis=1) >= 2).all())
        shuffled = bench.inputs["shuffled"]
        self.assertTrue((shuffled != bench.actual).any(axis=1).all())
        self.assertEqual(set(map(tuple, shuffled)), set(map(tuple, bench.actual)))
        self.assertEqual(set(map(tuple, bench.inputs["constant"])), {datasets()["training"][0]})
        expected = bench.games(None, bench.actual)
        for supplied in bench.inputs.values():
            np.testing.assert_array_equal(expected, bench.games(None, supplied))
        for j, idx in enumerate(bench.ids):
            game = Game(bench.actual[idx])
            for ply in range(9):
                legal = game.board.ravel() == 0
                cell = np.where(legal, bench.priorities[ply, j], -np.inf).argmax()
                game.play(*divmod(int(cell), 3))
                if game.result is not None:
                    break
            self.assertEqual(expected.flat[j], game.result * bench.sides[j])

    def test_resume(self):
        with TemporaryDirectory(dir=".") as temp, contextlib.redirect_stdout(io.StringIO()):
            full = Path(temp) / "continuous"
            split = Path(temp) / "interrupted"
            run(full, smoke=True)
            run(split, smoke=True, stop_at=10)
            run(split, resume=True)
            final = "checkpoint_000020"
            for name in ("A", "B"):
                a, b = [Network.load(p / final / (name + ".npz")) for p in (full, split)]
                for x, y in zip(a.weights + a.biases, b.weights + b.biases):
                    np.testing.assert_array_equal(x, y)
            states = [json.loads((p / final / "state.json").read_text()) for p in (full, split)]
            for state in states:
                del state["elapsed"], state["seconds"]
                self.assertEqual(len(state["rows"]), 90)
                for row in state["rows"]:
                    del row["training_seconds"]
                    self.assertAlmostEqual(row["win"] + row["draw"] + row["loss"], 100)
                    self.assertEqual(row["meaningful_configs"], row["configurations"])
            self.assertEqual(*states)


if __name__ == "__main__":
    unittest.main()
