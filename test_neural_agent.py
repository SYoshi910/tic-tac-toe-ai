"""Technical checks only. No training or evaluation games."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from neural_agent import NeuralAgent, epsilon, fixtures


class NeuralTests(unittest.TestCase):
    def test_gradients(self):
        net = NeuralAgent(seed=17)
        x = np.array([1., -1., 0., 0., 1., -1., 0., 0., 1.])
        target = -.64
        loss, gradients = net.gradients(x, target)
        self.assertAlmostEqual(loss, .5 * (net.predict(x) - target) ** 2)
        h = 1e-6
        errors = []
        for i, pair in enumerate(gradients):
            for array, analytic in zip((net.weights[i], net.biases[i]), pair):
                for pos in np.ndindex(array.shape):
                    old = array[pos]
                    array[pos] = old + h
                    plus = .5 * (net.predict(x) - target) ** 2
                    array[pos] = old - h
                    minus = .5 * (net.predict(x) - target) ** 2
                    array[pos] = old
                    errors.append(abs((plus - minus) / (2 * h) - analytic[pos]))
        print(f"{len(errors)} derivatives, maximum absolute error {max(errors):.3g}")
        self.assertLess(max(errors), 1e-7)
        expected = [w - .1 * pair[0] for w, pair in zip(net.weights, gradients)]
        net.sgd(x, target)
        for actual, reference in zip(net.weights, expected):
            np.testing.assert_allclose(actual, reference)

    def test_schedule(self):
        for game, expected in [(0, 1), (37500, .75), (75000, .5), (82500, .35),
                               (90000, .2), (94500, .125), (99000, .05), (100000, .05)]:
            self.assertAlmostEqual(epsilon(game), expected)
        games = fixtures(23)
        self.assertEqual(games, fixtures(23))
        self.assertEqual(Counter(games), {("random", 1): 30000, ("random", -1): 30000,
                                          ("pattern", 1): 20000, ("pattern", -1): 20000})

    def test_checkpoint(self):
        net = NeuralAgent(seed=9)
        x = np.arange(9) % 3 - 1
        with TemporaryDirectory(dir=".") as folder:
            path = Path(folder) / "test.npz"
            net.save(path)
            restored = NeuralAgent.load(path, seed=10)
            for state in (x, -x, x[::-1]):
                self.assertEqual(net.predict(state), restored.predict(state))

    def test_decisions(self):
        net = NeuralAgent(seed=4)
        board = np.array([[1, -1, 0], [0, -1, 1], [1, 0, 0]])
        original = board.copy()
        with patch.object(net, "predict", side_effect=[-2, -1, -.5, -3]) as predict:
            self.assertEqual(net.choose_move(board, -1), (2, 1))
            trial = -board.copy()
            trial[2, 1] = 1
            np.testing.assert_array_equal(predict.call_args_list[2].args[0], trial.flatten())
        np.testing.assert_array_equal(board, original)

    def test_discount_order_and_nonfinite(self):
        net = NeuralAgent(seed=2)
        with patch.object(net, "sgd", return_value=0) as step:
            net.learn(["a", "b", "c"], -1)
            self.assertEqual([c.args[0] for c in step.call_args_list], ["c", "b", "a"])
            np.testing.assert_allclose([c.args[1] for c in step.call_args_list], [-1, -.8, -.64])
        for bad in (np.inf, np.nan):
            net.biases[0][0] = bad
            with self.assertRaises(FloatingPointError):
                net.predict(np.ones(9))


if __name__ == "__main__":
    unittest.main()
