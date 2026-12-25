"""Small technical tests. No full training run."""
import contextlib
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiment2b.split import load
from experiment2c.generate import ARCH, Hypernetwork
from experiment2c.specialist import Specialist, SHAPES
from .data import batches, gather, groups, read_data
from .model import Generator, specialist_gradient
from .train import latest, read_json, run

RULE = tuple(map(int, "111111100"))


def loss(player, x, y, counts):
    # Independent reference: split by decision instead of per-move weights.
    h = np.maximum(0, x @ player.W1.T + player.b1)
    errors = ((h @ player.W2.T + player.b2).ravel() - y) ** 2
    return .5 * np.mean([a.mean() for a in np.split(errors, counts.cumsum()[:-1])])


def differences(param, expected, objective):
    errors = []
    for idx in np.ndindex(param.shape):
        old = param[idx]
        param[idx] = old + 1e-6
        plus = objective()
        param[idx] = old - 1e-6
        minus = objective()
        param[idx] = old
        errors.append(abs((plus-minus)/2e-6 - expected[idx]))
    return max(errors)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sets, _ = read_data()
        cls.groups = groups(cls.sets["training"])
        cls.batch = (RULE, *gather(cls.sets["training"], RULE, np.array(cls.groups[RULE][:5])))

    def test_coverage(self):
        order = batches(self.groups, 50, np.random.default_rng(42))
        self.assertEqual(len(order), 1528)
        train = self.sets["training"]
        seen = []
        for rule, ids in order:
            self.assertEqual(len(ids), 50)
            self.assertTrue((train.rows[ids, 9:] == rule).all())
            seen.extend(ids)
        np.testing.assert_array_equal(sorted(seen), np.arange(76400))
        for i, idx in enumerate(order[0][1]):
            x, y, counts = gather(train, *order[0])
            selected = slice(counts[:i].sum(), counts[:i+1].sum())
            ref, target = train.board(idx)
            np.testing.assert_array_equal(x[selected], ref[:, :9])
            np.testing.assert_array_equal(y[selected], target)

    def test_gradients(self):
        _, x, y, counts = self.batch
        for key in ARCH:
            net = Generator(key)
            p, acts = net.forward(RULE)
            np.testing.assert_array_equal(p.vector(), Hypernetwork(key).generate(RULE).vector())
            # Fixed example chosen away from the corners of both ReLU stacks.
            for a, (w, b) in zip(acts, net.layers[:-1]):
                self.assertGreater(abs(w @ a + b).min(), 1e-5)
            self.assertGreater(abs(x @ p.W1.T + p.b1).min(), 1e-5)
            value, grads, dtheta, _, _ = net.gradients(*self.batch)
            self.assertAlmostEqual(value, loss(p, x, y, counts))
            vector = p.vector()
            err = differences(vector, dtheta, lambda: loss(Specialist(vector), x, y, counts))
            for layer, pair in zip(net.layers, grads):
                self.assertGreater(np.linalg.norm(pair[0]), 0)
                for param, expected in zip(layer, pair):
                    err = max(err, differences(param, expected,
                              lambda: loss(net.generate(RULE), x, y, counts)))
            print(f"{key} maximum absolute derivative error {err:.3g}")
            self.assertLess(err, 1e-7)
            with patch.object(net, "forward", wraps=net.forward) as forward:
                net.step(self.batch, 1e-6)
                forward.assert_called_once()
            self.assertLess(loss(net.generate(RULE), x, y, counts), value)

    def test_average_and_layout(self):
        _, x, y, counts = self.batch
        self.assertGreater(len(set(counts)), 1)
        p = Specialist(np.arange(89, dtype=float))
        expected = [np.arange(72).reshape(8, 9), np.arange(72,80),
                    np.arange(80,88).reshape(1,8), np.array([88])]
        for k, tensor in zip(SHAPES, expected):
            np.testing.assert_array_equal(getattr(p, k), tensor)
        p = Generator("D").generate(RULE)
        parts = []
        start = 0
        for n in counts:
            parts.append(specialist_gradient(p, x[start:start+n], y[start:start+n], np.array([n]))[1])
            start += n
        np.testing.assert_allclose(specialist_gradient(p, x, y, counts)[1], np.mean(parts, axis=0),
                                   atol=1e-12)

    def test_export(self):
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path = Path(tmp)
            net = Generator("E")
            net.step(self.batch, .03)
            net.save(path/"net.npz")
            player = Generator.load(path/"net.npz").generate(RULE)
            solo = path/"isolated"
            solo.mkdir()
            player.save(solo/"player.npz")
            shutil.copy(Path(__file__).parents[1]/"experiment2c"/"specialist.py", solo)
            result = subprocess.check_output([sys.executable, "-I", "specialist.py", "player.npz",
                                              "[0,0,0,0,0,0,0,0,0]"], cwd=solo)
            self.assertIn(b"Choice:", result)
            np.testing.assert_array_equal(player.vector(), Specialist.load(solo/"player.npz").vector())

    def test_locked_and_nonfinite(self):
        net = Generator("B")
        for cfg, pool in load().items():
            if pool == "test":
                self.assertNotIn(cfg, self.groups)
                with self.assertRaisesRegex(ValueError, "locked"):
                    net.forward(cfg)
                with self.assertRaisesRegex(ValueError, "locked"):
                    net.generate(cfg)
        net.layers[0][1][0] = np.nan
        with self.assertRaises(FloatingPointError):
            net.step(self.batch, .03)
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            with self.assertRaises(FileNotFoundError):
                read_data(Path(tmp))
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_resume(self):
        from experiment2b4.evaluation import original
        sets = (self.sets, read_data()[1])
        settings = dict(epochs=2, batch_size=50, learning_rate=.03, seed=42, smoke=True)
        with contextlib.ExitStack() as stack:
            tmp = stack.enter_context(tempfile.TemporaryDirectory(dir="."))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch("experiment2c2.train.original", return_value=original()))
            stack.enter_context(patch("experiment2c2.train.read_data", return_value=sets))
            stack.enter_context(patch("experiment2c2.train.measure", return_value={}))
            left, right = Path(tmp)/"continuous", Path(tmp)/"resumed"
            run(left, settings)
            run(right, settings, stop_at=1)
            run(right, None, resume=True)
            for field in ("rng", "order_hash", "best"):
                self.assertEqual(latest(left)[field], latest(right)[field])
            for name in ARCH:
                for folder in ("best", "final"):
                    a, b = [Generator.load(r/folder/(name+".npz")) for r in (left,right)]
                    for pair1, pair2 in zip(a.layers, b.layers):
                        for v, w in zip(pair1, pair2):
                            np.testing.assert_array_equal(v, w)
            for table in ("metrics", "original_2b"):
                a, b = [read_json(r/"epoch_0002"/"metrics.json")[table] for r in (left,right)]
                for row in a+b:
                    del row["training_seconds"]
                self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
