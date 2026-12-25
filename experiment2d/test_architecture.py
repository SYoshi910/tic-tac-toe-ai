"""Milestone 1 tests use only approved cached decisions and synthetic arrays."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiment2b4.data import keys
from .data import allowed, archive, examples
from .model import (Gated, Hypernetwork, budget_input, objective,
                    parameter_count, schedule, sigmoid)
from .specialist import Specialist

RULE = tuple(map(int, "111111100"))


class Verification(unittest.TestCase):
    def setUp(self):
        self.net = Hypernetwork(seed=3, width=6, shared=(5, 6, 7))
        self.batch = examples(RULE, 4)

    def test_production_shapes_and_initialization(self):
        net = Hypernetwork()
        self.assertEqual(sum(t.size for pair in net.params.values() for t in pair), 4502177)
        self.assertEqual(net.params["parameters"][0].shape, (34433, 128))
        self.assertEqual(net.params["architecture"][0].shape, (384, 128))
        p = net.generate(RULE, 89)
        self.assertEqual(p.gates.shape, (3, 128))
        self.assertLess(np.max(abs(p.gates-.5)), .10)
        for i, (w, b) in enumerate(p.layers):
            self.assertTrue(np.all(b == 0))
            expected = np.sqrt((2 if i < 3 else 1)/w.shape[1])
            self.assertTrue(.4 < w.std()/expected < 1.8)
        # No adjustment to the requested budget, even at maximum width.
        p.gates[:] = .5
        self.assertEqual(p.soft_count, 9025)
        self.assertEqual(p.compact().count, 34433)
        p.gates[:] = 1
        self.assertEqual(p.soft_count, 34433)

    def test_normalization_schedule_and_stable_sigmoid(self):
        for budget, x in [(50, 0), (500, .5), (5000, 1)]:
            self.assertAlmostEqual(budget_input(budget), x)
        for bad in [49, 5001, np.nan]:
            with self.assertRaises(ValueError):
                budget_input(bad)
        for epoch, pair in [(1,(0,0)), (5,(0,0)), (6,(.00016,0)), (15,(.016,0)),
                            (16,(.1*(11/25)**2,.05/225)), (30,(.1,.05))]:
            np.testing.assert_allclose(schedule(epoch), pair)
        with np.errstate(over="raise", invalid="raise"):
            np.testing.assert_array_equal(sigmoid(np.array([-1000., 0., 1000.])), [0.,.5,1.])

    def test_all_objective_derivatives(self, penalty="log"):
        net = self.net
        x, y, counts = self.batch
        self.assertGreater(len(set(counts)), 1)
        p, acts = net.forward(RULE, 50)
        _, inputs, _ = p.forward(x)
        # Check distance from the hinge and both networks' ReLU kinks.
        self.assertGreater(p.soft_count, 51)
        for key, a in zip(net.trunk, acts):
            w, b = net.params[key]
            self.assertGreater(abs(w@a+b).min(), 1e-4)
        for (w,b), a in zip(p.layers[:3], inputs):
            self.assertGreater(abs(a@w.T+b).min(), 1e-4)

        def components():
            player = net.generate(RULE, 50)
            err = player.batch(x)-y
            loss = np.mean([.5*np.mean(e**2) for e in np.split(err, counts.cumsum()[:-1])])
            g = player.gates
            a, b, c = g.sum(axis=1)
            size = (9+1)*a + (a+1)*b + (b+1)*c + (c+1)
            cost = np.log(size/50) if penalty == "log" else ((size-50)/50)**2
            return np.array([loss, cost, (g*(1-g)).mean()])

        # Separate each partial analytically by using the real schedule at
        # three epochs. Verify all three objectives, not just their sum.
        mix = np.array([[1, *schedule(t)] for t in (1, 15, 30)])
        passes = [net.gradients(RULE, 50, self.batch, t, penalty) for t in (1, 15, 30)]
        np.testing.assert_allclose([r[1]["total"] for r in passes], mix @ components())
        errors = np.zeros(4)
        checked = 0
        for name, pair in net.params.items():
            for j, array in enumerate(pair):
                weighted = np.array([r[2][name][j].ravel() for r in passes])
                analytical = np.linalg.solve(mix, weighted)
                for i in range(array.size):
                    old = array.flat[i]
                    array.flat[i] = old+1e-6
                    plus = components()
                    array.flat[i] = old-1e-6
                    minus = components()
                    array.flat[i] = old
                    numeric = (plus-minus)/2e-6
                    diff = analytical[:, i] - numeric
                    errors = np.maximum(errors, abs(np.r_[diff, mix[-1]@diff]))
                    checked += 1
        print(f"{penalty}: {checked} parameters. Max errors (prediction, budget, binary, total):", errors)
        self.assertLess(errors.max(), 1e-7)
        for name in net.params:
            self.assertGreater(np.linalg.norm(passes[2][2][name][0]), 0)
        before = mix[-1] @ components()
        net.step(passes[2][2], rate=1e-5)
        self.assertLess(mix[-1] @ components(), before)

    def test_squared(self):
        self.test_all_objective_derivatives("squared")

    def test_under_budget_and_single_forward(self):
        from .model import budget_term
        for size in (49., 50.):
            self.assertEqual(budget_term(size, 50), (0., 0.))
        self.assertEqual(budget_term(100., 50)[1], .01)
        with patch.object(self.net, "forward", wraps=self.net.forward) as call:
            player, losses, _ = self.net.gradients(RULE, 5000, self.batch, 30)
            call.assert_called_once()
        self.assertEqual(losses["budget"], 0)
        x, y, counts = self.batch
        _, _, gate_penalty = objective(player, player.batch(x), y, counts, 5000, 15)
        np.testing.assert_array_equal(gate_penalty, 0)
        self.net.params["architecture"][1][0] = np.inf
        with self.assertRaises(FloatingPointError):
            self.net.generate(RULE, 50)

    def test_physical_compaction(self):
        player = self.net.generate(RULE, 50)
        # Use nonzero biases so slicing and folding errors cannot hide.
        rng = np.random.default_rng(25)
        for _, b in player.layers:
            b[:] = rng.normal(size=b.size)
        x = self.batch[0]
        player.gates[:] = [[.5,.6,.2,.7,.1,.9], [.2,.4,.51,.9,.6,.1], [.8,.1,.2,.3,.1,.7]]
        for drop in (None, 0, 1, 2, "all"):
            g = player.gates.copy()
            if drop == "all":
                g[:] = .01
            elif drop is not None:
                g[drop] = .1
            for folded in (False, True):
                model = Gated(player.layers, g).compact(folded)
                keep = g >= .5
                masked = Gated(player.layers, g*keep if folded else keep.astype(float))
                np.testing.assert_allclose(model.batch(x), masked.batch(x), atol=1e-12)
                self.assertEqual(model.widths, tuple(keep.sum(axis=1)))
                self.assertEqual(model.count, parameter_count(model.widths))
                self.assertEqual(model.nbytes, model.count*8)
                self.assertEqual(model.collapsed, drop is not None)
                if model.collapsed:
                    self.assertAlmostEqual(np.ptp(model.batch(x)), 0.)
                if drop == "all":
                    self.assertEqual(model.count, 1)

    def test_portable(self):
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            folder = Path(tmp)
            shutil.copy(Path(__file__).with_name("specialist.py"), folder)
            p = self.net.generate(RULE, 89)
            for i in range(3):
                if i == 2:
                    p.gates[1] = 0
                model = p.compact(folded=i == 1)
                name = f"player{i}.npz"
                model.save(folder/name)
                with np.load(folder/name) as data:
                    self.assertEqual(len(data.files), 8)
                code = ("from specialist import Specialist; import json; "
                        f"print(json.dumps(Specialist.load('{name}').scores([0]*9)))")
                output = subprocess.check_output([sys.executable, "-I", "-c",
                    "import sys; sys.path.insert(0,'.'); "+code], cwd=folder)
                actual = json.loads(output)
                expected = model.scores([0]*9)
                np.testing.assert_allclose([actual[str(j)] for j in range(9)], list(expected.values()))

    def test_split_isolation(self):
        data = archive()
        self.assertEqual(set(data), {"training", "validation_a", "validation_b"})
        self.assertEqual([len(data[s][0]) for s in data], [76400, 19100, 3000])
        self.assertEqual(sum(v == "training" for v in allowed().values()), 382)
        self.assertEqual(sum(v == "validation_b" for v in allowed().values()), 60)
        seen = set()
        for rows, _ in data.values():
            inputs = keys(rows)
            self.assertTrue(seen.isdisjoint(inputs))
            seen.update(inputs)
        # Simulate an unknown rule without looking up or playing any test rule.
        with patch("experiment2d.data.allowed", return_value={}):
            with self.assertRaisesRegex(ValueError, "locked"):
                self.net.generate(RULE, 50)


if __name__ == "__main__":
    unittest.main()
