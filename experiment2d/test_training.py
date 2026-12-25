"""Milestone 2 checks. No full training and no final test fixtures."""
import contextlib
import csv
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiment2b4.evaluation import Decisions
from .data import examples, allowed
from .evaluation import score, blocks, comparison89
from .model import Hypernetwork, schedule
from .storage import epoch_plan, groups, gather, fixtures, read_model, monitoring_rules, BUDGETS
from .train import run, settings

RULE = tuple(map(int, "111111100"))


class MilestoneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sets = fixtures()

    def test_measured_gradient_components(self):
        net = Hypernetwork(seed=3, width=6, shared=(5,6,7))
        batch = examples(RULE, 4)
        for penalty in ("log", "squared"):
            stats = {}
            with patch.object(net, "forward", wraps=net.forward) as forward:
                net.gradients(RULE,50,batch,30,penalty,stats)
                forward.assert_called_once()
            epochs = (1,15,30)
            vectors = []
            for t in epochs:
                grads = net.gradients(RULE,50,batch,t,penalty)[-1]
                vectors.append(np.concatenate([a.ravel() for pair in grads.values() for a in pair]))
            mix = np.array([[1,*schedule(t)] for t in epochs])
            # Materialize each partial independently of the production norm shortcut.
            actual = np.linalg.norm(np.linalg.solve(mix, vectors), axis=1)
            for k, norm, weight in zip(("prediction","budget","binary"), actual, mix[-1]):
                self.assertAlmostEqual(stats[k+"_raw_l2"], norm, places=10)
                self.assertAlmostEqual(stats[k+"_weighted_l2"], norm*weight, places=10)

    def test_plan(self):
        s = self.sets["training"]
        pool = groups(s)
        rng = np.random.default_rng(42)
        a = epoch_plan(pool, rng)
        b = epoch_plan(pool, np.random.default_rng(42))
        self.assertEqual(len(a), 1528)
        seen = []
        for (rule, ids, budget), (rule2, ids2, budget2) in zip(a,b):
            self.assertEqual((rule, budget), (rule2, budget2))
            self.assertTrue(50 <= budget <= 5000)
            self.assertEqual(len(ids), 50)
            self.assertTrue(np.array_equal(ids, ids2))
            self.assertTrue((s.rows[ids,9:] == rule).all())
            self.assertEqual(allowed()[rule], "training")
            seen.extend(ids)
        self.assertEqual(sorted(seen), list(range(76400)))
        self.assertNotEqual(a[0][2], epoch_plan(pool, rng)[0][2])
        x, y, counts = gather(s, a[0][0], a[0][1])
        self.assertEqual(len(x), len(y))
        self.assertEqual(len(x), counts.sum())

    def test_fixed_metrics_and_collapse(self):
        subset = monitoring_rules()
        self.assertEqual(len(subset),24)
        sliced = blocks(self.sets, subset)
        net = Hypernetwork(seed=3, width=6, shared=(5,6,7))
        for name, original in self.sets.items():
            rule = next(c for c in subset if name in sliced[c])
            block = sliced[rule][name]
            indices = np.flatnonzero((original.rows[:,9:] == rule).all(axis=1))
            legacy = Decisions(original.rows[indices], original.targets[indices], 42)
            legacy.ties = original.ties[indices]
            p = net.generate(rule, 89)
            p.gates[0] = 0.
            hard = p.compact()
            self.assertTrue(hard.collapsed)
            current = score(hard, block)
            self.assertEqual(current["score_range"], 0.)
            class Adapter:
                def batch(self, x):
                    return hard.batch(x[:,:9])
            prior = next(legacy.measure(Adapter()))
            for key in ("accuracy", "meaningful_accuracy", "regret", "mse"):
                self.assertAlmostEqual(prior[key],current[key])
            self.assertAlmostEqual(prior["decision_loss"], current["prediction_loss"])

    def test_budget_claim_guard(self):
        rows = [dict(form="binary", budget=b, dataset="validation_b", actual_count=89,
                     collapsed=False, meaningful_accuracy=95., meaningful=10)
                for b in BUDGETS for _ in range(60)]
        self.assertTrue(comparison89(rows)[0]["above_reference_with_full_coverage"])
        rows[0]["actual_count"] = 90
        first = comparison89(rows)[0]
        self.assertEqual(first["at_most_89"], 59)
        self.assertFalse(first["above_reference_with_full_coverage"])

    def test_interrupted_smoke(self):
        with tempfile.TemporaryDirectory(dir=".") as temp, contextlib.redirect_stdout(io.StringIO()):
            a, b = Path(temp)/"continuous", Path(temp)/"resumed"
            cfg = settings(smoke=True)
            with patch("experiment2d.train.fixtures", return_value=self.sets):
                run(a, cfg)
                run(b, cfg, stop_after=2)
                run(b)
            left, right = a/"epoch_001", b/"epoch_001"
            for name in ("gradients.csv","updates.csv","metrics.csv","comparison89.csv"):
                self.assertEqual((left/name).read_bytes(), (right/name).read_bytes())
            model, state = read_model(left/"model.npz")
            resumed, saved = read_model(right/"model.npz")
            self.assertEqual(state["rng"], saved["rng"])
            for k in model.params:
                for v, w in zip(model.params[k], resumed.params[k]):
                    np.testing.assert_array_equal(v, w)
            with (b/"gradients.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),2)
            self.assertEqual(float(rows[0]["budget_weighted_l2"]),0.)


if __name__ == "__main__":
    unittest.main()
