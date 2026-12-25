import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from experiment2b.game import Game
from experiment2b.split import load
from .generate import Hypernetwork, ARCH
from .specialist import Specialist, SHAPES

RULE = tuple(map(int, '111111100'))


class Tests(unittest.TestCase):
    def test_sizes_and_reproduction(self):
        for name, total in zip(ARCH, (18905, 22233, 14553, 8553)):
            h = Hypernetwork(name)
            self.assertEqual(sum(w.size+b.size for w,b in h.layers), total)
            p = h.generate(RULE)
            for k, shape in SHAPES.items():
                self.assertEqual(getattr(p,k).shape, shape)
            self.assertEqual(p.vector().size, 89)
            np.testing.assert_array_equal(p.vector(), Hypernetwork(name).generate(RULE).vector())
            self.assertFalse(np.array_equal(p.vector(), h.generate(RULE[:8]+(1,)).vector()))

    def test_layout(self):
        p = Specialist(np.arange(89))
        self.assertEqual(p.W1[-1,-1], 71)
        self.assertEqual(p.b1[0], 72)
        self.assertEqual(p.W2[0,0], 80)
        self.assertEqual(p.b2[0], 88)

    def test_lock(self):
        h = Hypernetwork('B')
        for cfg, pool in load().items():
            if pool == 'test':
                with self.assertRaises(ValueError):
                    h.generate(cfg)

    def test_inputs(self):
        for invalid in [(0,)*9, RULE+(1,), RULE[:-1]+(2,)]:
            with self.assertRaises(ValueError):
                Hypernetwork('E').generate(invalid)
        with self.assertRaises(ValueError):
            Hypernetwork('C').generate(RULE).predict([0]*18)

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'player.npz'
            for name in ARCH:
                net = Hypernetwork(name).generate(RULE)
                net.save(path)
                restored = Specialist.load(path)
                np.testing.assert_array_equal(net.vector(), restored.vector())
                self.assertEqual(net.scores([0]*9), restored.scores([0]*9))

    def test_isolated(self):
        with tempfile.TemporaryDirectory() as d:
            shutil.copy(Path(__file__).with_name('specialist.py'), d)
            Hypernetwork('D').generate(RULE).save(Path(d)/'player.npz')
            result = subprocess.check_output([sys.executable,'-I','specialist.py','player.npz',json.dumps([0]*9)],cwd=d)
            self.assertIn(b'Choice:',result)

    def test_all_allowed_games(self):
        for name in ARCH:
            h = Hypernetwork(name)
            for cfg,pool in load().items():
                if pool=='test':
                    continue
                game=Game(cfg)
                agent=h.generate(cfg)
                while game.result is None:
                    self.assertTrue(game.play(*agent.choose_move(game.board,game.turn)))
                self.assertIn(game.result,(-1,0,1))
