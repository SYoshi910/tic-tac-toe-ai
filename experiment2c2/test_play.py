"""Interaction tests using saved generators. No training."""
import unittest
from unittest.mock import patch

import numpy as np

from .play import LiveMatch, MODELS, VERSIONS, RESET, SIDES, SWITCHES, SAMPLES, center


class PlayTests(unittest.TestCase):
    def setUp(self):
        self.app = LiveMatch()

    def test_all_switches_generate_fresh_player(self):
        app = self.app
        for i, switch in enumerate(SWITCHES):
            for cfg, pool in app.members.items():
                changed = list(cfg)
                changed[i] ^= 1
                if pool in SAMPLES and app.members.get(tuple(changed)) in SAMPLES:
                    break
            else:
                self.fail("No unlocked toggle")
            app.select(cfg)
            old = app.player
            previous = app.generation
            app.click(center(0))
            app.click(switch.center)
            self.assertEqual(app.generation, previous+1)
            self.assertEqual(app.config, tuple(changed))
            self.assertIsNone(app.reply_at)
            self.assertFalse(app.game.board.any())
            self.assertIsNot(old, app.player)
            expected = app.generators[app.name, app.version].generate(app.config)
            np.testing.assert_array_equal(app.player.vector(), expected.vector())
            app.click(switch.center)
            self.assertIsNot(old, app.player)
            np.testing.assert_array_equal(old.vector(), app.player.vector())

    def test_all_models_both_sides_and_restart(self):
        app = self.app
        for ver, button in VERSIONS.items():
            app.click(button.center)
            for name, rect in MODELS.items():
                app.click(rect.center)
                self.assertEqual((name, ver), (app.name, app.version))
                for side, control in SIDES.items():
                    app.click(control.center)
                    app.click(RESET.center)
                    player = app.player
                    if side == 1:
                        app.click(center(4))
                    expected = player.choose_move(app.game.board, -side)
                    app.click(center(1))
                    app.update(app.reply_at)
                    self.assertIs(player, app.player)
                    self.assertEqual(app.game.board[expected], -side)
                    self.assertEqual(app.game.turn, side)
                    app.click(RESET.center)
                    self.assertIs(player, app.player)

    def test_lock_cancels_pending_turn(self):
        app = self.app
        app.click(center(0))
        deadline = app.reply_at
        gen = app.generators[app.name, app.version]
        with patch.object(gen, "generate", side_effect=AssertionError("Locked")):
            for cfg, pool in app.members.items():
                if pool == "test":
                    app.select(cfg)
                    app.update(deadline)
                    self.assertIsNone(app.game)
                    self.assertIsNone(app.player)
            app.select((0,)*9)
            self.assertIsNone(app.player)
        for pool, rect in SAMPLES.items():
            app.click(rect.center)
            self.assertEqual(app.dataset, pool)
            self.assertIsNotNone(app.player)


if __name__ == "__main__":
    unittest.main()
