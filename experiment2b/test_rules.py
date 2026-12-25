import unittest
from collections import Counter

import numpy as np

from .game import Game, LINES
from .split import generate, load, verify
from .play import Explorer, SWITCHES, SAMPLES, RESET, center


def single(index, reverse=0):
    return tuple(int(i == index) for i in range(8)) + (reverse,)


class RulesTests(unittest.TestCase):
    def test_all_lines_both_players_and_modes(self):
        for i, line in enumerate(LINES):
            others = [n for n in range(9) if n not in line]
            for mode in (0, 1):
                for player in (1, -1):
                    game = Game(single(i, mode))
                    a, b, c = line
                    moves = [a, others[0], b, others[1], c]
                    if player == -1:
                        moves.insert(0, others[2])
                    for cell in moves:
                        self.assertIsNone(game.result)
                        self.assertTrue(game.play(*divmod(cell, 3)))
                    self.assertEqual(game.result, -player if mode else player)
                    self.assertEqual(game.lines, [line])
                    self.assertFalse(game.play(*divmod(others[3], 3)))

    def test_inactive_lines_and_draw(self):
        for mode in (0, 1):
            game = Game(single(3, mode))
            for cell in (0, 3, 1, 4, 2, 5, 6, 7, 8):
                self.assertIsNone(game.result)
                game.play(*divmod(cell, 3))
            self.assertEqual(game.result, 0)

    def test_last_move_beats_draw(self):
        game = Game(single(2, 1))
        for cell in (0, 1, 3, 2, 6, 4, 7, 5, 8):
            game.play(*divmod(cell, 3))
        self.assertEqual(game.result, -1)

    def test_invalid_inputs_and_moves(self):
        for config in [(0,) * 9, (0,) * 8 + (1,), (1,) * 8, (2,) * 9]:
            with self.assertRaises(ValueError):
                Game(config)
        game = Game(single(0))
        game.play(0, 0)
        for pos in [(0, 0), (-1, 2), (3, 1)]:
            self.assertFalse(game.play(*pos))
        self.assertEqual(game.turn, -1)


class SplitTests(unittest.TestCase):
    def test_saved_split(self):
        groups = generate(42)
        self.assertEqual([len(groups[n]) for n in ("training", "validation", "test")],
                         [45, 10, 10])
        self.assertEqual(load(), verify(groups))
        self.assertEqual(Counter(load().values()), dict(training=382, validation=60, test=68))

    def test_symmetry_independently_with_numpy(self):
        members = load()
        self.assertEqual(len(members), 510)
        grid = np.arange(9).reshape(3, 3)
        for config, name in members.items():
            active = {frozenset(line) for bit, line in zip(config, LINES) if bit}
            self.assertTrue(active)
            for base in (grid, np.fliplr(grid)):
                for k in range(4):
                    cells = np.rot90(base, k).flatten()
                    mask = tuple(int(frozenset(cells[list(line)]) in active) for line in LINES)
                    for mode in (0, 1):
                        self.assertEqual(members[mask + (mode,)], name)

    def test_interface(self):
        app = Explorer()
        for name, rect in SAMPLES.items():
            app.click(rect.center)
            self.assertEqual(app.dataset, name)
            app.click(center(0))
            self.assertEqual(app.game.turn, -1)
            app.click(RESET.center)
            self.assertEqual(app.game.turn, 1)
        for i, switch in enumerate(SWITCHES):
            old = app.config
            app.click(switch.center)
            self.assertEqual([j for j in range(9) if old[j] != app.config[j]], [i])
        for config, name in app.members.items():
            if name == "test":
                app.select(config)
                app.click(center(4))
                app.click(RESET.center)
                self.assertIsNone(app.game)


if __name__ == "__main__":
    unittest.main()
