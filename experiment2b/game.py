"""Rules use row-major cell indices 0..8 and X=1, O=-1."""
import numpy as np
from main import make_move

LABELS = ("Top row", "Middle row", "Bottom row",
          "Left column", "Middle column", "Right column",
          "Main diagonal", "Anti-diagonal", "Reverse mode")
LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8),
         (0, 3, 6), (1, 4, 7), (2, 5, 8),
         (0, 4, 8), (2, 4, 6))


def validate(config):
    config = tuple(config)
    if len(config) != 9 or any(bit not in (0, 1) for bit in config):
        raise ValueError("Expected nine binary rule inputs")
    if not any(config[:8]):
        raise ValueError("Enable at least one line")
    return tuple(map(int, config))


def completed_lines(board, config, player):
    cells = board.flat
    return [line for enabled, line in zip(config[:8], LINES)
            if enabled and all(cells[i] == player for i in line)]


class Game:
    def __init__(self, config):
        self.config = validate(config)
        self.board = np.zeros((3, 3), dtype=int)
        self.turn = 1
        self.result = None  # None: ongoing, 0: draw, otherwise the winner
        self.lines = []

    def play(self, row, col):
        if self.result is not None or not (0 <= row < 3 and 0 <= col < 3):
            return False
        if not make_move(self.board, row, col, self.turn):
            return False
        self.lines = completed_lines(self.board, self.config, self.turn)
        if self.lines:
            self.result = -self.turn if self.config[8] else self.turn
        elif 0 not in self.board:
            self.result = 0
        else:
            self.turn *= -1
        return True
