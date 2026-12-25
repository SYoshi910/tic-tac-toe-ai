"""Evaluation only. Each solver caches positions for one actual rule mask."""
from functools import lru_cache
import numpy as np

from .game import LINES, validate


def solver(config):
    rules = validate(config)
    lines = [sum(1 << c for c in line) for i, line in enumerate(LINES) if rules[i]]
    completion = -1 if rules[8] else 1

    @lru_cache(maxsize=None)
    def value(mine, theirs):
        # The opponent just moved. Resolve a line before checking for a draw.
        if any(theirs & line == line for line in lines):
            return -completion
        if mine | theirs == 511:
            return 0
        best = -1
        for i in range(9):
            bit = 1 << i
            if not (mine | theirs) & bit:
                best = max(best, -value(theirs, mine | bit))
                if best == 1:
                    break
        return best

    def outcomes(board, turn):
        board = np.asarray(board).reshape(9)
        mine = sum(1 << i for i, x in enumerate(board) if x == turn)
        theirs = sum(1 << i for i, x in enumerate(board) if x == -turn)
        if any(bits & line == line for bits in (mine, theirs) for line in lines):
            return {}
        return {i: -value(theirs, mine | (1 << i)) for i, x in enumerate(board) if not x}

    return outcomes
