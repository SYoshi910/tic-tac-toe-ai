"""Fixed benchmark fixtures. No training updates or training RNG use."""
import numpy as np

from .game import Game, LINES
from .minimax import solver
from .split import load


def datasets():
    members = load()
    return {name: sorted(c for c, split in members.items() if split == name)
            for name in ("training", "validation")}


def sample(config, rng):
    # Reject terminal prefixes. At most seven plies leaves at least two choices.
    while True:
        game = Game(config)
        for cell in rng.permutation(9)[:rng.integers(8)]:
            game.play(*divmod(int(cell), 3))
            if game.result is not None:
                break
        if game.result is None:
            return game.board.flatten() * game.turn


def choose(net, boards, rules, priorities):
    """One vectorized forward pass over legal afterstates, with fixed tie breaks."""
    row, cell = np.nonzero(boards == 0)
    if net is None:
        return np.where(boards == 0, priorities, -np.inf).argmax(axis=1)
    inputs = np.concatenate((boards[row], rules[row]), axis=1).astype(float)
    inputs[np.arange(len(row)), cell] = 1
    scores = np.full(boards.shape, -np.inf)
    scores[row, cell] = net.batch(inputs)
    tied = scores == scores.max(axis=1, keepdims=True)
    return np.where(tied, priorities, -np.inf).argmax(axis=1)


class Benchmark:
    def __init__(self, name, seed, positions=24, pairs=4):
        pools = datasets()
        configs = pools[name]  # No test pool is exposed.
        rng = np.random.default_rng(seed)
        self.actual = np.array(configs)
        self.n = len(configs)
        order = rng.permutation(self.n)
        shuffled = self.actual.copy()
        shuffled[order] = self.actual[np.roll(order, 1)]
        self.inputs = {"correct": self.actual, "shuffled": shuffled,
                       "constant": np.tile(pools["training"][0], (self.n, 1))}
        self.positions = positions
        boards, optimal, meaningful = [], [], []
        for config in configs:
            outcomes = solver(config)
            # Keep a contribution from every configuration in both averages.
            seen_decision = False
            for index in range(positions):
                board = sample(config, rng)
                values = outcomes(board, 1)
                if index == positions - 1 and not seen_decision:
                    while len(set(values.values())) == 1:
                        board = sample(config, rng)
                        values = outcomes(board, 1)
                best = max(values.values())
                boards.append(board)
                optimal.append([values.get(i) == best for i in range(9)])
                meaningful.append(min(values.values()) < best)
                seen_decision |= meaningful[-1]
        self.boards = np.array(boards)
        self.optimal = np.array(optimal)
        self.meaningful = np.array(meaningful).reshape(self.n, positions)
        self.ties = rng.random(self.boards.shape)
        self.ids = np.repeat(np.arange(self.n), pairs * 2)
        self.sides = np.tile([1, -1], self.n * pairs)
        self.priorities = rng.random((9, len(self.ids), 9))

    def games(self, net, supplied):
        # The true environment never reads supplied. All games start with X.
        rules = self.actual[self.ids]
        boards = np.zeros((len(self.ids), 9), dtype=int)
        result = np.zeros(len(boards), dtype=int)
        lines = np.array(LINES)
        for ply in range(9):
            turn = 1 if ply % 2 == 0 else -1
            active = np.flatnonzero(result == 0)
            if not len(active):
                break
            for ours in (True, False):
                rows = active[(self.sides[active] == turn) == ours]
                if len(rows):
                    moves = choose(net if ours else None, boards[rows] * turn,
                                   supplied[self.ids[rows]], self.priorities[ply, rows])
                    boards[rows, moves] = turn
            complete = (boards[active][:, lines] == turn).all(axis=2)
            finished = active[(complete & rules[active, :8].astype(bool)).any(axis=1)]
            result[finished] = turn * (1 - 2 * rules[finished, 8])
        return (result * self.sides).reshape(self.n, -1)

    def measure(self, net, condition="correct"):
        supplied = self.inputs[condition]
        moves = choose(net, self.boards, np.repeat(supplied, self.positions, axis=0), self.ties)
        hits = self.optimal[np.arange(len(moves)), moves].reshape(self.n, self.positions)
        outcomes = self.games(net, supplied)
        counts = self.meaningful.sum(axis=1)
        correct = (hits & self.meaningful).sum(axis=1)
        for mode, mask in [("all", np.ones(self.n, bool)), ("normal", self.actual[:, 8] == 0),
                           ("reverse", self.actual[:, 8] == 1)]:
            eligible = mask & (counts > 0)
            yield dict(mode=mode, configurations=int(mask.sum()),
                       accuracy=100 * hits[mask].mean(),
                       meaningful_accuracy=100 * (correct[eligible] / counts[eligible]).mean(),
                       meaningful_configs=int(eligible.sum()),
                       meaningful_positions=int(counts[mask].sum()),
                       win=100 * (outcomes[mask] == 1).mean(),
                       draw=100 * (outcomes[mask] == 0).mean(),
                       loss=100 * (outcomes[mask] == -1).mean())
