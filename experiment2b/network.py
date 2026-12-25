"""18-input adaptation of Gen 2, sharing its manual gradients and SGD."""
import numpy as np

from neural_agent import NeuralAgent, check_finite, epsilon, SCHEDULE
from .game import Game

ARCH = {"A": (32, 16), "B": (64, 32, 16)}
DECAY = tuple((2 * game, value) for game, value in SCHEDULE)


class Network(NeuralAgent):
    def __init__(self, name, seed):
        self.name = name
        self.sizes = (18, *ARCH[name], 1)
        self.learning_rate = 0.1
        self.gamma = 0.8
        self.rng = np.random.default_rng(seed)
        self.weights, self.biases = [], []
        for n, m in zip(self.sizes, self.sizes[1:]):
            self.weights.append(self.rng.normal(0, np.sqrt(2 / n), (m, n)))
            self.biases.append(np.zeros(m))

    @staticmethod
    def state(board, player, config):
        return np.concatenate((board.ravel() * player, config)).astype(float)

    def batch(self, x):
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = x @ w.T + b
            check_finite(f"{self.name} layer {i+1}", x)
            if i < len(self.weights) - 1:
                x = np.maximum(x, 0)
        return x[:, 0]

    def choose_move(self, board, player, config, exploration=0.0):
        legal = np.flatnonzero(board.ravel() == 0)
        if exploration and self.rng.random() < exploration:
            move = self.rng.choice(legal)
        else:
            states = np.tile(self.state(board, player, config), (len(legal), 1))
            states[np.arange(len(legal)), legal] = 1
            scores = self.batch(states)
            move = self.rng.choice(legal[scores == scores.max()])
        return divmod(int(move), 3)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            name = next(k for k, widths in ARCH.items() if tuple(data["sizes"]) == (18, *widths, 1))
            net = cls(name, 0)
            for i, (w, b) in enumerate(zip(net.weights, net.biases)):
                for key, dest in [(f"W{i}", w), (f"b{i}", b)]:
                    src = data[key]
                    check_finite(key, src)
                    if src.shape != dest.shape:
                        raise ValueError(f"Bad shape for {key}")
                    dest[:] = src
            return net


def train_game(net, config, side, index, opponent):
    game = Game(config)
    history = []
    while game.result is None:
        if game.turn == side:
            move = net.choose_move(game.board, side, config, epsilon(index, DECAY))
            game.play(*move)
            history.append(net.state(game.board, side, config))
        else:
            legal = np.flatnonzero(game.board.ravel() == 0)
            game.play(*divmod(int(opponent.choice(legal)), 3))
    return net.learn(history, side * game.result)
