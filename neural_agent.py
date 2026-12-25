"""Gen 2. Run python neural_agent.py --help for commands."""
import argparse
import json
import csv
import random
from pathlib import Path

import numpy as np

from match import Match
from pattern_agent import PatternAgent

SCHEDULE = ((0, 1.0), (75000, .50), (90000, .20), (99000, .05), (100000, .05))


def epsilon(game, schedule=SCHEDULE):
    indices, values = zip(*schedule)
    return float(np.interp(game, indices, values))


def check_finite(name, value):
    if not np.isfinite(value).all():
        raise FloatingPointError(f"NaN or infinity in {name}, shape={np.shape(value)}")


class NeuralAgent:
    def __init__(self, hidden=(32, 16), learning_rate=0.1, gamma=0.8, seed=None):
        self.sizes = (9, *hidden, 1)
        if any(n < 1 for n in self.sizes) or not 0 <= gamma <= 1:
            raise ValueError("Use positive layer widths and gamma in [0, 1]")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)
        self.weights = []
        self.biases = []
        for inputs, outputs in zip(self.sizes, self.sizes[1:]):
            self.weights.append(self.rng.normal(0, np.sqrt(2 / inputs), (outputs, inputs)))
            self.biases.append(np.zeros(outputs))

    @staticmethod
    def state(board, player):
        return board.flatten().astype(float) * player

    def forward(self, x):
        # Save each layer's input and pre-activation for backpropagation.
        activations = [x]
        linear = []
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = w @ activations[-1] + b
            check_finite(f"layer {i + 1} forward pass", z)
            linear.append(z)
            activations.append(np.maximum(z, 0) if i < len(self.weights) - 1 else z)
        return activations, linear

    def predict(self, x):
        activations, _ = self.forward(x)
        return float(activations[-1][0])

    def gradients(self, x, target):
        activations, linear = self.forward(x)
        delta = activations[-1] - target
        loss = 0.5 * delta[0] ** 2
        check_finite("loss", loss)
        gradients = [None] * len(self.weights)
        for i in reversed(range(len(self.weights))):
            dw = np.outer(delta, activations[i])
            db = delta.copy()
            check_finite(f"layer {i + 1} weight gradient", dw)
            check_finite(f"layer {i + 1} bias gradient", db)
            gradients[i] = (dw, db)
            if i:
                delta = (self.weights[i].T @ delta) * (linear[i - 1] > 0)
        return float(loss), gradients

    def sgd(self, x, target):
        loss, gradients = self.gradients(x, target)
        for i, (dw, db) in enumerate(gradients):
            self.weights[i] -= self.learning_rate * dw
            self.biases[i] -= self.learning_rate * db
            check_finite(f"layer {i + 1} weights", self.weights[i])
            check_finite(f"layer {i + 1} biases", self.biases[i])
        return loss

    def choose_move(self, board, player, exploration=0.0):
        legal = [tuple(pos) for pos in np.argwhere(board == 0)]
        if not legal:
            raise ValueError("No legal moves")
        if exploration > 0 and self.rng.random() < exploration:
            return legal[self.rng.integers(len(legal))]
        scores = {}
        for row, col in legal:
            trial = board.copy()
            trial[row, col] = player
            scores[row, col] = self.predict(self.state(trial, player))
        best = max(scores.values())
        tied = [move for move, value in scores.items() if value == best]
        return tied[self.rng.integers(len(tied))]

    def learn(self, states, reward):
        losses = []
        for k, state in enumerate(reversed(states)):
            target = reward * self.gamma ** k
            try:
                losses.append(self.sgd(state, target))
            except FloatingPointError as error:
                raise FloatingPointError(f"k={k}, target={target}, state={state}: {error}") from error
        return losses

    def max_weight(self):
        return max(float(np.max(np.abs(w))) for w in self.weights)

    def save(self, path):
        arrays = {}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            arrays[f"W{i}"] = w
            arrays[f"b{i}"] = b
        np.savez(path, sizes=self.sizes, learning_rate=self.learning_rate,
                 gamma=self.gamma, **arrays)

    @classmethod
    def load(cls, path, seed=None):
        with np.load(path, allow_pickle=False) as data:
            agent = cls(data["sizes"][1:-1], float(data["learning_rate"]),
                        float(data["gamma"]), seed)
            for i, (w, b) in enumerate(zip(agent.weights, agent.biases)):
                for key, array in [(f"W{i}", w), (f"b{i}", b)]:
                    value = data[key]
                    if value.shape != array.shape:
                        raise ValueError(f"Invalid shape for {key}")
                    check_finite(key, value)
                    array[:] = value
        return agent


def fixtures(seed):
    games = [(opponent, side)
             for opponent, count in [("random", 60000), ("pattern", 40000)]
             for side in (1, -1) for _ in range(count // 2)]
    random.Random(seed).shuffle(games)
    return games


def play_game(agent, opponent, side, exploration=0.0, record=False):
    match = Match()
    states = []
    while match.result is None:
        if match.turn == side:
            match.play(*agent.choose_move(match.board, side, exploration))
            if record:
                states.append(agent.state(match.board, side))
        elif opponent is None:
            match.random_move()
        else:
            match.play(*opponent.choose_move(match.board, -side))
    return match.result * side, states


def train(agent, pattern, output, seed, schedule=SCHEDULE):
    random.seed(seed)  # Existing random and PatternAgent policies use Python random.
    opponents = {"random": None, "pattern": pattern}
    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob("checkpoint_*.npz")):
        raise FileExistsError("Choose a fresh output directory for this run")
    counts = {1: 0, -1: 0, 0: 0}
    losses = []
    with (output / "metrics.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["games", "epsilon", "mean_loss", "win_pct", "loss_pct",
                         "draw_pct", "max_abs_weight"])
        for index, (name, side) in enumerate(fixtures(seed)):
            completed = index + 1
            eps = epsilon(index, schedule)
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    reward, states = play_game(agent, opponents[name], side, eps, record=True)
                    losses.extend(agent.learn(states, reward))
                    counts[reward] += 1
                    if completed % 1000 == 0:
                        mean = float(np.mean(losses))
                        check_finite("mean loss", mean)
                        rates = [counts[r] * 100 / 1000 for r in (1, -1, 0)]
                        maximum = agent.max_weight()
                        writer.writerow([completed, eps, mean, *rates, maximum])
                        file.flush()
                        print(f"{completed:6d}  epsilon={eps:.6f}  loss={mean:.6g}  "
                              f"W/L/D={rates[0]:.1f}%/{rates[1]:.1f}%/{rates[2]:.1f}%  "
                              f"max|W|={maximum:.6g}", flush=True)
                        losses.clear()
                        counts = {1: 0, -1: 0, 0: 0}
                    if completed % 10000 == 0:
                        agent.save(output / f"checkpoint_{completed}.npz")
            except FloatingPointError as error:
                raise FloatingPointError(
                    f"Training stopped at game {completed}, opponent={name}, side={side}, "
                    f"epsilon={eps}, max|W|={agent.max_weight()}: {error}") from error


def evaluate(agent, opponent, games):
    if games < 1:
        raise ValueError("Specify a positive number of games per side")
    for side, label in [(1, "X"), (-1, "O")]:
        counts = {1: 0, -1: 0, 0: 0}
        for _ in range(games):
            reward, _ = play_game(agent, opponent, side)
            counts[reward] += 1
        print(label, "  ".join(f"{name} {counts[r]} ({100 * counts[r] / games:.2f}%)"
              for r, name in [(1, "wins"), (-1, "losses"), (0, "draws")]))


def predict_move(cells, player=None, model="gen2/checkpoint_100000.npz", seed=42):
    """Return a zero-based (row, column). Specify player for hypothetical positions."""
    if not isinstance(cells, list) or len(cells) != 9 or any(
            type(cell) is not int or cell not in (-1, 0, 1) for cell in cells):
        raise ValueError("Supply a list of nine integers using only -1, 0 and 1.")
    board = np.array(cells).reshape(3, 3)
    from main import check_victory
    if 0 not in cells or any(check_victory(board, side) for side in (1, -1)):
        raise ValueError("Game already over. There is no next move.")
    if player is None:
        player = {0: 1, 1: -1}.get(sum(cells))
    if player not in (1, -1):
        raise ValueError("Cannot infer the turn with X starting. Specify --player X or --player O.")
    agent = NeuralAgent.load(model, seed)
    return tuple(map(int, agent.choose_move(board, player)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    move = commands.add_parser("move", help="Predict one move from a flat board list")
    move.add_argument("board", type=json.loads)
    move.add_argument("--player", type=str.upper, choices=["X", "O"])
    move.add_argument("--model", default="gen2/checkpoint_100000.npz")
    training = commands.add_parser("train", help="Run the 100,000-game experiment")
    training.add_argument("--output", type=Path, default=Path("gen2"))
    training.add_argument("--hidden", nargs="+", type=int, default=[32, 16])
    training.add_argument("--learning-rate", type=float, default=0.1)
    training.add_argument("--gamma", type=float, default=0.8)
    testing = commands.add_parser("evaluate", help="Evaluate a checkpoint without learning")
    testing.add_argument("--games", type=int, required=True, help="Games per side per opponent")
    testing.add_argument("--opponent", choices=["random", "pattern", "both"], default="both")
    inspect = commands.add_parser("inspect", help="Display first-layer weights")
    play = commands.add_parser("play", help="Play X against the loaded model")
    for command in (testing, inspect, play):
        command.add_argument("model", type=Path)
    for command in (training, testing):
        command.add_argument("--memory", type=Path, default=Path("patterns.json"))
    for command in (training, testing, inspect, play, move):
        command.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    try:
        if args.command == "move":
            cells = args.board
            player = {"X": 1, "O": -1}.get(args.player)
            row, col = predict_move(cells, player, args.model, args.seed)
            index = row * 3 + col
            mark = args.player or ("X" if sum(cells) == 0 else "O")
            print(f"{mark} chooses index {index} (row {row + 1}, column {col + 1})")
            grid = [{1: " X ", -1: " O ", 0: " . "}[cell] for cell in cells]
            grid[index] = f"[{mark}]"
            for start in (0, 3, 6):
                print("".join(grid[start:start + 3]))
            return
        if args.command == "train":
            agent = NeuralAgent(args.hidden, args.learning_rate, args.gamma, args.seed)
            train(agent, PatternAgent.load(args.memory), args.output, args.seed)
            return
        agent = NeuralAgent.load(args.model, args.seed)
        if args.command == "evaluate":
            if args.opponent in ("random", "both"):
                print("Against Random")
                evaluate(agent, None, args.games)
            if args.opponent in ("pattern", "both"):
                print("Against PatternAgent")
                evaluate(agent, PatternAgent.load(args.memory), args.games)
        elif args.command == "inspect":
            for index, weights in enumerate(agent.weights[0], 1):
                print(f"Neuron {index}")
                print(weights.reshape(3, 3))
        elif args.command == "play":
            import ui
            ui.run(agent)
    except (OSError, ValueError, FloatingPointError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
