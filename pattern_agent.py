"""PatternAgent and its command line tools. Run python pattern_agent.py --help."""
import argparse
from dataclasses import dataclass
from itertools import product
import json
import math
from pathlib import Path
import random

import numpy as np

import main as rules
from match import Match


@dataclass
class Stats:
    reward: float = 0.0
    observations: int = 0

    @property
    def score(self):
        return self.reward / self.observations if self.observations else 0.0


class PatternAgent:
    def __init__(self, gamma=0.8):
        if not 0 <= gamma <= 1:
            raise ValueError("gamma must be between 0 and 1")
        self.gamma = gamma
        self.memory = {key: Stats() for key in product((-1, 0, 1), repeat=3)}
        self.history = []

    @staticmethod
    def affected_patterns(board, player, row, col):
        """Read the board after placement. Keep duplicate lines as occurrences."""
        lines = [board[row, :], board[:, col]]
        if row == col:
            lines.append(board.diagonal())
        if row + col == 2:
            lines.append(np.fliplr(board).diagonal())
        return [tuple((line * player).tolist()) for line in lines]

    def move_score(self, board, player, row, col):
        trial = board.copy()
        trial[row, col] = player
        patterns = self.affected_patterns(trial, player, row, col)
        return max(self.memory[key].score for key in patterns)

    def choose_move(self, board, player):
        scores = {}
        for row, col in np.argwhere(board == 0):
            scores[row, col] = self.move_score(board, player, row, col)
        if not scores:
            raise ValueError("No legal moves")
        best = max(scores.values())
        return random.choice([move for move, score in scores.items() if score == best])

    def record_move(self, board, player, row, col):
        self.history.append(self.affected_patterns(board, player, row, col))

    def finish_game(self, reward):
        for k, patterns in enumerate(reversed(self.history)):
            discounted = reward * self.gamma ** k
            for key in patterns:
                stats = self.memory[key]
                stats.reward += discounted
                stats.observations += 1
        self.history.clear()

    def save(self, path):
        data = {
            "gamma": self.gamma,
            "patterns": [
                {"pattern": list(key), "reward": stats.reward,
                 "observations": stats.observations}
                for key, stats in self.memory.items()
            ],
        }
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        agent = cls(data["gamma"])
        entries = data["patterns"]
        if len(entries) != 27 or {tuple(e["pattern"]) for e in entries} != set(agent.memory):
            raise ValueError("Expected all 27 distinct patterns")
        for entry in entries:
            count, reward = entry["observations"], entry["reward"]
            if type(count) is not int or count < 0 or not math.isfinite(reward):
                raise ValueError("Invalid pattern statistics")
            agent.memory[tuple(entry["pattern"])] = Stats(reward, count)
        return agent


def train(agent, games):
    """Collect random experience. Only the designated side learns."""
    if games < 1:
        raise ValueError("Specify at least one training game")
    for index in range(games):
        side = 1 if index % 2 == 0 else -1
        match = Match()
        while match.result is None:
            if match.turn == side:
                row, col = rules.choose_move(match.board, side)
                match.play(row, col)
                agent.record_move(match.board, side, row, col)
            else:
                match.random_move()
        agent.finish_game(match.result * side)


def evaluate(agent, games_per_side):
    """Return percentages by side without recording or learning."""
    if games_per_side < 1:
        raise ValueError("Specify at least one game per side")
    rates = {}
    for side, name in [(1, "X"), (-1, "O")]:
        match = Match()
        for _ in range(games_per_side):
            match.restart()
            while match.result is None:
                if match.turn == side:
                    match.play(*agent.choose_move(match.board, side))
                else:
                    match.random_move()
        rates[name] = {
            "wins": 100 * match.scores[side] / games_per_side,
            "losses": 100 * match.scores[-side] / games_per_side,
            "draws": 100 * match.scores[0] / games_per_side,
        }
    return rates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Create a new memory from random play")
    training.add_argument("games", type=int, help="Total games, alternating X and O")
    training.add_argument("--gamma", type=float, default=0.8)
    training.add_argument("--overwrite", action="store_true", help="Replace existing memory")
    testing = commands.add_parser("evaluate", help="Play against random without learning")
    testing.add_argument("games_per_side", type=int)
    inspect = commands.add_parser("inspect", help="List all 27 patterns")
    play = commands.add_parser("play", help="Play as X against PatternAgent in Pygame")
    for command in (training, testing, inspect, play):
        command.add_argument("--memory", type=Path, default=Path("patterns.json"))
    args = parser.parse_args()

    try:
        if args.command == "train":
            if args.memory.exists() and not args.overwrite:
                parser.error("Memory exists. Use --memory for a new file or --overwrite to replace it.")
            agent = PatternAgent(args.gamma)
            train(agent, args.games)
            agent.save(args.memory)
            print(f"Saved memory to {args.memory}")
            return

        agent = PatternAgent.load(args.memory)
        if args.command == "evaluate":
            for name, rates in evaluate(agent, args.games_per_side).items():
                print(name, "  ".join(f"{key} {value:.2f}%" for key, value in rates.items()))
        elif args.command == "inspect":
            print(f"{'Pattern':16} {'Reward':>12} {'Observations':>14} {'Score':>12}")
            for key, stats in agent.memory.items():
                print(f"{str(key):16} {stats.reward:12.5f} {stats.observations:14} {stats.score:12.6f}")
        elif args.command == "play":
            import ui
            ui.run(agent)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
