"""Run random games without Pygame, e.g. python simulation.py 10000."""
import argparse

from match import Match


def simulate_games(num_games):
    """Return percentages for X wins, O wins and draws. X starts each game."""
    if type(num_games) is not int or num_games < 1:
        raise ValueError("Number of games must be a positive integer.")

    match = Match()
    for _ in range(num_games):
        match.restart()
        while match.result is None:
            match.random_move()

    return {
        "X wins": 100 * match.scores[1] / num_games,
        "O wins": 100 * match.scores[-1] / num_games,
        "Draws": 100 * match.scores[0] / num_games,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("games", type=int)
    args = parser.parse_args()
    if args.games < 1:
        parser.error("Specify at least one game.")
    results = simulate_games(args.games)
    print(f"{args.games:,} random games (X starts)")
    for label, percentage in results.items():
        print(f"{label}: {percentage:.2f}%")
