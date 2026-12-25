"""Independent 9 -> 8 -> 1 player. Copy just this file and a saved NPZ."""
import numpy as np

SHAPES = dict(W1=(8, 9), b1=(8,), W2=(1, 8), b2=(1,))


class Specialist:
    def __init__(self, vector):
        # Each hidden neuron reads nine squares. No configuration is stored.
        v = np.asarray(vector, dtype=float)
        if v.shape != (89,) or not np.isfinite(v).all():
            raise ValueError("Expected 89 finite numbers")
        self.W1 = v[:72].reshape(8, 9).copy()
        self.b1 = v[72:80].copy()
        self.W2 = v[80:88].reshape(1, 8).copy()
        self.b2 = v[88:].copy()

    def vector(self):
        return np.concatenate([getattr(self, k).ravel() for k in SHAPES])

    def save(self, path):
        np.savez(path, **{k: getattr(self, k) for k in SHAPES})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != set(SHAPES):
                raise ValueError("Expected only W1, b1, W2, b2")
            parts = []
            for k, shape in SHAPES.items():
                a = data[k]
                if a.shape != shape or a.dtype.kind != 'f':
                    raise ValueError("Invalid " + k)
                parts.append(a.ravel())
            return cls(np.concatenate(parts))

    @staticmethod
    def board(x):
        x = np.asarray(x)
        if x.shape not in ((9,), (3, 3)) or not np.isin(x, (-1, 0, 1)).all():
            raise ValueError("Supply nine squares from the player's perspective")
        return x.reshape(9).astype(float)

    def predict(self, afterstate):
        h = np.maximum(0, self.W1 @ self.board(afterstate) + self.b1)
        return float((self.W2 @ h + self.b2)[0])

    def scores(self, board):
        # Each candidate adds our mark (+1) to one empty cell.
        x = self.board(board)
        scores = {}
        for i in np.flatnonzero(x == 0):
            trial = x.copy()
            trial[i] = 1
            scores[int(i)] = self.predict(trial)
        return scores

    def choose_move(self, board, player):
        if player not in (-1, 1):
            raise ValueError("Expected player +1 or -1")
        scores = self.scores(self.board(board) * player)
        if not scores:
            raise ValueError("Board full")
        return divmod(max(scores, key=scores.get), 3)


if __name__ == '__main__':
    import argparse
    import json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('board', type=json.loads, help='JSON list. Own marks +1, opponent -1')
    args = p.parse_args()
    model = Specialist.load(args.model)
    scores = model.scores(args.board)
    print('Scores (zero-based):', scores)
    print('Choice:', max(scores, key=scores.get) if scores else None)
