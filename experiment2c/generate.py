"""Create a specialist from nine rules. No fitting, labels or gameplay."""
from functools import lru_cache
import numpy as np
from experiment2b.game import validate
from experiment2b.split import load
from .specialist import Specialist, SHAPES

ARCH = {
    'B': (9, 64, 64, 64, 64, 89),
    'C': (9, 32, 64, 128, 89),
    'D': (9, 128, 64, 32, 89),
    'E': (9, 64, 16, 64, 89),
}


@lru_cache(None)
def allowed():
    return frozenset(c for c, pool in load().items() if pool in ('training', 'validation'))


class Hypernetwork:
    def __init__(self, name, seed=42):
        self.sizes = ARCH[name]
        rng = np.random.default_rng(seed)
        self.layers = []
        for i, (n, m) in enumerate(zip(self.sizes, self.sizes[1:])):
            # He initialization for ReLU. Scale final rows for the specialist
            # layer they will populate, keeping both signs in its linear output.
            scale = np.sqrt(2 / n)
            if m == 89:
                scale = np.r_[np.full(80, np.sqrt(2 / 9)), np.full(9, np.sqrt(1 / 8))][:, None] / np.sqrt(n)
            self.layers.append((rng.standard_normal((m, n)) * scale, np.zeros(m)))

    def generate(self, rules):
        config = validate(rules)
        if config not in allowed():
            raise ValueError("Test configuration locked")
        x = np.array(config, dtype=float)
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < len(self.layers) - 1:
                x = np.maximum(x, 0)
        return Specialist(x)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name', choices=ARCH)
    p.add_argument('rules', help='Nine binary digits')
    p.add_argument('output', help='Output NPZ path')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    try:
        net = Hypernetwork(args.name, args.seed).generate(tuple(map(int, args.rules)))
    except ValueError as exc:
        p.error(str(exc))
    net.save(args.output)
    for key in SHAPES:
        print(key, getattr(net, key))
