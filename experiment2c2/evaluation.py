"""Training diagnostics and the adapter for the unchanged 2B.4 benchmarks."""
import numpy as np
from experiment2c.specialist import SHAPES
from neural_agent import check_finite


def distribution(values):
    check_finite("diagnostic input", values)
    return dict(mean=float(np.mean(values)), std=float(np.std(values)),
                minimum=float(np.min(values)), maximum=float(np.max(values)),
                max_abs=float(np.max(np.abs(values))),
                percentiles_5_50_95=np.percentile(values, [5, 50, 95]).tolist())


class Monitor:
    """Aggregate norms over batches and activation frequencies over examples."""
    def __init__(self):
        self.norms = []
        self.loss_sum = self.boards = 0
        self.active = {}
        self.examples = {}
        self.peak_weight = 0.

    def add(self, net, result, size):
        loss, grads, output, activations, hidden = result
        norms = [np.sqrt(np.sum(w*w) + np.sum(b*b)) for w, b in grads]
        norms.append(np.linalg.norm(output))
        check_finite("gradient norms", np.asarray(norms))
        self.norms.append(norms)
        self.loss_sum += loss * size
        self.boards += size
        self.peak_weight = max(self.peak_weight, max(float(abs(w).max()) for w, _ in net.layers))
        layers = {f"hidden_{i+1}": a[None, :] for i, a in enumerate(activations)}
        layers["specialist"] = hidden
        for key, a in layers.items():
            self.active[key] = self.active.get(key, 0) + (a > 0).sum(axis=0)
            self.examples[key] = self.examples.get(key, 0) + len(a)

    def summary(self):
        if not self.boards:
            return {}
        names = [f"layer_{i+1}" for i in range(len(self.norms[0])-1)] + ["generated_vector"]
        inactive = {}
        for key, count in self.active.items():
            inactive[key] = dict(zero_fraction=float(1-count.mean()/self.examples[key]),
                                 never_active_fraction=float((count == 0).mean()))
        return dict(batches=len(self.norms), boards=self.boards, online_loss=self.loss_sum/self.boards,
                    gradient_norms={k: distribution(v) for k, v in zip(names, np.array(self.norms).T)},
                    relu=inactive, peak_abs_weight=self.peak_weight)


class Specialists:
    """Frozen snapshot. Generate once per allowed rule and reuse throughout evaluation."""
    def __init__(self, net, configurations):
        self.players = {}
        self.activations = []
        for rules in sorted(configurations):
            player, acts = net.forward(rules)
            self.players[self.code(rules)] = player
            self.activations.append(acts)
        self.hidden_counts = np.zeros(8, dtype=int)
        self.samples = 0

    @staticmethod
    def code(rules):
        return int(np.dot(rules, 1 << np.arange(9)))

    def batch(self, inputs):
        # The 2B.4 evaluator provides 18 columns. Only the first nine reach
        # the specialist. Group adjacent equal rules without reordering scores.
        ids = inputs[:, 9:] @ (1 << np.arange(9))
        borders = np.r_[0, np.flatnonzero(np.diff(ids))+1, len(ids)]
        scores = np.empty(len(ids))
        for start, stop in zip(borders[:-1], borders[1:]):
            p = self.players[int(ids[start])]
            boards = inputs[start:stop, :9]
            h = np.maximum(0, boards @ p.W1.T + p.b1)
            scores[start:stop] = (h @ p.W2.T + p.b2)[:, 0]
            self.hidden_counts += (h > 0).sum(axis=0)
            self.samples += len(h)
        check_finite("specialist predictions", scores)
        return scores

    def summary(self):
        params = {k: distribution(np.stack([getattr(p, k) for p in self.players.values()]))
                  for k in SHAPES}
        hidden = [np.array(a) for a in zip(*self.activations)]
        return dict(generated=params, configurations=len(self.players),
                    generator_zero_fraction=[float((a == 0).mean()) for a in hidden],
                    generator_never_active=[float((a == 0).all(axis=0).mean()) for a in hidden],
                    specialist_zero_fraction=float(1-self.hidden_counts.mean()/self.samples))


def evaluate(net, sets, fixtures, epoch, seconds, monitor):
    rules = {tuple(map(int, c)) for f in fixtures.values() for c in f.actual}
    frozen = Specialists(net, rules)
    common = dict(epoch=epoch, model=net.name, training_seconds=seconds,
                  max_abs_weight=max(float(abs(w).max()) for w, _ in net.layers))
    rows = [dict(**common, dataset=name, **result)
            for name, decisions in sets.items() for result in decisions.measure(frozen)]
    diagnostics = dict(**common, training=monitor.summary(), evaluation=frozen.summary())
    legacy = [dict(**common, dataset=name, condition="correct", **result)
              for name, benchmark in fixtures.items() for result in benchmark.measure(frozen)]
    return rows, legacy, diagnostics
