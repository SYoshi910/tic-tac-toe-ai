"""Manual forward and reverse passes for the two heads and gated player."""
from dataclasses import dataclass
import numpy as np

from .data import check_rules
from .specialist import Specialist


def finite(name, x):
    if not np.isfinite(x).all():
        raise FloatingPointError(f"Nonfinite {name}")


def budget_input(budget):
    if not 50 <= budget <= 5000:
        raise ValueError("Budget must be between 50 and 5000")
    return np.log(budget/50) / np.log(100)


def schedule(epoch):
    if not 1 <= epoch <= 30:
        raise ValueError("Use epochs 1 through 30")
    return .1 * (max(0, epoch-5)/25)**2, .05 * (max(0, epoch-15)/15)**2


def parameter_count(widths):
    a, b, c = widths
    return 10*a + a*b + b*c + b + 2*c + 1


def sigmoid(z):
    # Exponents are nonpositive, including when logits are far from zero.
    exp = np.exp(-np.abs(z))
    return np.where(z >= 0, 1/(1+exp), exp/(1+exp))


def layout(width):
    sizes = (9, width, width, width, 1)
    for fan_in, fan_out in zip(sizes, sizes[1:]):
        yield (fan_out, fan_in), (fan_out,)


def unpack(theta, width):
    layers = []
    start = 0
    for wshape, bshape in layout(width):
        end = start + wshape[0]*wshape[1]
        layers.append((theta[start:end].reshape(wshape), theta[end:end+bshape[0]]))
        start = end + bshape[0]
    if start != theta.size:
        raise ValueError("Incorrect specialist parameter vector size")
    return layers


@dataclass
class Gated:
    layers: list
    gates: np.ndarray

    @property
    def soft_count(self):
        return float(parameter_count(self.gates.sum(axis=1)))

    def forward(self, boards):
        if boards.ndim != 2 or boards.shape[1] != 9:
            raise ValueError("Expected N by 9 afterstates")
        inputs, relus = [boards], []
        for (w, b), gate in zip(self.layers[:3], self.gates):
            z = inputs[-1] @ w.T + b
            finite("specialist hidden activation", z)
            relus.append(np.maximum(z, 0))
            inputs.append(gate * relus[-1])
        w, b = self.layers[-1]
        prediction = (inputs[-1] @ w.T + b)[:, 0]
        finite("prediction", prediction)
        return prediction, inputs, relus

    def batch(self, boards):
        return self.forward(boards)[0]

    def compact(self, folded=False):
        """Slice rows, columns and biases. A zero-width dimension stays zero."""
        layers = []
        previous = np.arange(9)
        for i, (w, b) in enumerate(self.layers):
            keep = np.flatnonzero(self.gates[i] >= .5) if i < 3 else np.array([0])
            weights = w[np.ix_(keep, previous)]
            if folded and i:
                # Fold surviving gates into columns of the *outgoing* matrix.
                weights *= self.gates[i-1, previous]
            layers.append((weights, b[keep]))
            previous = keep
        return Specialist(layers)


def budget_term(size, budget, penalty="log"):
    """Raw penalty and dL/d(size). At equality take the zero subgradient."""
    excess = max(0., (size-budget)/budget)
    if penalty == "log":
        return float(np.log1p(excess)), 1/size if size > budget else 0.
    if penalty == "squared":
        return excess**2, 2*excess/budget
    raise ValueError("Expected log or squared")


def regularizers(player, budget, penalty):
    """Raw values and gate derivatives, before applying the schedule."""
    g = player.gates
    raw, slope = budget_term(player.soft_count, budget, penalty)
    a, b, c = g.sum(axis=1)
    dcount = np.array([10+b, a+c+1, b+2])[:, None]
    return raw, float(np.mean(g*(1-g))), slope*dcount, (1-2*g)/g.size


def objective(player, prediction, targets, counts, budget, epoch, penalty="log"):
    """Loss values and partial derivatives w.r.t. scores and penalty gates."""
    lam, beta = schedule(epoch)
    if (not len(counts) or np.any(counts <= 0) or counts.sum() != len(prediction)
            or targets.shape != prediction.shape):
        raise ValueError("Invalid decision segmentation")
    weights = np.repeat(1.0 / (len(counts)*counts), counts)
    error = prediction - targets
    prediction_loss = .5 * np.dot(weights, error**2)
    raw, binary, dbudget, dbinary = regularizers(player, budget, penalty)
    total = prediction_loss + lam*raw + beta*binary
    finite("loss", total)
    losses = dict(prediction=float(prediction_loss), budget=raw,
                  binary=float(binary), **{"lambda": lam}, beta=beta, total=float(total))

    return losses, weights*error, lam*dbudget + beta*dbinary


def player_backward(player, inputs, relus, output_delta):
    """Predictive gradients in row-major W1,b1,...,W4,b4 order."""
    delta = output_delta[:, None]
    layers = [None]*4
    dg = np.empty_like(player.gates)
    for i in reversed(range(4)):
        layers[i] = (delta.T @ inputs[i], delta.sum(axis=0))
        if i:
            dh = delta @ player.layers[i][0]
            # h = gate * ReLU(z). Gate derivatives sum over all afterstates;
            # only the z path uses the ReLU derivative and the gate itself.
            dg[i-1] = (dh * relus[i-1]).sum(axis=0)
            delta = dh * player.gates[i-1] * (relus[i-1] > 0)
    flat = np.concatenate([t.ravel() for pair in layers for t in pair])
    return flat, dg


class Hypernetwork:
    """Defaults are 2D. Smaller widths are for derivative verification."""
    def __init__(self, seed=42, width=128, shared=(32, 64, 128)):
        self.width = width
        self.params = {}
        rng = np.random.default_rng(seed)
        n = 10
        for i, m in enumerate(shared):
            self.params[f"shared{i}"] = (rng.normal(0, np.sqrt(2/n), (m,n)), np.zeros(m))
            n = m
        self.trunk = tuple(self.params)

        # He layers approximately preserve the input second moment (~0.5).
        # A final row with variance s^2/(n*0.5) emits a value of RMS ~s.
        # Specialist biases start at zero but their head rows remain trainable.
        scales = []
        for i, ((m, fan_in), _) in enumerate(layout(width)):
            scales.extend((np.full(m*fan_in, np.sqrt((2 if i < 3 else 1)/fan_in)),
                           np.zeros(m)))
        scales = np.concatenate(scales)
        weights = rng.standard_normal((len(scales), n))
        weights *= scales[:, None] / np.sqrt(.5*n)
        self.params["parameters"] = weights, np.zeros(len(scales))
        self.params["architecture"] = (rng.normal(0, .05/np.sqrt(.5*n), (3*width,n)),
                                       np.zeros(3*width))

    def forward(self, rules, budget):
        x = np.array((*check_rules(rules), budget_input(budget)), dtype=float)
        acts = [x]
        for name in self.trunk:
            w, b = self.params[name]
            z = w @ acts[-1] + b
            finite(name, z)
            acts.append(np.maximum(z, 0))
        wp, bp = self.params["parameters"]
        wa, ba = self.params["architecture"]
        theta = wp @ acts[-1] + bp
        logits = wa @ acts[-1] + ba
        finite("parameter head", theta)
        finite("architecture logits", logits)
        return Gated(unpack(theta, self.width), sigmoid(logits).reshape(3, self.width)), acts

    def generate(self, rules, budget):
        return self.forward(rules, budget)[0]

    def component_norm(self, acts, theta, logits):
        """Exact all-parameter norm without materializing extra 34,433 x 128 arrays."""
        # ||outer(delta, x)||_F^2 + ||delta||^2 = ||delta||^2 (||x||^2+1).
        square = np.dot(logits, logits)
        upstream = self.params["architecture"][0].T @ logits
        if theta is not None:
            square += np.dot(theta, theta)
            upstream += self.params["parameters"][0].T @ theta
        square *= 1 + np.dot(acts[-1], acts[-1])
        for i in reversed(range(len(self.trunk))):
            delta = upstream * (acts[i+1] > 0)
            square += np.dot(delta, delta) * (1 + np.dot(acts[i], acts[i]))
            upstream = self.params[self.trunk[i]][0].T @ delta
        finite("component gradient norm", square)
        return float(np.sqrt(square))

    def gradients(self, rules, budget, batch, epoch, penalty="log", diagnostics=None):
        x, y, counts = batch
        player, acts = self.forward(rules, budget)
        scores, inputs, relus = player.forward(x)
        losses, dy, regularizer = objective(player, scores, y, counts, budget, epoch, penalty)
        dtheta, prediction_gate = player_backward(player, inputs, relus, dy)
        gates = player.gates
        # The parameter head is linear. The architecture head receives BOTH
        # paths through the gates, followed by the sigmoid chain rule.
        dlogits = ((prediction_gate + regularizer)*gates*(1-gates)).ravel()
        if diagnostics is not None:
            _, _, dbudget, dbinary = regularizers(player, budget, penalty)
            for name, grad, coefficient in (
                ("prediction", prediction_gate, 1.),
                ("budget", dbudget, losses["lambda"]),
                ("binary", dbinary, losses["beta"]),
            ):
                part = (grad*gates*(1-gates)).ravel()
                raw = self.component_norm(acts, dtheta if name == "prediction" else None, part)
                diagnostics[name+"_raw_l2"] = raw
                diagnostics[name+"_weighted_l2"] = raw*coefficient
            diagnostics["hidden_zero_fraction"] = float(np.mean(np.concatenate(acts[1:]) == 0))
            diagnostics["specialist_zero_fraction"] = float(np.mean(np.stack(relus) == 0))
        gradients = {}
        upstream = np.zeros_like(acts[-1])
        for name, delta in (("parameters", dtheta), ("architecture", dlogits)):
            gradients[name] = (np.outer(delta, acts[-1]), delta)
            upstream += self.params[name][0].T @ delta
        # Both heads depend on the same trunk, so sum before differentiating.
        for i in reversed(range(len(self.trunk))):
            name = self.trunk[i]
            delta = upstream * (acts[i+1] > 0)
            gradients[name] = (np.outer(delta, acts[i]), delta)
            upstream = self.params[name][0].T @ delta
        for name, (dw, db) in gradients.items():
            finite(name+" weight gradient", dw)
            finite(name+" bias gradient", db)
        return player, losses, gradients

    def step(self, gradients, rate=.03):
        """Apply one plain SGD update to the generator only."""
        for name, (w, b) in self.params.items():
            dw, db = gradients[name]
            w -= rate * dw
            b -= rate * db
            finite(name+" weights", w)
            finite(name+" biases", b)
