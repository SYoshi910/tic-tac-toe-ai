"""Manual chain rule from minimax labels to the generator weights."""
import numpy as np

from experiment2b.game import validate
from experiment2c.generate import Hypernetwork, allowed
from experiment2c.specialist import Specialist
from neural_agent import check_finite


def specialist_gradient(player, x, targets, counts):
    """Return batch loss and dL/dtheta, where theta is the 89-vector."""
    if counts.sum() != len(x) or targets.shape != (len(x),) or np.any(counts <= 0):
        raise ValueError("Invalid board segmentation")
    hidden = np.maximum(0, x @ player.W1.T + player.b1)
    error = (hidden @ player.W2.T + player.b2)[:, 0] - targets
    # Board j gets 1/B of the loss, divided equally among its N_j moves.
    weight = np.repeat(1.0 / (len(counts) * counts), counts)
    loss = .5 * np.dot(weight, error ** 2)
    check_finite("board-averaged loss", loss)
    delta = (weight * error)[:, None]
    dW2 = delta.T @ hidden
    db2 = delta.sum(axis=0)
    dh = (delta @ player.W2) * (hidden > 0)
    dW1 = dh.T @ x
    db1 = dh.sum(axis=0)
    # Exact 2C.1 row-major layout. This is a derivative, not a new player.
    gradient = np.concatenate((dW1.ravel(), db1, dW2.ravel(), db2))
    check_finite("specialist output gradient", gradient)
    return float(loss), gradient, hidden


class Generator(Hypernetwork):
    def __init__(self, name, seed=42):
        super().__init__(name, seed)
        self.name = name

    def forward(self, rules):
        rules = validate(rules)
        if rules not in allowed():
            raise ValueError("Test configuration locked")
        activations = [np.asarray(rules, dtype=float)]
        for i, (w, b) in enumerate(self.layers):
            z = w @ activations[-1] + b
            check_finite(f"{self.name} generator layer {i}", z)
            if i < len(self.layers)-1:
                activations.append(np.maximum(z, 0))
        return Specialist(z), activations

    def gradients(self, rules, x, targets, counts):
        player, activations = self.forward(rules)
        loss, output_gradient, hidden = specialist_gradient(player, x, targets, counts)
        # theta = H_phi(rules). The specialist has already computed dL/dtheta.
        # H's last layer is linear, so this vector IS its preactivation
        # derivative. There is no target parameter vector or extra loss.
        delta = output_gradient
        grads = [None] * len(self.layers)
        for i in reversed(range(len(self.layers))):
            dw = np.outer(delta, activations[i])
            check_finite(f"generator gradient {i}", dw)
            grads[i] = (dw, delta)
            if i:
                delta = (self.layers[i][0].T @ delta) * (activations[i] > 0)
        return loss, grads, output_gradient, activations[1:], hidden

    def step(self, batch, rate):
        result = self.gradients(*batch)
        # All derivatives were computed at the same parameters. Only phi changes.
        for i, ((w, b), (dw, db)) in enumerate(zip(self.layers, result[1])):
            w -= rate * dw
            b -= rate * db
            check_finite(f"updated W{i}", w)
            check_finite(f"updated b{i}", b)
        return result

    def save(self, path):
        arrays = {"name": self.name}
        for i, (w, b) in enumerate(self.layers):
            arrays[f"W{i}"], arrays[f"b{i}"] = w, b
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            net = cls(str(data["name"]))
            for i, (w, b) in enumerate(net.layers):
                for key, dest in [(f"W{i}", w), (f"b{i}", b)]:
                    value = data[key]
                    if dest.shape != value.shape:
                        raise ValueError(f"Invalid shape for {key}")
                    check_finite(key, value)
                    dest[:] = value
        return net
