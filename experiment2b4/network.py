"""One gradient step per decision, regardless of the number of legal moves."""
import numpy as np

from experiment2b.network import Network
from neural_agent import check_finite


class Supervised(Network):
    def __init__(self, name, seed, learning_rate=0.1):
        super().__init__(name, seed)
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")
        self.learning_rate = learning_rate

    def gradients(self, inputs, targets):
        # Rows are all candidate afterstates of ONE decision. Each layer
        # uses the original parameter orientation (outputs, inputs).
        targets = np.asarray(targets, dtype=float).reshape(-1, 1)
        if inputs.shape != (len(targets), 18) or not len(targets):
            raise ValueError("Expected one scalar target per afterstate")
        activations = [inputs]
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = activations[-1] @ w.T + b
            check_finite(f"forward layer {i}", z)
            activations.append(np.maximum(z, 0) if i < len(self.weights)-1 else z)

        error = activations[-1] - targets
        loss = 0.5 * np.mean(error ** 2)
        check_finite("decision loss", loss)
        delta = error / len(targets)
        grads = [None] * len(self.weights)
        for i in reversed(range(len(self.weights))):
            dw = delta.T @ activations[i]
            db = delta.sum(axis=0)
            check_finite(f"gradient W{i}", dw)
            check_finite(f"gradient b{i}", db)
            grads[i] = dw, db
            if i:
                delta = (delta @ self.weights[i]) * (activations[i] > 0)
        # The original sgd() applies updates only after this method returns.
        return float(loss), grads

    def save(self, path):
        arrays = {}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            arrays[f"W{i}"], arrays[f"b{i}"] = w, b
        np.savez(path, sizes=self.sizes, learning_rate=self.learning_rate,
                 model=self.name, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            agent = cls(str(saved["model"]), 0, float(saved["learning_rate"]))
            if tuple(saved["sizes"]) != agent.sizes:
                raise ValueError("Wrong architecture")
            for i, (w, b) in enumerate(zip(agent.weights, agent.biases)):
                for key, dest in [(f"W{i}", w), (f"b{i}", b)]:
                    check_finite(key, saved[key])
                    if saved[key].shape != dest.shape:
                        raise ValueError(f"Wrong shape for {key}")
                    dest[:] = saved[key]
        return agent
