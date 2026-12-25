"""Matched latency comparison, independent of training and dataset scoring."""
from math import ceil
import platform
from timeit import Timer
import numpy as np

from experiment2b4.network import Supervised
from .data import REFERENCE


def kernel(layers, x):
    # Same arithmetic harness and dtype for both, without I/O or validation.
    for w, b in layers[:-1]:
        x = np.maximum(0, x @ w.T + b)
    w, b = layers[-1]
    return x @ w.T + b


def micros(call):
    timer = Timer(call)
    timer.timeit(number=20)
    return float(np.median(timer.repeat(repeat=7, number=100))) * 1e4


def measure(models, validation):
    teacher = Supervised.load(REFERENCE / "epoch_010" / "B.npz")
    layers = list(zip(teacher.weights, teacher.biases))
    # Four fixed rule groups spanning both modes. Use identical candidate rows
    # and equal numbers of batched calls for the small and large networks.
    configs = sorted(set(map(tuple, validation.rows[:, 9:].tolist())))
    samples = []
    for config in [configs[0], configs[1], configs[-2], configs[-1]]:
        indices = np.flatnonzero((validation.rows[:, 9:] == config).all(axis=1))
        start, stop = validation.offset[[indices[0], indices[-1]+1]]
        for size in (1, 50):
            x = np.ascontiguousarray(validation.x[start:stop][:size])
            if len(x) != size or not np.all(x[:, 9:] == config):
                raise ValueError("Expected contiguous Validation B candidates")
            board = np.ascontiguousarray(x[:, :9])
            general = micros(lambda: kernel(layers, x))
            for key, net in models.items():
                player = net.generate(config)
                small = [(player.W1, player.b1), (player.W2, player.b2)]
                generation = micros(lambda: net.generate(config))
                execution = micros(lambda: kernel(small, board))
                saving = general - execution
                calls = ceil(generation / saving) if saving > 0 else None
                samples.append(dict(model=key, rules="".join(map(str, config)), batch=size,
                                    generation_us=generation, specialist_us=execution,
                                    generalist_B_us=general, break_even_calls=calls,
                                    break_even_afterstates=calls*size if calls else None))
    return dict(cpu=platform.processor(), platform=platform.platform(), numpy=np.__version__,
                warmup=20, repeats=7, calls_per_repeat=100, measurements=samples)
