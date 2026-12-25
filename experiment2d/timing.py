"""Matched real-array timing, with generation and physical slicing measured separately."""
import platform
from math import ceil
from timeit import Timer
import numpy as np

from experiment2b4.network import Supervised
from experiment2c2.timing import kernel, micros
from experiment2c2.data import REFERENCE
from .storage import BUDGETS, write_csv
from .evaluation import blocks
from .data import allowed


def short_timer(call):
    timer = Timer(call)
    timer.timeit(number=3)
    return float(np.median(timer.repeat(repeat=5, number=5)) * 1e6/5)


def benchmark(net, sets, path):
    reference = Supervised.load(REFERENCE/"epoch_010"/"B.npz")
    general = list(zip(reference.weights, reference.biases))
    configs = sorted(c for c, split in allowed().items() if split == "validation_b")
    rules = configs[:2]+configs[-2:]
    sample = blocks(sets, rules)
    rows = []
    for rule in rules:
        boards = sample[rule]["validation_b"][0]
        baseline = {}
        for n in (1, 50):
            x = np.column_stack((boards[:n], np.tile(rule, (n, 1))))
            baseline[n] = micros(lambda: kernel(general, x))
        for budget in BUDGETS:
            player = net.generate(rule, budget)
            compact = player.compact()
            generation = short_timer(lambda: net.generate(rule, budget))
            slicing = short_timer(player.compact)
            combined = short_timer(lambda: net.generate(rule, budget).compact())
            for n in (1, 50):
                x = np.ascontiguousarray(boards[:n])
                # Use the same affine/ReLU loop for both models. No masks.
                np.testing.assert_allclose(kernel(compact.layers, x).ravel(),
                                           compact.batch(x), atol=1e-12)
                execution = micros(lambda: kernel(compact.layers, x))
                saving = baseline[n]-execution
                calls = ceil(combined/saving) if saving > 0 else None
                rows.append(dict(budget=budget, rules="".join(map(str,rule)), batch=n,
                                 actual_count=compact.count, payload_bytes=compact.nbytes,
                                 collapsed=compact.collapsed, generation_us=generation,
                                 compaction_us=slicing, combined_us=combined,
                                 compact_us=execution, generalist_B_us=baseline[n],
                                 break_even_calls=calls, break_even_afterstates=calls*n if calls else None,
                                 cpu=platform.processor(), numpy=np.__version__))
    write_csv(path/"timing.csv", rows)
