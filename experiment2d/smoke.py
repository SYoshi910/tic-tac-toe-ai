"""Independent one-step diagnostics, never a training run. No checkpoints."""
import argparse
import json
import os
import platform
import sys
from time import perf_counter

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np

from .data import allowed, examples
from .model import Hypernetwork, finite, objective


def peak_mib():
    if os.name == "nt":
        import ctypes as ct
        from ctypes import wintypes as wt

        class Counters(ct.Structure):
            _fields_ = [("cb", wt.DWORD), ("faults", wt.DWORD), ("peak", ct.c_size_t),
                        ("rest", ct.c_size_t * 7)]

        stats = Counters()
        get_process = ct.windll.kernel32.GetCurrentProcess
        get_process.restype = wt.HANDLE
        read = ct.windll.psapi.GetProcessMemoryInfo
        read.argtypes = [wt.HANDLE, ct.POINTER(Counters), wt.DWORD]
        if not read(get_process(), ct.byref(stats), ct.sizeof(stats)):
            raise ct.WinError()
        return stats.peak / 2**20
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (2**20 if sys.platform == "darwin" else 1024)


def norm(pair):
    return float(np.sqrt(sum(np.vdot(t, t) for t in pair)))


def describe(player):
    compact = player.compact()
    g = player.gates
    return dict(soft=player.soft_count, widths=compact.widths, count=compact.count,
                collapsed=compact.collapsed, gate_min=float(g.min()), gate_max=float(g.max()),
                extreme_pct=float(100*((g < .1) | (g > .9)).mean()),
                exact_endpoints=int(((g == 0) | (g == 1)).sum()),
                compact_bytes=compact.nbytes)


def probe(rule, budget, epoch, batch, penalty="log", diagnostics=None):
    # Always begin from the same pristine seed. No state passes to another probe.
    net = Hypernetwork(seed=42)
    x, y, counts = batch
    start = perf_counter()
    player, losses, grads = net.gradients(rule, budget, batch, epoch, penalty, diagnostics)
    backward_done = perf_counter()
    norms = {k: norm(pair) for k, pair in grads.items()}
    global_norm = float(np.linalg.norm(list(norms.values())))
    finite("gradient norm", global_norm)
    logged = perf_counter()
    net.step(grads, .03)
    end = perf_counter()
    record = dict(rules="".join(map(str, rule)), budget=budget, epoch=epoch,
                  boards=len(counts), candidates=len(y), before=describe(player),
                  losses=losses, gradient_l2=norms, global_l2=global_norm,
                  step_l2=.03*global_norm,
                  max_abs_weight_after=max(float(abs(w).max()) for w,b in net.params.values()),
                  forward_backward_ms=1000*(backward_done-start),
                  norm_ms=1000*(logged-backward_done), update_ms=1000*(end-logged),
                  total_ms=1000*(end-start))
    # Intentionally regenerate only AFTER the timed update to diagnose its effects.
    after = net.generate(rule, budget)
    record["after"] = describe(after)
    record["losses_after"] = objective(after, after.batch(x), y, counts, budget, epoch, penalty)[0]
    if after.compact().collapsed:
        scores = after.compact().batch(x)
        record["constant_binary_score"] = float(scores[0])
        record["binary_score_range"] = float(np.ptp(scores))
    return record


def benchmark():
    rules = [c for c, pool in allowed().items() if pool == "training"]
    fixed = tuple(map(int, "111111100"))
    batch = examples(fixed, 50)
    rng = np.random.default_rng(42)
    for _ in range(2):
        probe(fixed, 500, 1, batch)
    timed = []
    for i in range(24):
        rule = rules[rng.integers(len(rules))]
        budget = float(50 * np.exp(rng.uniform(0, np.log(100))))
        timed.append(probe(rule, budget, (1, 10, 20, 30)[i % 4], examples(rule, 50, rng)))
    stress = []
    for epoch in (1, 6, 15, 30):
        for budget in (50, 89, 100, 250, 500, 1000, 2500, 5000):
            row = probe(fixed, budget, epoch, batch)
            stress.append(row)
            if budget in (50, 89, 5000):
                print(f"epoch coefficient {epoch:2}, B={budget:4}: "
                      f"loss {row['losses']['total']:.4g} -> {row['losses_after']['total']:.4g}, "
                      f"norm {row['global_l2']:.5g}, widths {row['after']['widths']}")
    times = np.array([r["total_ms"] for r in timed])
    summary = dict(platform=platform.platform(), cpu=platform.processor(), numpy=np.__version__,
                   seed=42, rate=.03, threads=1, peak_process_mib=peak_mib(),
                   mean_batch_ms=float(times.mean()), median_batch_ms=float(np.median(times)),
                   p10_p90_batch_ms=np.percentile(times, [10,90]).tolist(),
                   mean_forward_backward_ms=float(np.mean([r["forward_backward_ms"] for r in timed])),
                   mean_update_ms=float(np.mean([r["update_ms"] for r in timed])),
                   update_count=1528*30, estimated_update_minutes=float(times.mean()*1528*30/60000))
    print(json.dumps(summary, indent=2))
    return dict(summary=summary, independent_timing_probes=timed, independent_stress_probes=stress)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", help="New JSON file for raw diagnostic measurements")
    args = parser.parse_args()
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = benchmark()
    if args.report:
        with open(args.report, "x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
