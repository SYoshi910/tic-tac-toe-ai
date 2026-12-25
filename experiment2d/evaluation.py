"""Evaluate every requested budget without repairing or discarding collapsed players."""
from collections import Counter, defaultdict
import json
from time import perf_counter

import numpy as np

from experiment2b4.data import EMPTY
from .data import allowed
from .model import budget_term, finite
from .storage import BUDGETS, monitoring_rules, write_csv


def shape_name(a, b, c):
    if not min(a, b, c):
        return "collapsed"
    if a == b == c:
        return "constant"
    if b < min(a, c):
        return "bottleneck"
    if b > max(a, c):
        return "diamond"
    return "expanding" if a < c else "contracting"


def describe(player, compact, budget, penalty):
    gates = player.gates
    a, b, c = compact.widths
    size = player.soft_count
    count = compact.count
    return dict(a=a, b=b, c=c, shape=shape_name(a,b,c), collapsed=compact.collapsed,
                soft_count=size, actual_count=count, actual_minus_soft=count-size,
                soft_within=size <= budget, within=count <= budget, utilization=count/budget,
                relative_violation=max(0., (count-budget)/budget),
                excess_parameters=max(0, count-budget), bytes=compact.nbytes,
                budget_loss=budget_term(size, budget, penalty)[0],
                binary_loss=float((gates*(1-gates)).mean()),
                ambiguous_pct=100*((gates >= .4) & (gates <= .6)).mean(),
                extreme_pct=100*((gates < .1) | (gates > .9)).mean(),
                saturated_pct=100*((gates == 0) | (gates == 1)).mean(),
                constant_score=float(compact.batch(np.zeros((1, 9)))[0]) if compact.collapsed else None)


def blocks(sets, rules):
    """Map contiguous rule blocks in the archived order to their original tie draws."""
    result = defaultdict(dict)
    for name, decisions in sets.items():
        cfg = decisions.rows[:, 9:]
        starts = np.r_[0, np.flatnonzero(np.any(np.diff(cfg, axis=0), axis=1))+1, len(cfg)]
        for start, end in zip(starts[:-1], starts[1:]):
            rule = tuple(map(int, cfg[start]))
            if rule not in rules:
                continue
            if name in result[rule]:
                raise ValueError("Expected contiguous archived rule blocks")
            segment = slice(decisions.offset[start], decisions.offset[end])
            result[rule][name] = (decisions.x[segment, :9], decisions.y[segment],
                                  decisions.parent[segment]-start, decisions.cell[segment],
                                  decisions.targets[start:end], decisions.ties[start:end])
    if set(result) != set(rules):
        raise ValueError("Missing cached rule")
    return result


def score(model, block):
    """Same tie draws, meaningful filter and denominators as 2B.4 Decisions.measure."""
    x, y, parent, cell, targets, ties = block
    values = model.batch(x)
    finite("evaluation predictions", values)
    scores = np.full(targets.shape, -np.inf)
    scores[parent, cell] = values
    chosen = np.where(scores == scores.max(axis=1, keepdims=True), ties, -1).argmax(axis=1)
    best = targets.max(axis=1)
    regret = best - targets[np.arange(len(targets)), chosen]
    meaningful = best > np.where(targets == EMPTY, 2, targets).min(axis=1)
    error = (values-y)**2
    counts = np.bincount(parent)
    hits = regret == 0
    return dict(positions=len(targets), candidates=len(parent), meaningful=int(meaningful.sum()),
                mse=float(error.mean()), prediction_loss=float(.5*np.mean(np.bincount(parent, error)/counts)),
                accuracy=100*hits.mean(), regret=regret.mean(),
                meaningful_accuracy=100*hits[meaningful].mean() if meaningful.any() else None,
                score_range=float(np.ptp(values)))


def weighted(rows, key, weight):
    total = sum(r[weight] for r in rows)
    if not total:
        return None
    return sum(r[key]*r[weight] for r in rows if r[weight])/total


def budget_stats(rows):
    util = [r["utilization"] for r in rows]
    violations = [r["relative_violation"] for r in rows]
    return dict(configurations=len(rows), within_pct=100*np.mean([r["within"] for r in rows]),
                soft_within_pct=100*np.mean([r["soft_within"] for r in rows]),
                mean_utilization=np.mean(util), median_utilization=np.median(util),
                mean_violation=np.mean(violations), worst_violation=max(violations),
                p50_violation=np.median(violations), p95_violation=np.percentile(violations, 95),
                max_excess=max(r["excess_parameters"] for r in rows),
                collapsed_pct=100*np.mean([r["collapsed"] for r in rows]),
                unique_widths=len({(r["a"], r["b"], r["c"]) for r in rows}),
                **{"mean_"+k: np.mean([r[k] for r in rows]) for k in
                   ("a", "b", "c", "soft_count", "actual_count", "actual_minus_soft",
                    "binary_loss", "ambiguous_pct", "extreme_pct", "bytes")})


def aggregate(rows):
    grouped = defaultdict(list)
    for r in rows:
        for mode in ("all", r["mode"]):
            grouped[r["dataset"], r["budget"], mode, r["form"]].append(r)
    summary = []
    for (dataset, budget, mode, form), subset in grouped.items():
        summary.append(dict(dataset=dataset, budget=budget, mode=mode, form=form,
                            positions=sum(r["positions"] for r in subset),
                            candidates=sum(r["candidates"] for r in subset),
                            meaningful=sum(r["meaningful"] for r in subset),
                            mse=weighted(subset,"mse","candidates"),
                            meaningful_accuracy=weighted(subset,"meaningful_accuracy","meaningful"),
                            meaningful_drop_pp=weighted(subset,"meaningful_drop_pp","meaningful"),
                            **{k: weighted(subset,k,"positions") for k in
                               ("accuracy","regret","prediction_loss","accuracy_drop_pp")},
                            **budget_stats(subset)))
    return summary


def comparison89(rows, smoke=False):
    """Never credit the whole population with the accuracy of a compliant subset."""
    report = []
    for budget in BUDGETS:
        subset = [r for r in rows if r["form"] == "binary" and
                  r["dataset"] == "validation_b" and r["budget"] == budget]
        compliant = [r for r in subset if r["actual_count"] <= 89]
        acc = weighted(subset, "meaningful_accuracy", "meaningful")
        full = not smoke and len(compliant) == len(subset) == 60
        report.append(dict(budget=budget, evaluated=len(subset), at_most_89=len(compliant),
                           compliance_89_pct=100*len(compliant)/len(subset),
                           all_meaningful_accuracy=acc, compliant_only_accuracy=weighted(
                               compliant,"meaningful_accuracy","meaningful"),
                           compliant_meaningful=sum(r["meaningful"] for r in compliant),
                           collapsed_compliant=sum(r["collapsed"] for r in compliant),
                           eligible_full_comparison=full,
                           above_reference_with_full_coverage=full and acc > 87.10106382978722))
    return report


def architecture_summary(architectures, gates):
    grouped = defaultdict(list)
    for i, row in enumerate(architectures):
        for mode in ("all", row["mode"]):
            for lines in ("all", row["active_lines"]):
                grouped[row["budget"], mode, lines].append(i)
    results = []
    for (budget, mode, lines), ids in grouped.items():
        selected = [architectures[i] for i in ids]
        values = gates[ids]
        widths = Counter(f"{r['a']}x{r['b']}x{r['c']}" for r in selected)
        results.append(dict(budget=budget, mode=mode, active_lines=lines,
                            **budget_stats(selected), shapes=dict(Counter(r["shape"] for r in selected)),
                            architectures=dict(widths),
                            gate_histogram=np.histogram(values, bins=20, range=(0.,1.))[0].tolist()))
    return results


def budget_response(rows):
    """Compare adjacent requested budgets for the same decisions and rule."""
    by_rule = defaultdict(list)
    for row in rows:
        by_rule[row["rules"], row["dataset"], row["form"]].append(row)
    result = []
    for (rules, dataset, form), group in by_rule.items():
        ordered = sorted(group, key=lambda r: r["budget"])
        counts = np.array([r["actual_count"] for r in ordered])
        widths = {(r["a"], r["b"], r["c"]) for r in ordered}
        accuracy = np.array([r["accuracy"] for r in ordered])
        result.append(dict(rules=rules, dataset=dataset, form=form, distinct_architectures=len(widths),
                           minimum_count=int(counts.min()), maximum_count=int(counts.max()),
                           size_decreases=int(np.sum(np.diff(counts) < 0)),
                           accuracy_decreases=int(np.sum(np.diff(accuracy) < 0)),
                           accuracy_change_pp=accuracy[-1]-accuracy[0],
                           soft_count_change=ordered[-1]["soft_count"]-ordered[0]["soft_count"],
                           count_change=int(counts[-1]-counts[0]),
                           collapsed_budgets=sum(r["collapsed"] for r in ordered)))
    return result


def evaluate(net, sets, epoch, penalty, path, full=False, folded=False, smoke=False):
    start = perf_counter()
    scope = "full" if full else "monitor"
    if smoke:
        scope = "smoke_"+scope
    rules = sorted(allowed() if full else monitoring_rules())
    data = blocks(sets, rules)
    records, architectures, gates = [], [], []
    for rule in rules:
        for budget in BUDGETS:
            player = net.generate(rule, budget)
            hard = player.compact()
            models = {"soft": player, "binary": hard}
            if folded:
                models["folded"] = player.compact(folded=True)
            cfg = dict(epoch=epoch, scope=scope, rules="".join(map(str,rule)), budget=budget, active_lines=sum(rule[:8]),
                       mode="reverse" if rule[-1] else "normal", pool=allowed()[rule],
                       **describe(player,hard,budget,penalty))
            gates.append(player.gates)
            architectures.append(cfg)
            for dataset, block in data[rule].items():
                stats = {form: score(model, block) for form, model in models.items()}
                for form, measures in stats.items():
                    meaningful = measures["meaningful"]
                    records.append(dict(**cfg, dataset=dataset, form=form, **measures,
                        accuracy_drop_pp=stats["soft"]["accuracy"]-measures["accuracy"],
                        meaningful_drop_pp=(stats["soft"]["meaningful_accuracy"]-
                                            measures["meaningful_accuracy"]) if meaningful else None))
        if full and (len(architectures)//len(BUDGETS)) % 50 == 0:
            print(f"Evaluated {len(architectures)}/{len(rules)*len(BUDGETS)} rule/budget pairs", flush=True)

    # Keep the final monitoring slice comparable with preceding epochs.
    def report(subset, label):
        return [dict(epoch=epoch, scope=label, **r) for r in aggregate(subset)]
    metrics = report(records, scope)
    if full:
        keep = {"".join(map(str,c)) for c in monitoring_rules()}
        label = "smoke_monitor" if smoke else "monitor"
        metrics.extend(report([r for r in records if r["rules"] in keep], label))
    write_csv(path/"metrics.csv", metrics)
    write_csv(path/"per_config.csv", records)
    write_csv(path/"budget_response.csv", budget_response(records))
    write_csv(path/"architectures.csv", architectures)
    write_csv(path/"comparison89.csv", comparison89(records, smoke))
    np.savez(path/"gates.npz", gates=np.asarray(gates))
    distribution = architecture_summary(architectures, np.asarray(gates))
    (path/"distributions.json").write_text(json.dumps(distribution, allow_nan=False), encoding="utf-8")
    elapsed = perf_counter()-start
    print(f"{scope}: {len(rules)} rules, {len(architectures)} specialists in {elapsed:.1f}s", flush=True)
    return metrics, elapsed
