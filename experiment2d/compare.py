"""Replay every fixed and randomized Milestone 1 probe without sharing weights."""
import csv
import json
from pathlib import Path

from .smoke import probe
from .data import examples, allowed
import numpy as np

HERE = Path(__file__).parent


def compare():
    saved = json.loads((HERE/"smoke_report.json").read_text())
    rng = np.random.default_rng(42)
    pool = [r for r, name in allowed().items() if name == "training"]
    rows = []
    for group in ("stress", "timing"):
        for old in saved[f"independent_{group}_probes"]:
            rule = tuple(map(int, old["rules"]))
            b, epoch = old["budget"], old["epoch"]
            if group == "timing":
                replay = pool[rng.integers(len(pool))]
                np.testing.assert_equal(replay, rule)
                np.testing.assert_allclose(50*np.exp(rng.uniform(0,np.log(100))), b)
            batch = examples(rule, 50, rng if group == "timing" else None)
            row = dict(group=group, rules=old["rules"], epoch=epoch, budget=b)
            for mode in ("squared", "log"):
                diagnostics = {}
                rec = probe(rule, b, epoch, batch, mode, diagnostics)
                row.update({mode+"_"+k: v for k,v in diagnostics.items()})
                np.testing.assert_equal(rec["before"]["widths"], old["before"]["widths"])
                np.testing.assert_allclose(rec["losses"]["prediction"], old["losses"]["prediction"])
                if mode == "squared":
                    np.testing.assert_equal(rec["after"]["widths"], old["after"]["widths"])
                    for field in ("losses","losses_after","gradient_l2"):
                        for k, value in old[field].items():
                            np.testing.assert_allclose(rec[field][k], value, atol=1e-12)
                for phase, field in [("before","losses"), ("after","losses_after")]:
                    for k, v in rec[field].items():
                        row[f"{mode}_{phase}_{k}"] = v
                    row[f"{mode}_{phase}_widths"] = "x".join(map(str,rec[phase]["widths"]))
                    for k in ("count","soft","collapsed"):
                        row[f"{mode}_{phase}_{k}"] = rec[phase][k]
                row[mode+"_gradient"] = rec["global_l2"]
                for layer, value in rec["gradient_l2"].items():
                    row[f"{mode}_gradient_{layer}"] = value
            rows.append(row)
    with (HERE/"penalty_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for group in ("stress","timing"):
        subset = [r for r in rows if r["group"] == group]
        print(group, len(subset))
        for mode in ("squared", "log"):
            print(mode, "collapsed", sum(r[mode+"_after_collapsed"] for r in subset),
                  "mean norm", np.mean([r[mode+"_gradient"] for r in subset]))
    for row in rows:
        if row["group"] == "stress" and row["budget"] in (50,89,5000):
            print(row["epoch"], row["budget"], row["log_before_widths"])
            for mode in ("squared","log"):
                print(mode, *(f"{row[mode+'_'+k]:.7g}" for k in
                    ("before_prediction","before_budget","before_total","gradient","after_prediction","after_total")),
                    row[mode+"_after_widths"])


if __name__ == "__main__":
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        compare()
