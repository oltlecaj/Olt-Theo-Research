"""
summarize.py — read E1 outputs and print the paper-facing tables.

Reads e1_results_{fs}.csv / e1_conditional_{fs}.csv, applies the Stage 5
variance rule, and prints the four tables the results section needs.

  usage: python ml_training/summarize.py [feature_set]   # default b
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
DG_LEVELS = [0, 1, 2, 3]


def main():
    fs = sys.argv[1] if len(sys.argv) > 1 else "b"
    res = pd.read_csv(HERE / f"e1_results_{fs}.csv")
    con = pd.read_csv(HERE / f"e1_conditional_{fs}.csv")

    bar = "=" * 82
    print(bar); print(f"E1/E2 SUMMARY — feature set ({fs})"); print(bar)

    # ---------------- 1. budget curve, zone
    print("\n[1] SENSOR-BUDGET CURVE — zone, RF, mean over DG levels")
    print(f"    majority baseline {res[res.task=='zone'].baseline.iloc[0]:.4f}\n")
    z = res[(res.task == "zone") & (res.model == "RF")].groupby("n_pmu")
    print(f"{'PMU':>4} {'acc':>8} {'±std':>7} {'excl z16':>9} {'top-3':>7} {'macroF1':>8}")
    for n, g in z:
        print(f"{n:>4} {g.acc.mean():>8.4f} {g.fold_std.mean():>7.4f} "
              f"{g.acc_excl_z16.mean():>9.4f} {g.top3.mean():>7.4f} {g.macro_f1.mean():>8.4f}")

    print("\n    RF vs SVM (zone acc, mean over DG):")
    p = res[res.task == "zone"].pivot_table(index="n_pmu", columns="model", values="acc")
    print(f"{'PMU':>4} {'RF':>8} {'SVM':>8} {'gap':>8}")
    for n, r in p.iterrows():
        print(f"{n:>4} {r.RF:>8.4f} {r.SVM:>8.4f} {r.RF-r.SVM:>8.4f}")

    # ---------------- 2. distance
    print("\n[2] DISTANCE — per model, mean over DG levels")
    d = res[res.task == "distance"]
    print(f"{'PMU':>4} {'model':>5} {'MAE m':>8} {'median':>8} {'p90':>8} "
          f"{'rel %':>7} {'target m':>9}")
    for n, g in d.groupby("n_pmu"):
        for m in ["RF", "HGB", "SVR"]:
            gm = g[g.model == m]
            if not len(gm):
                continue
            print(f"{n:>4} {m:>5} {gm.mae.mean():>8.1f} {gm['median'].mean():>8.1f} "
                  f"{gm.p90.mean():>8.1f} {gm.rel.mean()*100:>7.2f} "
                  f"{gm.mean_target_m.mean():>9.0f}")

    print("\n    *** Stage 3 finding — absolute vs relative move in OPPOSITE directions:")
    best = d.loc[d.groupby(["n_pmu", "dg"]).mae.idxmin()]
    b = best.groupby("n_pmu").agg(mae=("mae", "mean"), rel=("rel", "mean"),
                                  tgt=("mean_target_m", "mean"))
    print(f"{'PMU':>4} {'MAE m':>8} {'rel %':>8} {'target m':>9}")
    for n, r in b.iterrows():
        print(f"{n:>4} {r.mae:>8.1f} {r.rel*100:>8.2f} {r.tgt:>9.0f}")
    lo, hi = b.index.min(), b.index.max()
    print(f"\n    {lo}->{hi} PMU:  MAE {b.mae[lo]:.0f} -> {b.mae[hi]:.0f} m "
          f"({(1-b.mae[hi]/b.mae[lo])*100:+.0f}% 'better')")
    print(f"                target {b.tgt[lo]:.0f} -> {b.tgt[hi]:.0f} m "
          f"({(1-b.tgt[hi]/b.tgt[lo])*100:+.0f}% smaller)")
    print(f"                relative error {b.rel[lo]*100:.1f}% -> {b.rel[hi]*100:.1f}% "
          f"({'WORSE' if b.rel[hi]>b.rel[lo] else 'better'})")

    # ---------------- 3. DER invariance
    print("\n[3] E2 — DER INVARIANCE (Stage 5 rule: real only if range > 2x fold-std)")
    for task, model, col, fmt in (("zone", "RF", "acc", "{:8.4f}"),
                                  ("fault_type", "RF", "acc", "{:8.4f}")):
        print(f"\n    {task} ({model}):")
        print(f"{'PMU':>4} " + " ".join(f"{d_}DG".rjust(8) for d_ in DG_LEVELS) +
              f" {'range':>8} {'2xstd':>8}  verdict")
        sub = res[(res.task == task) & (res.model == model)]
        for n, g in sub.groupby("n_pmu"):
            by = g.set_index("dg")[col]
            rng, thr = by.max() - by.min(), 2 * g.fold_std.mean()
            print(f"{n:>4} " + " ".join(fmt.format(by[d_]) for d_ in DG_LEVELS) +
                  f" {rng:>8.4f} {thr:>8.4f}  "
                  f"{'REAL trend' if rng > thr else 'within noise'}")

    # ---------------- 4. conditional
    print("\n[4] CONDITIONAL RESULTS (mean over DG)")
    for task, kind, unit in (("zone", "acc", ""), ("distance", "mae", " m")):
        sub = con[con.task == task]
        if not len(sub):
            continue
        print(f"\n    {task} by cut, across PMU counts:")
        for cut in ["family", "impedance", "SLG_x_impedance"]:
            s = sub[sub.cut == cut]
            if not len(s):
                continue
            piv = s.pivot_table(index="level", columns="n_pmu", values="value")
            print(f"\n      {cut}")
            hdr = "      " + f"{'level':<12}" + "".join(f"{int(c):>9}" for c in piv.columns)
            print(hdr + "  PMU")
            for lvl, r in piv.iterrows():
                print("      " + f"{lvl:<12}" +
                      "".join(f"{v:>9.3f}" for v in r.values) + unit)


if __name__ == "__main__":
    main()
