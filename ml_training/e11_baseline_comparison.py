"""
e11_baseline_comparison.py — head-to-head against a classical baseline.

Added in response to review: the work had no comparison against a working
non-ML method, which reviewers of ML-for-protection papers reliably ask for.

The dataset already ships one. `d_PMU{A}_PMU{B}_km` is a two-ended
impedance-based fault location computed from the PMU phasors
(`build_pmu_2_4_8_11_nodg.py:279-282`):

    Za = (Va - Vb + Zt*Ib) / (Ia + Ib)      then  d = imag(Za) -> km

This is the textbook two-ended method, not a strawman. It requires no training,
and — contrary to an earlier reading of the per-column null counts — it covers
**every** event that carries a distance label: each fault falls between exactly
one adjacent PMU pair, so the three columns together span all 1,861.

Three estimators are compared on identical events:
  analytic   the two-ended impedance calculation above
  learned    HGB with frozen E0 parameters, 5-fold out-of-fold
  mean       predict the training mean — the trivial floor

  usage: python ml_training/e11_baseline_comparison.py
  output: e11_baseline.csv
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_predict

import ckt7_data as D
import models as M

warnings.filterwarnings("ignore")
PMU_COUNTS = [2, 3, 4, 6, 8]        # 1 PMU has no distance labels
DG_LEVELS = [0, 1, 2, 3]
HERE = Path(__file__).parent


def stats(err):
    return dict(mae=float(err.mean()), median=float(np.median(err)),
                p90=float(np.percentile(err, 90)))


def main():
    print("=" * 88)
    print("E11 — LEARNED vs CLASSICAL TWO-ENDED IMPEDANCE")
    print("Identical events, identical target. Analytic needs no training.")
    print("=" * 88)

    rows, t0 = [], time.time()
    for n_pmu in PMU_COUNTS:
        for dg in DG_LEVELS:
            df = D.load_config(n_pmu, dg, 50)
            d = D.task_data(df, n_pmu, "distance", "b")
            y = d["y"]
            keep = df["true_dist_km"].notna().to_numpy()

            dc = [c for c in df.columns if c.startswith("d_PMU")]
            analytic = df.loc[keep, dc].bfill(axis=1).iloc[:, 0].to_numpy()

            ok = ~np.isnan(analytic)          # events the analytic method covers
            pred = cross_val_predict(M.hgb_reg("b"), d["X_tree"], y,
                                     cv=KFold(5, shuffle=True, random_state=42))

            for name, e in (
                    ("analytic", np.abs(analytic[ok] - y[ok]) * 1000),
                    ("learned", np.abs(pred[ok] - y[ok]) * 1000),
                    ("mean", np.abs(y[ok].mean() - y[ok]) * 1000)):
                rows.append(dict(n_pmu=n_pmu, dg=dg, method=name,
                                 n=int(ok.sum()), coverage=ok.mean(),
                                 mean_target_m=float(y[ok].mean() * 1000),
                                 **stats(e)))

            # conditional on impedance — two-ended methods are known to be
            # sensitive to fault resistance
            imp = d["impedance"][ok]
            for name, e in (("analytic", np.abs(analytic[ok] - y[ok]) * 1000),
                            ("learned", np.abs(pred[ok] - y[ok]) * 1000)):
                for lvl in np.unique(imp):
                    m = imp == lvl
                    rows.append(dict(n_pmu=n_pmu, dg=dg, method=name + "_" + lvl,
                                     n=int(m.sum()), coverage=np.nan,
                                     mean_target_m=np.nan, **stats(e[m])))
        print(f"  {n_pmu}PMU done  [{time.time()-t0:.0f}s]")

    out = pd.DataFrame(rows)
    out.to_csv(HERE / "e11_baseline.csv", index=False)
    print(f"\ndone in {time.time()-t0:.0f}s -> e11_baseline.csv")

    core = out[out.method.isin(["analytic", "learned", "mean"])]

    print("\n[1] HEAD-TO-HEAD, mean over DG levels\n")
    print(f"{'PMU':>4} {'n':>6} {'cov':>6} | {'analytic MAE':>13} {'learned MAE':>12} "
          f"{'ratio':>7} | {'analytic med':>13} {'learned med':>12}")
    for n, g in core.groupby("n_pmu"):
        a = g[g.method == "analytic"]; l = g[g.method == "learned"]
        print(f"{n:>4} {a.n.mean():>6.0f} {a.coverage.mean():>6.1%} | "
              f"{a.mae.mean():>13.0f} {l.mae.mean():>12.0f} "
              f"{a.mae.mean()/l.mae.mean():>6.1f}x | "
              f"{a['median'].mean():>13.0f} {l['median'].mean():>12.0f}")

    print("\n[2] ALL THREE ESTIMATORS (MAE, m)\n")
    piv = core.pivot_table(index="n_pmu", columns="method", values="mae")
    print(f"{'PMU':>4} {'mean-predictor':>15} {'analytic':>10} {'learned':>9}")
    for n, r in piv.iterrows():
        print(f"{n:>4} {r['mean']:>15.0f} {r['analytic']:>10.0f} {r['learned']:>9.0f}")

    print("\n[3] DOES THE ANALYTIC METHOD DEGRADE WITH DER PENETRATION?\n")
    print(f"{'PMU':>4} " + "".join(f"{f'{d}DG':>18}" for d in DG_LEVELS))
    print(f"{'':>4} " + "".join(f"{'analytic/learned':>18}" for _ in DG_LEVELS))
    for n, g in core.groupby("n_pmu"):
        cells = []
        for d_ in DG_LEVELS:
            a = g[(g.method == "analytic") & (g.dg == d_)].mae.mean()
            l = g[(g.method == "learned") & (g.dg == d_)].mae.mean()
            cells.append(f"{a:.0f} / {l:.0f} m".rjust(18))
        print(f"{n:>4} " + "".join(cells))
    for meth in ("analytic", "learned"):
        by = core[core.method == meth].groupby("dg").mae.mean()
        print(f"  {meth:>8}: 0DG {by[0]:.0f} m -> 3DG {by[3]:.0f} m "
              f"({(by[3]/by[0]-1)*100:+.0f}%)")

    print("\n[4] SENSITIVITY TO FAULT RESISTANCE (MAE m, 8 PMU, mean over DG)\n")
    sub = out[(out.n_pmu == 8) & out.method.str.contains("_")]
    print(f"{'impedance':>12} {'analytic':>10} {'learned':>9} {'ratio':>7}")
    for lvl in ["bolted", "arc", "wet_grass", "dry_grass"]:
        a = sub[sub.method == f"analytic_{lvl}"].mae.mean()
        l = sub[sub.method == f"learned_{lvl}"].mae.mean()
        if not np.isnan(a):
            print(f"{lvl:>12} {a:>10.0f} {l:>9.0f} {a/l:>6.1f}x")


if __name__ == "__main__":
    main()
