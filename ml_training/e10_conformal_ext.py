"""
e10_conformal_ext.py — extend E6 across DG levels and to SVM.

Added in response to review. E6 ran DG=3, RF only. Two gaps:

  (a) E2 shows DER genuinely affects accuracy, so conformal efficiency measured
      at DG=3 may not hold at DG=0. Spot-checked here across all four DG levels.
  (b) The claim that the conformal guarantee is "model-agnostic, holding for
      both RF and SVM" is not backed by an RF-only run. SVM is added so the
      claim is either supported or dropped on evidence.

Same protocol as E6: split-conformal, LAC, 60/20/20, finite-sample corrected
quantile, averaged over seeds.

  usage: python ml_training/e10_conformal_ext.py [n_seeds]   # default 5
  output: e10_conformal_ext.csv
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import ckt7_data as D
import models as M
from e6_conformal import lac

warnings.filterwarnings("ignore")
PMU_COUNTS = [1, 2, 3, 4, 6, 8]
DG_LEVELS = [0, 1, 2, 3]
ALPHAS = [0.10, 0.05]
HERE = Path(__file__).parent


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    seeds = list(range(42, 42 + n_seeds))
    print("=" * 84)
    print(f"E10 — CONFORMAL across DG levels and models   {n_seeds} seeds, 60/20/20")
    print("=" * 84)

    rows, t0 = [], time.time()
    for n_pmu in PMU_COUNTS:
        for dg in DG_LEVELS:
            df = D.load_config(n_pmu, dg, 50)
            d = D.task_data(df, n_pmu, "zone", "b")
            for mname in ("RF", "SVM"):
                for seed in seeds:
                    X = d["X_tree"] if mname == "RF" else d["X_kernel"]
                    y = d["y"]
                    i_tr, i_rest = train_test_split(np.arange(len(y)), test_size=0.40,
                                                    random_state=seed, stratify=y)
                    i_cal, i_te = train_test_split(i_rest, test_size=0.50,
                                                   random_state=seed,
                                                   stratify=y[i_rest])
                    est = (M.rf_clf("b", "zone") if mname == "RF"
                           else M.svm_clf("b", "zone", probability=True))
                    est.fit(X[i_tr], y[i_tr])
                    classes = (est.classes_ if mname == "RF"
                               else est.named_steps["clf"].classes_)
                    p_cal, p_te = est.predict_proba(X[i_cal]), est.predict_proba(X[i_te])
                    for a in ALPHAS:
                        r = lac(p_cal, y[i_cal], p_te, y[i_te], classes, a)
                        rows.append(dict(n_pmu=n_pmu, dg=dg, model=mname,
                                         seed=seed, alpha=a, **r))
            print(f"  {n_pmu}PMU {dg}DG done  [{time.time()-t0:.0f}s]")

    out = pd.DataFrame(rows)
    out.to_csv(HERE / "e10_conformal_ext.csv", index=False)
    print(f"\ndone in {time.time()-t0:.0f}s -> e10_conformal_ext.csv")

    print("\n[A] DOES CONFORMAL EFFICIENCY HOLD ACROSS DG LEVELS? (RF, alpha=0.10)\n")
    g = out[(out.model == "RF") & (out.alpha == 0.10)]
    print(f"{'PMU':>4} " + "".join(f"{f'{d}DG':>18}" for d in DG_LEVELS))
    print(f"{'':>4} " + "".join(f"{'cov / size':>18}" for _ in DG_LEVELS))
    for n, s in g.groupby("n_pmu"):
        cells = []
        for d_ in DG_LEVELS:
            x = s[s.dg == d_]
            cells.append(f"{x.coverage.mean():.3f} / {x.avg_set.mean():.2f}".rjust(18))
        print(f"{n:>4} " + "".join(cells))
    rng = g.groupby(["n_pmu", "dg"]).avg_set.mean().groupby("n_pmu").agg(["min", "max"])
    print("\n  set-size range across DG:")
    for n, r in rng.iterrows():
        print(f"    {n}PMU: {r['min']:.2f} to {r['max']:.2f}  (spread {r['max']-r['min']:.2f} zones)")

    print("\n[B] IS THE GUARANTEE MODEL-AGNOSTIC? RF vs SVM\n")
    print(f"{'PMU':>4} {'DG':>3} {'alpha':>6} | {'RF cov':>7} {'RF size':>8} | "
          f"{'SVM cov':>8} {'SVM size':>9}")
    for (n, d_, a), s in out.groupby(["n_pmu", "dg", "alpha"]):
        if d_ != 3:
            continue
        rf, sv = s[s.model == "RF"], s[s.model == "SVM"]
        print(f"{n:>4} {d_:>3} {a:>6} | {rf.coverage.mean():>7.3f} "
              f"{rf.avg_set.mean():>8.2f} | {sv.coverage.mean():>8.3f} "
              f"{sv.avg_set.mean():>9.2f}")

    print("\n  coverage validity by model (all cells, vs target):")
    for m, s in out.groupby("model"):
        ok = all(x.coverage.mean() >= (1 - a) - np.sqrt(a * (1 - a) / 400)
                 for a, x in s.groupby("alpha"))
        for a, x in s.groupby("alpha"):
            print(f"    {m:>4} alpha={a}: mean coverage {x.coverage.mean():.3f} "
                  f"(target {1-a:.2f})")
        print(f"    -> {m}: {'VALID' if ok else 'CHECK'}")


if __name__ == "__main__":
    main()
