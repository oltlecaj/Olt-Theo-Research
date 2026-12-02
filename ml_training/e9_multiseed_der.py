"""
e9_multiseed_der.py — harden the E2 DER finding against a fuller variance estimate.

Added in response to review. The Stage 5 rule used 2 x FOLD std, which measures
only how much accuracy moves across CV folds within a single seed. It does not
capture seed-to-seed variance (different fold assignments, different RF
bootstraps). Several E2 verdicts were marginal against that threshold:

    2 PMU: range 0.0500 vs 2x fold std 0.0417
    3 PMU: range 0.0465 vs 0.0390

Since the DER finding directly contradicts a prior conclusion, it deserves the
stricter test. Here each (PMU, DG) cell is evaluated over N_SEEDS independent
5-fold CV runs, giving a seed-level standard deviation. The DER trend is then
judged against 2 x SEED std, which is the honest bar.

  usage: python ml_training/e9_multiseed_der.py [n_seeds]   # default 10
  output: e9_multiseed_der.csv
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score

import ckt7_data as D
import models as M

warnings.filterwarnings("ignore")
PMU_COUNTS = [1, 2, 3, 4, 6, 8]
DG_LEVELS = [0, 1, 2, 3]
HERE = Path(__file__).parent


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    seeds = list(range(42, 42 + n_seeds))
    print("=" * 84)
    print(f"E9 — MULTI-SEED DER TEST   {n_seeds} seeds x 5-fold CV per cell")
    print("Judges the DER trend against 2 x SEED std, not 2 x fold std.")
    print("=" * 84)

    rows, t0 = [], time.time()
    for n_pmu in PMU_COUNTS:
        for dg in DG_LEVELS:
            df = D.load_config(n_pmu, dg, 50)
            d = D.task_data(df, n_pmu, "zone", "b")
            X, y = d["X_tree"], d["y"]
            accs = []
            for s in seeds:
                model = M.rf_clf("b", "zone")
                model.set_params(random_state=s)
                pred = cross_val_predict(
                    model, X, y,
                    cv=StratifiedKFold(5, shuffle=True, random_state=s))
                accs.append(accuracy_score(y, pred))
            rows.append(dict(n_pmu=n_pmu, dg=dg, mean=float(np.mean(accs)),
                             seed_std=float(np.std(accs)), lo=min(accs), hi=max(accs)))
            print(f"  {n_pmu}PMU {dg}DG  {np.mean(accs):.4f} ± {np.std(accs):.4f} "
                  f"[{min(accs):.4f}, {max(accs):.4f}]")

    out = pd.DataFrame(rows)
    out.to_csv(HERE / "e9_multiseed_der.csv", index=False)
    print(f"\ndone in {time.time()-t0:.0f}s -> e9_multiseed_der.csv")

    print("\n" + "=" * 84)
    print("DER VERDICT under the stricter test")
    print("=" * 84)
    print(f"\n{'PMU':>4} " + " ".join(f"{d}DG".rjust(8) for d in DG_LEVELS) +
          f" {'range':>8} {'2xseed':>8} {'2xfold':>8}  verdict")

    fold = pd.read_csv(HERE / "e1_results_b.csv")
    fold = fold[(fold.task == "zone") & (fold.model == "RF")]

    n_real = 0
    for n_pmu, g in out.groupby("n_pmu"):
        by = g.set_index("dg")["mean"]
        rng = by.max() - by.min()
        thr_seed = 2 * g.seed_std.mean()
        thr_fold = 2 * fold[fold.n_pmu == n_pmu].fold_std.mean()
        real = rng > thr_seed
        n_real += real
        print(f"{n_pmu:>4} " + " ".join(f"{by[d]:8.4f}" for d in DG_LEVELS) +
              f" {rng:>8.4f} {thr_seed:>8.4f} {thr_fold:>8.4f}  "
              f"{'REAL' if real else 'within noise'}")

    print(f"\n  REAL at {n_real} of {len(PMU_COUNTS)} PMU counts under 2 x SEED std")
    print(f"  (E1 reported 5 of 6 under the looser 2 x fold std)")

    # direction check — does accuracy rise with DG regardless of significance?
    print("\n  DIRECTION CHECK — 0DG vs 3DG, independent of any threshold:")
    ups = 0
    for n_pmu, g in out.groupby("n_pmu"):
        by = g.set_index("dg")["mean"]
        delta = by[3] - by[0]
        ups += delta > 0
        print(f"    {n_pmu}PMU: {by[0]:.4f} -> {by[3]:.4f}  ({delta:+.4f})")
    print(f"\n  accuracy rises with DER at {ups} of {len(PMU_COUNTS)} PMU counts")
    print("  A consistent direction across all budgets is evidence in its own right,")
    print("  independent of whether any single cell clears a significance bar.")


if __name__ == "__main__":
    main()
