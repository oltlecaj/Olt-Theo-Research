"""
e6_conformal.py — Stage 6 experiment E6. Separate protocol from the headline.

Split-conformal prediction on the zone task, 60/20/20 train/calibration/test
(Stage 3 decision, option B). The calibration set must be held apart from both
training and evaluation: the threshold represents typical error on unseen data,
and computed on seen data it comes out too tight and the guarantee silently
fails.

LAC nonconformity:  s(x,y) = 1 - p(y | x)
Threshold:          q = Quantile(s_cal, ceil((n+1)(1-alpha)) / n)     <- finite-
                                                                        sample
                                                                        corrected
Prediction set:     C(x) = { y : p(y|x) >= 1 - q }
Guarantee:          P(Y in C(X)) >= 1 - alpha, distribution-free

Reported (Stage 5): empirical coverage AND average set size AND singleton rate.
Neither coverage nor size is meaningful alone — returning all 16 zones every
time has perfect coverage and zero utility.

Averaged over N_SEEDS splits, since a single 400-row calibration set is small.

  usage: python ml_training/e6_conformal.py
  output: e6_conformal.csv
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import ckt7_data as D
import models as M

warnings.filterwarnings("ignore")
FS, DG, PCT = "b", 3, 50
PMU_COUNTS = [1, 2, 3, 4, 6, 8]
ALPHAS = [0.20, 0.10, 0.05]
N_SEEDS = 10
HERE = Path(__file__).parent


def lac(proba_cal, y_cal, proba_test, y_test, classes, alpha):
    """Least-Ambiguous-set Classifier conformal, with finite-sample correction."""
    idx = {c: k for k, c in enumerate(classes)}
    s = 1.0 - np.array([proba_cal[i, idx[y]] for i, y in enumerate(y_cal)])
    n = len(s)

    level = np.ceil((n + 1) * (1 - alpha)) / n
    if level > 1:                      # cannot guarantee at this alpha with this n
        q = 1.0
    else:
        q = float(np.quantile(s, level, method="higher"))

    keep = proba_test >= (1.0 - q)     # C(x) = { y : p(y|x) >= 1 - q }
    sizes = keep.sum(1)
    covered = np.array([keep[i, idx[y]] for i, y in enumerate(y_test)])

    # top-3 on the same test rows, for the three-tier comparison
    top3 = np.argsort(-proba_test, 1)[:, :3]
    t3 = np.array([idx[y] in top3[i] for i, y in enumerate(y_test)])

    return {"coverage": float(covered.mean()),
            "avg_set": float(sizes.mean()),
            "median_set": float(np.median(sizes)),
            "singleton": float((sizes == 1).mean()),
            "le3": float((sizes <= 3).mean()),
            "top1": float((proba_test.argmax(1) ==
                           np.array([idx[y] for y in y_test])).mean()),
            "top3": float(t3.mean())}


def main():
    print("=" * 88)
    print(f"E6 — SPLIT CONFORMAL (LAC)   DG={DG}, {PCT:03d}pct, feature set ({FS})")
    print(f"60/20/20 train/calibration/test, {N_SEEDS} seeds, RF")
    print("=" * 88)

    rows, t0 = [], time.time()
    for n_pmu in PMU_COUNTS:
        df = D.load_config(n_pmu, DG, PCT)
        d = D.task_data(df, n_pmu, "zone", FS)
        X, y = d["X_tree"], d["y"]

        for seed in range(42, 42 + N_SEEDS):
            i_tr, i_rest = train_test_split(np.arange(len(y)), test_size=0.40,
                                            random_state=seed, stratify=y)
            i_cal, i_te = train_test_split(i_rest, test_size=0.50,
                                           random_state=seed, stratify=y[i_rest])
            model = M.rf_clf(FS, "zone").fit(X[i_tr], y[i_tr])
            classes = model.classes_
            p_cal, p_te = model.predict_proba(X[i_cal]), model.predict_proba(X[i_te])
            for a in ALPHAS:
                r = lac(p_cal, y[i_cal], p_te, y[i_te], classes, a)
                rows.append(dict(n_pmu=n_pmu, seed=seed, alpha=a,
                                 n_train=len(i_tr), n_cal=len(i_cal),
                                 n_test=len(i_te), **r))

    out = pd.DataFrame(rows)
    out.to_csv(HERE / "e6_conformal.csv", index=False)
    print(f"done in {time.time()-t0:.0f}s -> e6_conformal.csv")
    print(f"split sizes: train {out.n_train.iloc[0]} / cal {out.n_cal.iloc[0]} "
          f"/ test {out.n_test.iloc[0]}\n")

    print("[1] COVERAGE VALIDITY — achieved must be >= target (1 - alpha)\n")
    print(f"{'PMU':>4} " + "".join(f"{'a='+str(a):>16}" for a in ALPHAS))
    print(f"{'':>4} " + "".join(f"{'target '+f'{1-a:.2f}':>16}" for a in ALPHAS))
    # Realized coverage fluctuates: sd ~ sqrt(a(1-a)/n_test). Judge against that,
    # not against an arbitrary tolerance — the guarantee is on EXPECTED coverage.
    all_ok = True
    for n, g in out.groupby("n_pmu"):
        cells = []
        for a in ALPHAS:
            c = g[g.alpha == a].coverage
            sd = np.sqrt(a * (1 - a) / g.n_test.iloc[0])
            ok = c.mean() >= (1 - a) - sd
            all_ok &= ok
            cells.append(f"{c.mean():.3f}{'' if ok else ' !'}".rjust(16))
        print(f"{n:>4} " + "".join(cells))
    print("\n  sampling sd of realized coverage at n_test="
          f"{out.n_test.iloc[0]}: " +
          ", ".join(f"a={a}: {np.sqrt(a*(1-a)/out.n_test.iloc[0]):.4f}" for a in ALPHAS))
    print(f"  {'VALID — every mean within one sd of target' if all_ok else 'CHECK — coverage short by more than one sd somewhere'}")

    print("\n[2] EFFICIENCY — average set size (of 16 zones), and singleton rate\n")
    for a in ALPHAS:
        g = out[out.alpha == a]
        print(f"  alpha={a}  (target coverage {1-a:.0%})")
        print(f"  {'PMU':>4} {'coverage':>9} {'avg set':>8} {'median':>7} "
              f"{'singleton':>10} {'<=3 zones':>10}")
        for n, s in g.groupby("n_pmu"):
            print(f"  {n:>4} {s.coverage.mean():>9.3f} {s.avg_set.mean():>8.2f} "
                  f"{s.median_set.mean():>7.1f} {s.singleton.mean():>10.1%} "
                  f"{s.le3.mean():>10.1%}")
        print()

    print("[3] THREE-TIER COMPARISON\n")
    print("  Top-3 is a fixed 3-zone shortlist with no guarantee. The fair comparison")
    print("  is against conformal at an alpha whose coverage MATCHES OR EXCEEDS top-3's,")
    print("  then asking which returns fewer zones.\n")
    print(f"{'PMU':>4} {'top-1':>7} | {'top-3 cov':>10} {'size':>6} | "
          f"{'conf a=0.05':>12} {'size':>6} | verdict")
    for n in PMU_COUNTS:
        t1 = out[(out.n_pmu == n) & (out.alpha == 0.10)].top1.mean()
        t3 = out[(out.n_pmu == n) & (out.alpha == 0.10)].top3.mean()
        c = out[(out.n_pmu == n) & (out.alpha == 0.05)]
        cov, size = c.coverage.mean(), c.avg_set.mean()
        v = ("WINS both" if cov >= t3 and size < 3.0
             else "higher cov, bigger set" if cov >= t3 else "loses")
        print(f"{n:>4} {t1:>7.3f} | {t3:>10.3f} {3.0:>6.1f} | "
              f"{cov:>12.3f} {size:>6.2f} | {v}")


if __name__ == "__main__":
    main()
