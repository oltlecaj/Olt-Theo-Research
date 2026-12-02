"""
smoke_test.py — single-config end-to-end check before launching the Stage 6 matrix.

Runs one config through all three tasks, all models, the full Stage 5 metric set,
and the conditional cuts. The point is to catch bugs on run 1 rather than after
the full matrix.

  usage:  python ml_training/smoke_test.py [n_pmu] [n_dg] [pct] [feature_set]
  default: 4 3 50 b

HYPERPARAMETERS ARE PROVISIONAL. E0 (tuning) has not run; these are the prior
work's values carried over so the pipeline can be exercised. They are NOT the
frozen values and no number printed here is a result.
"""
from __future__ import annotations

import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              HistGradientBoostingRegressor)
from sklearn.svm import SVC, SVR
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, classification_report

import ckt7_data as D

warnings.filterwarnings("ignore", category=FutureWarning)
SEED = 42
FOLDS = 5


# ------------------------------------------------------------------ models

def rf_clf():
    return RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                  random_state=SEED, n_jobs=-1)


def svm_clf():
    # every stateful step inside the Pipeline (Stage 4)
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("clf", SVC(kernel="rbf", C=100, class_weight="balanced",
                                 probability=True, random_state=SEED))])


def rf_reg():
    return RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)


def hgb_reg():
    return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05,
                                         max_leaf_nodes=63, l2_regularization=1.0,
                                         random_state=SEED)


def svr_reg():
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("reg", SVR(kernel="rbf", C=10, epsilon=0.02))])


# ------------------------------------------------------------------ metrics

def classify(name, model, X, y, folds=FOLDS):
    """5-fold stratified CV, pooled out-of-fold. Top-1 and top-3 both from proba."""
    cv = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    t0 = time.time()
    proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba", n_jobs=1)
    classes = np.unique(y)
    pred = classes[proba.argmax(1)]

    order = np.argsort(-proba, axis=1)[:, :3]
    top3 = float(np.mean([y[i] in classes[order[i]] for i in range(len(y))]))

    # per-fold spread, for the Stage 5 variance rule
    per_fold = []
    for _, te in cv.split(X, y):
        per_fold.append(accuracy_score(y[te], pred[te]))

    return {
        "model": name,
        "acc": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "weighted_f1": f1_score(y, pred, average="weighted"),
        "top3": top3,
        "fold_std": float(np.std(per_fold)),
        "secs": time.time() - t0,
        "pred": pred,
    }


def regress(name, model, X, y, folds=FOLDS):
    cv = KFold(folds, shuffle=True, random_state=SEED)
    t0 = time.time()
    pred = cross_val_predict(model, X, y, cv=cv, n_jobs=1)
    err = np.abs(pred - y) * 1000.0          # metres
    per_fold = [np.mean(np.abs(pred[te] - y[te]) * 1000.0) for _, te in cv.split(X)]
    return {
        "model": name,
        "mae": err.mean(),
        "median": float(np.median(err)),
        "p90": float(np.percentile(err, 90)),
        "rel": err.mean() / (y.mean() * 1000.0),      # Stage 3 requirement
        "fold_std": float(np.std(per_fold)),
        "secs": time.time() - t0,
        "err": err,
    }


def conditional(err_or_correct, family, impedance, kind):
    """Stage 5 conditional cuts: by family, by impedance, and SLG x impedance."""
    rows = []
    for label, keys in (("family", family), ("impedance", impedance)):
        for k in sorted(pd.unique(keys)):
            m = keys == k
            rows.append((label, str(k), int(m.sum()), _agg(err_or_correct[m], kind)))
    slg = family == "SLG"
    for k in sorted(pd.unique(impedance[slg])):
        m = slg & (impedance == k)
        rows.append(("SLG x imp", str(k), int(m.sum()), _agg(err_or_correct[m], kind)))
    return rows


def _agg(v, kind):
    return float(np.mean(v)) if kind == "acc" else float(np.mean(v))


# ------------------------------------------------------------------ main

def main():
    a = sys.argv[1:]
    n_pmu = int(a[0]) if len(a) > 0 else 4
    n_dg = int(a[1]) if len(a) > 1 else 3
    pct = int(a[2]) if len(a) > 2 else 50
    fs = a[3] if len(a) > 3 else "b"

    print("=" * 74)
    print(f"SMOKE TEST  —  {n_pmu}PMU / {n_dg}DG / {pct:03d}pct  |  feature set ({fs})")
    print(f"{FOLDS}-fold stratified CV, pooled out-of-fold, seed {SEED}")
    print("HYPERPARAMETERS PROVISIONAL — E0 not run. No number here is a result.")
    print("=" * 74)

    df = D.load_config(n_pmu, n_dg, pct)
    print(f"\nloaded {len(df)} converged events | PMUs {D.pmu_ids(df)} | "
          f"{len(D.admitted_columns(df, n_pmu))} admitted columns")

    checks = []

    # ---------------- zone
    print("\n" + "-" * 74)
    d = D.task_data(df, n_pmu, "zone", fs)
    base = D.majority_baseline(d["y"])
    print(f"ZONE  (16-class)   X={d['X_tree'].shape}   majority baseline {base:.4f}")
    zres = []
    for nm, mdl, X in (("RF", rf_clf(), d["X_tree"]), ("SVM", svm_clf(), d["X_kernel"])):
        r = classify(nm, mdl, X, d["y"])
        zres.append(r)
        print(f"  {nm:4s} acc={r['acc']:.4f} (±{r['fold_std']:.4f})  "
              f"macroF1={r['macro_f1']:.4f}  wtdF1={r['weighted_f1']:.4f}  "
              f"top3={r['top3']:.4f}  [{r['secs']:.0f}s]")
        checks.append((f"zone {nm} beats baseline", r["acc"] > base))

    best = max(zres, key=lambda r: r["acc"])
    print(f"\n  per-class F1 ({best['model']}):")
    rep = classification_report(d["y"], best["pred"], output_dict=True, zero_division=0)
    per = [(k, v["f1-score"], int(v["support"])) for k, v in rep.items() if k.isdigit()]
    for k, f1, sup in sorted(per, key=lambda t: int(t[0])):
        print(f"    zone {k:>2}  F1={f1:.3f}  n={sup:>3}")
    checks.append(("all 16 zones present in report", len(per) == 16))
    checks.append(("no zone has zero recall", all(f > 0 for _, f, _ in per)))

    print(f"\n  conditional accuracy ({best['model']}):")
    corr = (best["pred"] == d["y"]).astype(float)
    for grp, k, n, v in conditional(corr, d["family"], d["impedance"], "acc"):
        print(f"    {grp:10s} {k:12s} n={n:>4}  acc={v:.4f}")

    # ---------------- fault type
    print("\n" + "-" * 74)
    d = D.task_data(df, n_pmu, "fault_type", fs)
    base = D.majority_baseline(d["y"])
    print(f"FAULT TYPE  (10-class)   X={d['X_tree'].shape}   baseline {base:.4f}")
    for nm, mdl, X in (("RF", rf_clf(), d["X_tree"]), ("SVM", svm_clf(), d["X_kernel"])):
        r = classify(nm, mdl, X, d["y"])
        print(f"  {nm:4s} acc={r['acc']:.4f} (±{r['fold_std']:.4f})  "
              f"macroF1={r['macro_f1']:.4f}  top3={r['top3']:.4f}  [{r['secs']:.0f}s]")
        checks.append((f"ftype {nm} beats baseline", r["acc"] > base))

    # ---------------- distance
    print("\n" + "-" * 74)
    try:
        d = D.task_data(df, n_pmu, "distance", fs)
    except RuntimeError as e:
        print(f"DISTANCE  skipped — {e}")
        d = None

    if d is not None:
        print(f"DISTANCE   X={d['X_tree'].shape}   "
              f"n={d['n_used']}/{d['n_total']}   mean target {d['y'].mean()*1000:.0f} m")
        rres = []
        for nm, mdl, X in (("RF", rf_reg(), d["X_tree"]),
                           ("HGB", hgb_reg(), d["X_tree"]),
                           ("SVR", svr_reg(), d["X_kernel"])):
            r = regress(nm, mdl, X, d["y"])
            rres.append(r)
            print(f"  {nm:4s} MAE={r['mae']:6.1f}m (±{r['fold_std']:.1f})  "
                  f"median={r['median']:6.1f}m  p90={r['p90']:6.1f}m  "
                  f"rel={r['rel']*100:5.2f}%  [{r['secs']:.0f}s]")
            checks.append((f"dist {nm} beats mean-predictor",
                           r["mae"] < np.mean(np.abs(d["y"] - d["y"].mean())) * 1000))

        bestr = min(rres, key=lambda r: r["mae"])
        print(f"\n  conditional MAE, metres ({bestr['model']}):")
        for grp, k, n, v in conditional(bestr["err"], d["family"], d["impedance"], "mae"):
            print(f"    {grp:10s} {k:12s} n={n:>4}  MAE={v:7.1f}m")

    # ---------------- sanity
    print("\n" + "=" * 74)
    print("SANITY CHECKS")
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}]  {name}")
    bad = [n for n, ok in checks if not ok]
    print("=" * 74)
    print("ALL CHECKS PASSED" if not bad else f"{len(bad)} CHECK(S) FAILED: {bad}")


if __name__ == "__main__":
    main()
