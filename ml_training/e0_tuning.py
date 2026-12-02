"""
e0_tuning.py — Stage 6 experiment E0. Runs first; everything depends on it.

Grid search with inner 5-fold CV on the designated config (4PMU/3DG/050pct).
Writes frozen hyperparameters to frozen_params.json for every later experiment.

Two decisions made here that the rationale did not pin down:

  1. Scoring. Classification tunes on ACCURACY — the primary reported metric
     (Stage 5). Regression tunes on MAE, likewise the headline.
  2. Both feature sets are tuned SEPARATELY. Tuning on (b) and applying those
     parameters to (c) would handicap (c), biasing the Stage 2 pre-declared
     switching rule toward (b). Separate tuning keeps the ablation fair.

SVM uses probability=False during tuning — Platt scaling does not affect the
choice of C or gamma and costs ~5x. probability=True is restored for the runs
that need predict_proba.

  usage: python ml_training/e0_tuning.py
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              HistGradientBoostingRegressor)
from sklearn.svm import SVC, SVR
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold, KFold

import ckt7_data as D

warnings.filterwarnings("ignore")
SEED = 42
FOLDS = 5
CONFIG = (4, 3, 50)          # designated tuning config — stated in Methods
OUT = Path(__file__).parent / "frozen_params.json"

RF_GRID = {"n_estimators": [100, 300], "max_depth": [None, 20],
           "min_samples_leaf": [1, 2, 4], "max_features": ["sqrt", 0.3]}
SVM_GRID = {"clf__C": [1, 10, 100], "clf__gamma": ["scale", 0.01]}
SVR_GRID = {"reg__C": [1, 10, 100], "reg__gamma": ["scale", 0.01]}
HGB_GRID = {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [31, 63],
            "max_iter": [200, 500]}


def svm_pipe():
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("clf", SVC(kernel="rbf", class_weight="balanced",
                                 probability=False, random_state=SEED))])


def svr_pipe():
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("reg", SVR(kernel="rbf", epsilon=0.02))])


def search(name, est, grid, X, y, cv, scoring):
    t0 = time.time()
    gs = GridSearchCV(est, grid, cv=cv, scoring=scoring, n_jobs=-1, refit=False)
    gs.fit(X, y)
    dt = time.time() - t0
    score = gs.best_score_ if scoring == "accuracy" else -gs.best_score_
    print(f"    {name:5s} best={score:8.4f}  {gs.best_params_}  [{dt:.0f}s]")
    return {"params": gs.best_params_, "cv_score": float(score),
            "n_candidates": len(gs.cv_results_["params"]), "secs": round(dt, 1)}


def main():
    n_pmu, n_dg, pct = CONFIG
    print("=" * 78)
    print(f"E0 — HYPERPARAMETER TUNING   config {n_pmu}PMU/{n_dg}DG/{pct:03d}pct")
    print(f"inner {FOLDS}-fold CV, seed {SEED} | classification scores ACCURACY, "
          f"regression MAE")
    print("both feature sets tuned separately so the (c) ablation is a fair test")
    print("=" * 78)

    df = D.load_config(n_pmu, n_dg, pct)
    skf = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
    kf = KFold(FOLDS, shuffle=True, random_state=SEED)
    out = {"config": {"n_pmu": n_pmu, "n_dg": n_dg, "pct": pct},
           "folds": FOLDS, "seed": SEED,
           "scoring": {"classification": "accuracy", "regression": "neg_MAE"},
           "results": {}}

    for fs in ("b", "c"):
        print(f"\n{'='*78}\nFEATURE SET ({fs})\n{'='*78}")
        out["results"][fs] = {}

        for task in ("zone", "fault_type"):
            d = D.task_data(df, n_pmu, task, fs)
            print(f"\n  {task}  X_tree={d['X_tree'].shape}  X_kernel={d['X_kernel'].shape}")
            out["results"][fs][task] = {
                "n_features_tree": int(d["X_tree"].shape[1]),
                "RF": search("RF", RandomForestClassifier(
                                 class_weight="balanced", random_state=SEED, n_jobs=1),
                             RF_GRID, d["X_tree"], d["y"], skf, "accuracy"),
                "SVM": search("SVM", svm_pipe(), SVM_GRID,
                              d["X_kernel"], d["y"], skf, "accuracy"),
            }

        d = D.task_data(df, n_pmu, "distance", fs)
        print(f"\n  distance  X_tree={d['X_tree'].shape}  n={d['n_used']}/{d['n_total']}")
        sc = "neg_mean_absolute_error"
        out["results"][fs]["distance"] = {
            "n_features_tree": int(d["X_tree"].shape[1]),
            "RF": search("RF", RandomForestRegressor(random_state=SEED, n_jobs=1),
                         RF_GRID, d["X_tree"], d["y"], kf, sc),
            "HGB": search("HGB", HistGradientBoostingRegressor(
                              l2_regularization=1.0, random_state=SEED),
                          HGB_GRID, d["X_tree"], d["y"], kf, sc),
            "SVR": search("SVR", svr_pipe(), SVR_GRID, d["X_kernel"], d["y"], kf, sc),
        }

    OUT.write_text(json.dumps(out, indent=2))
    print(f"\n{'='*78}\nFROZEN -> {OUT.name}")
    print("These parameters are now fixed for E1-E7. Do not re-tune per config.")
    print("=" * 78)

    print("\nSUMMARY")
    for fs in ("b", "c"):
        for task, models in out["results"][fs].items():
            for m, r in models.items():
                if m == "n_features_tree":
                    continue
                p = {k.split("__")[-1]: v for k, v in r["params"].items()}
                print(f"  ({fs}) {task:11s} {m:4s} {r['cv_score']:8.4f}  {p}")


if __name__ == "__main__":
    main()
