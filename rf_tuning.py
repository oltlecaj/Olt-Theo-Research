"""
rf_tuning.py
============
How much is hyperparameter tuning actually worth? 6 PMU / 3 DG / 50% dropout.

NESTED cross-validation, which matters for honesty:
  outer 5-fold  -> the score we report (each test fold is scored by a model
                   whose hyperparameters were chosen without ever seeing it)
  inner 3-fold  -> searches the grid, using ONLY that outer fold's training data

Tuning inside the same CV you report would leak: you would be picking settings
that happen to suit those particular test folds, and the reported accuracy
would be optimistic. Nested CV is the standard fix.

The untuned baseline runs on the SAME outer folds, so the comparison is paired.

Baselines (what every earlier result in this project used):
  classification : n_estimators=200, max_features='sqrt', min_samples_leaf=1
  regression     : n_estimators=200, max_features=0.3,   min_samples_leaf=2
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import StratifiedKFold, KFold, GridSearchCV

F = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2\Final\6PMU\3DG\050pct\results.csv"
META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km"}
SENT = -999.0
OUTER, INNER = 5, 3
SEED = 0
# n_estimators is left fixed at 300: more trees only ever helps a forest (it
# just costs time), so it is not a real accuracy knob. The knobs that matter
# are how many features each split sees and how deep leaves may go.
GRID = {"max_features": ["sqrt", 0.1, 0.3, 0.5],
        "min_samples_leaf": [1, 2, 5]}


def main():
    df = pd.read_csv(F, low_memory=False)
    cols = [c for c in df.columns if c not in META]
    X = np.nan_to_num(df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float),
                      nan=SENT, posinf=SENT, neginf=SENT)
    print(f"6 PMU / 3 DG / 50% dropout   n={len(df)}  features={X.shape[1]}")
    print(f"nested CV: outer {OUTER}-fold, inner {INNER}-fold, grid={len(GRID['max_features'])*len(GRID['min_samples_leaf'])} combos\n")

    tasks = [
        ("ZONE (accuracy %)",          df["zone"].to_numpy(),      "clf"),
        ("FAULT TYPE (accuracy %)",    df["fault_type"].to_numpy(),"clf"),
        ("DISTANCE trunk (MAE m)",     pd.to_numeric(df["true_dist_km"], errors="coerce").to_numpy(float), "reg"),
        ("DISTANCE full path (MAE m)", pd.to_numeric(df["true_path_km"], errors="coerce").to_numpy(float), "reg"),
    ]

    for name, y, kind in tasks:
        keep = ~pd.isna(y)
        Xg, yg = X[keep], y[keep]
        if kind == "clf":
            splitter = StratifiedKFold(OUTER, shuffle=True, random_state=SEED).split(Xg, yg)
            base_mk = lambda: RandomForestClassifier(n_estimators=200, random_state=SEED,
                                                     n_jobs=-1, max_features="sqrt")
            tune_mk = lambda: RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
            scorer, sign = "accuracy", 1
            sc = lambda p, t: (p == t).mean()*100
        else:
            splitter = KFold(OUTER, shuffle=True, random_state=SEED).split(Xg)
            base_mk = lambda: RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1,
                                                    max_features=0.3, min_samples_leaf=2)
            tune_mk = lambda: RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)
            scorer, sign = "neg_mean_absolute_error", -1
            sc = lambda p, t: np.mean(np.abs(p - t))*1000

        base_s, tuned_s, picks = [], [], []
        for tr, te in splitter:
            b = base_mk().fit(Xg[tr], yg[tr])
            base_s.append(sc(b.predict(Xg[te]), yg[te]))
            inner = (StratifiedKFold(INNER, shuffle=True, random_state=SEED) if kind == "clf"
                     else KFold(INNER, shuffle=True, random_state=SEED))
            gs = GridSearchCV(tune_mk(), GRID, scoring=scorer, cv=inner, n_jobs=1, refit=True)
            gs.fit(Xg[tr], yg[tr])
            tuned_s.append(sc(gs.best_estimator_.predict(Xg[te]), yg[te]))
            picks.append(gs.best_params_)
        b, t = np.array(base_s), np.array(tuned_s)
        d = t.mean() - b.mean()
        # paired across the same outer folds
        diff = t - b
        se = diff.std(ddof=1)/np.sqrt(len(diff))
        better = ("higher" if kind == "clf" else "lower")
        gain = d if kind == "clf" else -d
        print(f"{name}")
        print(f"   untuned baseline : {b.mean():8.2f}  (+/- {b.std():.2f})")
        print(f"   nested-CV tuned  : {t.mean():8.2f}  (+/- {t.std():.2f})")
        print(f"   change           : {d:+8.2f}   -> {'BETTER' if gain > 0 else 'WORSE'}"
              f"   ({'significant' if abs(d) > 2*se else 'not significant'}, paired)")
        cnt = {}
        for p in picks:
            k = f"max_features={p['max_features']}, min_samples_leaf={p['min_samples_leaf']}"
            cnt[k] = cnt.get(k, 0) + 1
        print(f"   chosen per fold  : " + "; ".join(f"{k} x{v}" for k, v in
                                                    sorted(cnt.items(), key=lambda x: -x[1])))
        print(flush=True)


if __name__ == "__main__":
    main()
