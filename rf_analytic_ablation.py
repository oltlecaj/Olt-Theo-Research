"""
rf_analytic_ablation.py
=======================
Does the ANALYTIC two-ended estimate (d_*_km, resid_*_km) actually help the ML
DISTANCE regressor, or can the forest do just as well from the raw phasors?

This is the distance counterpart of the zone-accuracy ablation in
rf_distance_role.py (which found only +0.5 pts, not significant). Distance is
the case where the analytic columns should matter MOST -- they are literally an
estimate of the target -- so if they add nothing here, they add nothing
anywhere.

Three feature sets, identical folds, fresh model each:
    FULL      : everything (248 PMU + 147 SM zone + 5 d_* + 5 resid_*)
    NO-ANALYTIC: drop d_* and resid_*  -> forest must work from phasors alone
    ONLY-ANALYTIC: just the 5 d_* + 5 resid_* columns (how far do they get alone?)

NOTE: true_dist_km / true_path_km are TARGETS and are never features.
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

ROOT = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2\Final"
META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km"}
SENT = -999.0
NFOLD, SEEDS = 5, (0, 1)
CASES = [(4, 3), (8, 0), (8, 3)]


def X_of(df, mode):
    cols = []
    for c in df.columns:
        if c in META:
            continue
        an = c.startswith("d_") or c.startswith("resid_")
        if mode == "no_analytic" and an:
            continue
        if mode == "only_analytic" and not an:
            continue
        cols.append(c)
    X = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    return np.nan_to_num(X, nan=SENT, posinf=SENT, neginf=SENT), cols


def err(X, y):
    k = ~np.isnan(y); X, y = X[k], y[k]
    out = []
    for sd in SEEDS:
        p = np.full(len(y), np.nan)
        for tr, te in KFold(NFOLD, shuffle=True, random_state=sd).split(X):
            m = RandomForestRegressor(n_estimators=200, random_state=sd, n_jobs=-1,
                                      max_features=0.3, min_samples_leaf=2).fit(X[tr], y[tr])
            p[te] = m.predict(X[te])
        out.append(np.abs(p - y)*1000)
    return np.concatenate(out)


if __name__ == "__main__":
    for npmu, ndg in CASES:
        df = pd.read_csv(os.path.join(ROOT, f"{npmu}PMU", f"{ndg}DG", "050pct", "results.csv"),
                         low_memory=False)
        print(f"\n{'='*78}\n{npmu} PMU, {ndg} DG\n{'='*78}")
        for tgt in ("true_dist_km", "true_path_km"):
            y = pd.to_numeric(df[tgt], errors="coerce").to_numpy(float)
            print(f"  target = {tgt}")
            base = None
            for mode, lbl in (("full", "FULL (all features)"),
                              ("no_analytic", "NO analytic d_*/resid_*"),
                              ("only_analytic", "ONLY analytic (10 cols)")):
                X, cols = X_of(df, mode)
                e = err(X, y)
                if base is None:
                    base = e
                d = np.mean(e) - np.mean(base)
                se = np.sqrt(np.var(e)/len(e) + np.var(base)/len(base))
                tag = "" if mode == "full" else \
                      f"   {d:+7.1f} m vs FULL  {'SIG' if abs(d) > 2*se else 'ns'}"
                print(f"     {lbl:26} feats={len(cols):4}  MAE={np.mean(e):7.1f}  "
                      f"med={np.median(e):6.1f}{tag}", flush=True)
