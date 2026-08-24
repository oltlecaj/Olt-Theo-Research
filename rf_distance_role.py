"""
rf_distance_role.py
===================
Q1. Do the two-ended distance features (d_*, resid_*) help ZONE accuracy?
    -> zone classification with and without them, same folds, fresh model.

Q2. How accurate is fault DISTANCE estimation?
    -> three things compared on the same events:
       ANALYTIC : the two-ended formula output d_*_km, straight up (no ML)
       ML trunk : RF regression on true_dist_km (distance along the trunk
                  from the near PMU)
       ML path  : RF regression on true_path_km (trunk + lateral run, i.e.
                  the full conductor distance a crew would walk)
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import StratifiedKFold, KFold

ROOT = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2\Final"
META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km"}
SENT = -999.0
NFOLD = 5
SEEDS = (0, 1)
DPCT = 50


def load(npmu, ndg):
    f = os.path.join(ROOT, f"{npmu}PMU", f"{ndg}DG", f"{DPCT:03d}pct", "results.csv")
    return pd.read_csv(f, low_memory=False)


def X_of(df, drop_dist=False):
    cols = []
    for c in df.columns:
        if c in META:
            continue
        if drop_dist and (c.startswith("d_") or c.startswith("resid_")):
            continue
        cols.append(c)
    X = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    return np.nan_to_num(X, nan=SENT, posinf=SENT, neginf=SENT), cols


def zone_acc(X, y):
    s = []
    for sd in SEEDS:
        for tr, te in StratifiedKFold(NFOLD, shuffle=True, random_state=sd).split(X, y):
            m = RandomForestClassifier(n_estimators=200, random_state=sd, n_jobs=-1,
                                       max_features="sqrt").fit(X[tr], y[tr])
            s.append((m.predict(X[te]) == y[te]).mean()*100)
    return np.array(s)


def dist_stats(X, y):
    """Out-of-fold absolute errors, in metres."""
    k = ~np.isnan(y); X, y = X[k], y[k]
    errs = []
    for sd in SEEDS:
        p = np.full(len(y), np.nan)
        for tr, te in KFold(NFOLD, shuffle=True, random_state=sd).split(X):
            m = RandomForestRegressor(n_estimators=200, random_state=sd, n_jobs=-1,
                                      max_features=0.3, min_samples_leaf=2).fit(X[tr], y[tr])
            p[te] = m.predict(X[te])
        errs.append(np.abs(p - y)*1000)
    return np.concatenate(errs)


def analytic_err(df):
    """Error of the raw two-ended formula, no ML."""
    dc = [c for c in df.columns if c.startswith("d_") and c.endswith("_km")]
    t = pd.to_numeric(df["true_dist_km"], errors="coerce").to_numpy()
    est = np.full(len(df), np.nan)
    for c in dc:
        m = df[c].notna().to_numpy()
        est[m] = pd.to_numeric(df[c], errors="coerce").to_numpy()[m]
    ok = ~np.isnan(est) & ~np.isnan(t)
    return np.abs(est[ok] - t[ok])*1000


def fmt(e):
    return (f"MAE={np.mean(e):7.1f}  med={np.median(e):7.1f}  "
            f"p90={np.percentile(e,90):8.1f}  p99={np.percentile(e,99):9.1f}")


if __name__ == "__main__":
    print("="*94)
    print("Q1. DOES THE TWO-ENDED DISTANCE HELP ZONE ACCURACY?  (zone acc %, 50% dropout)")
    print("="*94)
    print(f"  {'dataset':<12}{'with d_*+resid_*':>19}{'without':>12}{'contribution':>15}")
    for npmu in (4, 6, 8):
        for ndg in (0, 3):
            df = load(npmu, ndg)
            y = df["zone"].to_numpy()
            a = zone_acc(X_of(df, False)[0], y)
            b = zone_acc(X_of(df, True)[0], y)
            d = a.mean() - b.mean()
            se = np.sqrt(a.std()**2 + b.std()**2)/np.sqrt(len(a))
            print(f"  {f'{npmu}PMU {ndg}DG':<12}{a.mean():>18.1f}%{b.mean():>11.1f}%"
                  f"{d:>+12.1f} pts {'SIG' if abs(d) > 2*se else 'ns'}", flush=True)

    print()
    print("="*94)
    print("Q2. DISTANCE ACCURACY (metres)")
    print("="*94)
    for npmu in (4, 6, 8):
        for ndg in (0, 1, 2, 3):
            df = load(npmu, ndg)
            X, _ = X_of(df, False)
            ea = analytic_err(df)
            et = dist_stats(X, pd.to_numeric(df["true_dist_km"], errors="coerce").to_numpy(float))
            ep = dist_stats(X, pd.to_numeric(df["true_path_km"], errors="coerce").to_numpy(float))
            print(f"  {npmu}PMU {ndg}DG")
            print(f"     ANALYTIC two-ended : {fmt(ea)}")
            print(f"     ML trunk distance  : {fmt(et)}")
            print(f"     ML full path       : {fmt(ep)}", flush=True)
