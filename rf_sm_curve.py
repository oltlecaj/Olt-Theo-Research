"""
rf_sm_curve.py
==============
How much do smart meters buy, as a function of PMU density?

Sweeps PMU count (4, 6, 8) x task (2 distance regressions + 2
classifications) x SM config (none vs 50% dropout, aggregated encoding).

Hypothesis under test: with few PMUs the feeder is poorly observed, so meters
should contribute more; as PMU count rises the synchrophasors already carry
the localization information and the meters become redundant. If true, meters
can partly SUBSTITUTE for PMUs you cannot afford.

Discipline: a fresh model per cell, never pooled. Within a PMU count the two
CSVs hold the same 2000 events and differ only in the 867 SM columns, so a
difference is the meters' contribution alone. The raw-867 encoding is dropped
here -- rf_smtest.py already showed it is strictly worse than aggregating.
"""
import os, json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import KFold, StratifiedKFold

ROOT = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
MAPJSON = os.path.join(ROOT, "Faulty", "lateral_downstream_sm.json")
META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km"}
SENTINEL = -999.0
SEEDS = (0, 1)
NFOLD = 5
PMU_COUNTS = (4, 6, 8)

with open(MAPJSON) as f:
    DOWNSTREAM = json.load(f)


def sm_aggregate(df):
    """867 raw meter columns -> per-lateral dark fraction + global counts."""
    smc = [c for c in df.columns if c.endswith("_outage")]
    ids = [c[:-len("_outage")] for c in smc]
    M = df[smc].to_numpy(float)
    pos = {s: j for j, s in enumerate(ids)}
    out = {}
    for ln, members in DOWNSTREAM.items():
        cols = [pos[s] for s in members if s in pos]
        if not cols:
            continue
        sub = M[:, cols]; rep = ~np.isnan(sub)
        n_rep = rep.sum(1); n_dark = np.nansum(np.where(rep, sub, 0.0), 1)
        out[f"lat_{ln}_darkfrac"] = np.where(n_rep > 0, n_dark/np.maximum(n_rep, 1), SENTINEL)
        out[f"lat_{ln}_ndark"] = n_dark
    rep_all = ~np.isnan(M)
    out["sm_n_reporting"] = rep_all.sum(1)
    out["sm_n_dark"] = np.nansum(np.where(rep_all, M, 0.0), 1)
    out["sm_frac_dark"] = out["sm_n_dark"]/np.maximum(out["sm_n_reporting"], 1)
    return pd.DataFrame(out, index=df.index)


def features(df, agg):
    cols = [c for c in df.columns if c not in META and not c.endswith("_outage")]
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    if agg is not None:
        X = pd.concat([X, agg], axis=1); cols = cols + list(agg.columns)
    return np.nan_to_num(X.to_numpy(float), nan=SENTINEL, posinf=SENTINEL, neginf=SENTINEL), cols


def regress(df, agg, target):
    X, _ = features(df, agg)
    y = pd.to_numeric(df[target], errors="coerce").to_numpy(float)
    k = ~np.isnan(y); X, y = X[k], y[k]
    sc = []
    for seed in SEEDS:
        for tr, te in KFold(NFOLD, shuffle=True, random_state=seed).split(X):
            m = RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1,
                                      max_features=0.3, min_samples_leaf=2).fit(X[tr], y[tr])
            sc.append(np.abs(m.predict(X[te]) - y[te]).mean()*1000)
    return np.array(sc)


def classify(df, agg, target, min_support=15):
    X, _ = features(df, agg)
    y = df[target]
    vc = y.value_counts()
    y = y.where(y.isin(vc[vc >= min_support].index))
    k = y.notna().to_numpy(); X, yy = X[k], y[k].to_numpy()
    sc = []
    for seed in SEEDS:
        for tr, te in StratifiedKFold(NFOLD, shuffle=True, random_state=seed).split(X, yy):
            m = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1,
                                       max_features="sqrt").fit(X[tr], yy[tr])
            sc.append((m.predict(X[te]) == yy[te]).mean()*100)
    return np.array(sc)


if __name__ == "__main__":
    rows = []
    for n in PMU_COUNTS:
        base = os.path.join(ROOT, f"SMtest_{n}PMU", "3DG", "Faulty")
        nosm = pd.read_csv(os.path.join(base, "noSM", "results.csv"), low_memory=False)
        sm50 = pd.read_csv(os.path.join(base, "050pct", "results.csv"), low_memory=False)
        assert nosm["fault_id"].equals(sm50["fault_id"])
        agg = sm_aggregate(sm50)
        print(f"\n########  {n} PMUs  ########", flush=True)
        for task, fn, unit, better in (
                ("distance trunk  (MAE m)", lambda d, a: regress(d, a, "true_dist_km"), "m", "lower"),
                ("distance total  (MAE m)", lambda d, a: regress(d, a, "true_path_km"), "m", "lower"),
                ("zone ID         (acc %)", lambda d, a: classify(d, a, "zone"), "%", "higher"),
                ("faulted line    (acc %)", lambda d, a: classify(d, a, "fault_line"), "%", "higher")):
            a = fn(nosm, None)          # no meters
            b = fn(sm50, agg)           # meters, aggregated, 50% dropout
            d = b.mean() - a.mean()
            gain = -d if better == "lower" else d
            se = np.sqrt(a.std()**2 + b.std()**2)/np.sqrt(len(a))
            sig = "SIG " if abs(d) > 2*se else "ns  "
            rows.append(dict(npmu=n, task=task, nosm=a.mean(), sm=b.mean(), gain=gain, sig=sig.strip()))
            print(f"  {task:26} noSM={a.mean():7.2f}{unit}  SM={b.mean():7.2f}{unit}  "
                  f"gain={gain:+6.2f}{unit}  {sig}", flush=True)

    print("\n\n=========  SM GAIN vs PMU COUNT  (positive = meters help)  =========")
    df = pd.DataFrame(rows)
    for task in df["task"].unique():
        s = df[df["task"] == task]
        cells = "   ".join(f"{n}PMU: {g:+6.2f}{'*' if sg=='SIG' else ' '}"
                           for n, g, sg in zip(s["npmu"], s["gain"], s["sig"]))
        print(f"  {task:26} {cells}")
    print("\n  (* = significant vs fold noise)")
    df.to_csv(r"C:\EPRI_Ckt7_DER_Project\rf_sm_curve_results.csv", index=False)
    print("  saved rf_sm_curve_results.csv")
