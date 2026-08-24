"""
rf_fuse2level.py
================
Does consolidating the meters by SM zone beat 867 raw columns, and does the
2-level fuse scheme beat the 1-level one?

Four encodings, all 8 PMUs / 3 DG / 50% dropout, fresh model per cell:
  no SM            : PMU features only                     (baseline)
  raw 867          : one binary column per meter           (1-level fuses)
  A zone counts    : per SM zone nrep/ndark/frac           (2-level fuses)
  B consolidated   : one outage bit per SM zone            (2-level fuses)

A vs B answers the dilution question: does knowing HOW MANY meters in a group
went dark add anything over the plain fact that the group went dark?
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import StratifiedKFold, KFold

ROOT = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
OLD  = os.path.join(ROOT, "SMtest_8PMU", "3DG", "Faulty")
NEW  = os.path.join(ROOT, "Fuse2Level", "3DG")
META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km"}
SENT = -999.0
SEEDS = (0, 1, 2)
NFOLD = 5


def X_of(df, keep_sm=True):
    cols = [c for c in df.columns if c not in META
            and (keep_sm or not (c.endswith("_outage") or c.startswith("smz_")))]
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


def dist_mae(X, y):
    k = ~np.isnan(y); X, y = X[k], y[k]
    s = []
    for sd in SEEDS[:2]:
        for tr, te in KFold(NFOLD, shuffle=True, random_state=sd).split(X):
            m = RandomForestRegressor(n_estimators=200, random_state=sd, n_jobs=-1,
                                      max_features=0.3, min_samples_leaf=2).fit(X[tr], y[tr])
            s.append(np.abs(m.predict(X[te]) - y[te]).mean()*1000)
    return np.array(s)


if __name__ == "__main__":
    old = pd.read_csv(os.path.join(OLD, "050pct", "results.csv"), low_memory=False)
    A   = pd.read_csv(os.path.join(NEW, "A_zonecounts", "results.csv"), low_memory=False)
    Bc  = pd.read_csv(os.path.join(NEW, "B_consolidated", "results.csv"), low_memory=False)
    assert old["fault_id"].equals(A["fault_id"]) and A["fault_id"].equals(Bc["fault_id"]), "event mismatch"
    print(f"rows: {len(A)}  | same events across all three: True")

    cfg = [
        ("no SM (baseline)", *X_of(A, keep_sm=False)),
        ("raw 867 (1-level)", *X_of(old, keep_sm=True)),
        ("A zone counts (2-lvl)", *X_of(A, keep_sm=True)),
        ("B consolidated (2-lvl)", *X_of(Bc, keep_sm=True)),
    ]
    y_zone = A["zone"].to_numpy()
    y_path = pd.to_numeric(A["true_path_km"], errors="coerce").to_numpy(float)
    y_dist = pd.to_numeric(A["true_dist_km"], errors="coerce").to_numpy(float)

    print("\n=== ZONE ID (19 classes, accuracy %) ===")
    base = None; res = {}
    for tag, X, cols in cfg:
        a = zone_acc(X, y_zone); res[tag] = a
        if base is None: base = a
        d = a.mean() - base.mean()
        se = np.sqrt(a.std()**2 + base.std()**2)/np.sqrt(len(a))
        sig = "" if tag.startswith("no SM") else (f"  {d:+5.2f} pts " + ("SIG" if abs(d) > 2*se else "ns"))
        print(f"  {tag:24} feats={len(cols):5}  {a.mean():6.2f} +/- {a.std():4.2f} %{sig}")

    for name, y in (("distance total (true_path_km)", y_path), ("distance trunk (true_dist_km)", y_dist)):
        print(f"\n=== {name} (MAE m) ===")
        b0 = None
        for tag, X, cols in cfg:
            a = dist_mae(X, y)
            if b0 is None: b0 = a
            d = a.mean() - b0.mean()
            sig = "" if tag.startswith("no SM") else f"  {d:+6.1f} m"
            print(f"  {tag:24} {a.mean():7.1f} +/- {a.std():4.1f} m{sig}")

    # what the consolidated model leans on
    X, cols = X_of(Bc, keep_sm=True)
    m = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1,
                               max_features="sqrt").fit(X, y_zone)
    imp = pd.Series(m.feature_importances_, index=cols).sort_values(ascending=False)
    smshare = imp[[c for c in imp.index if c.startswith("smz_")]].sum()
    print(f"\nSM share of importance (B consolidated): {smshare*100:.1f}%")
    print("top 10 features:")
    for k, v in imp.head(10).items():
        print(f"   {k:28} {v:.4f}")
