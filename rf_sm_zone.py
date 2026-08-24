"""
rf_sm_zone.py
=============
SM vs no-SM on the task smart meters should actually be good at: identifying
WHICH part of the feeder the fault is on (zone classification), plus a
"which lateral" view. Companion to rf_smtest.py, which covers distance
regression.

Same discipline as rf_smtest.py: a fresh model per configuration, never
pooled; the two source CSVs hold the same 2000 events and differ only in the
867 SM columns.
"""
import os, json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from rf_smtest import sm_aggregate, SENTINEL, BASE

META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km"}
SEEDS = (0, 1, 2)
NFOLD = 5


def build(df, sm_mode, agg, use_resid=True):
    cols = []
    for c in df.columns:
        if c in META or c.endswith("_outage"):
            continue
        if c.startswith("resid_") and not use_resid:
            continue
        cols.append(c)
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    if sm_mode == "raw":
        smc = [c for c in df.columns if c.endswith("_outage")]
        X = pd.concat([X, df[smc].apply(pd.to_numeric, errors="coerce")], axis=1); cols += smc
    elif sm_mode == "agg":
        X = pd.concat([X, agg], axis=1); cols += list(agg.columns)
    return np.nan_to_num(X.to_numpy(float), nan=SENTINEL, posinf=SENTINEL, neginf=SENTINEL), cols


def run(df, y, sm_mode, tag, agg):
    X, cols = build(df, sm_mode, agg)
    keep = ~pd.isna(y)
    X, yy = X[keep], np.asarray(y)[keep]
    accs, last = [], None
    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=NFOLD, shuffle=True, random_state=seed)
        for tr, te in skf.split(X, yy):
            clf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1,
                                         max_features="sqrt", min_samples_leaf=1)
            clf.fit(X[tr], yy[tr])
            accs.append((clf.predict(X[te]) == yy[te]).mean()*100)
            last = (clf, cols)
    a = np.array(accs)
    print(f"  {tag:24} feats={len(cols):5}  accuracy={a.mean():5.2f} +/- {a.std():4.2f} %", flush=True)
    return dict(tag=tag, acc=a, clf=last[0], cols=last[1])


if __name__ == "__main__":
    nosm = pd.read_csv(os.path.join(BASE, "noSM", "results.csv"), low_memory=False)
    sm50 = pd.read_csv(os.path.join(BASE, "050pct", "results.csv"), low_memory=False)
    assert nosm["fault_id"].equals(sm50["fault_id"])
    agg = sm_aggregate(sm50)

    for target, label in (("zone", "ZONE (19 classes)"), ("fault_line", "FAULTED LINE")):
        y = nosm[target]
        vc = y.value_counts()
        if target == "fault_line":                 # keep classes with enough support
            y = y.where(y.isin(vc[vc >= 15].index))
        n_cls = y.dropna().nunique()
        print(f"=== {label}: {n_cls} classes, n={y.notna().sum()} "
              f"(majority-class baseline = {y.value_counts(normalize=True).max()*100:.1f}%) ===")
        r0 = run(nosm, y, None,  "no SM",          agg)
        r1 = run(sm50, y, "raw", "SM raw 867",     agg)
        r2 = run(sm50, y, "agg", "SM aggregated",  agg)
        for r in (r1, r2):
            d = r["acc"] - r0["acc"]
            sig = "SIGNIFICANT" if abs(d.mean()) > 2*d.std()/np.sqrt(len(d)) else "not significant"
            print(f"     {r['tag']:16} vs no SM: {d.mean():+6.2f} pts  {sig}")
        print()

    imp = pd.Series(r2["clf"].feature_importances_, index=r2["cols"]).sort_values(ascending=False)
    sm_share = imp[[c for c in imp.index if c.startswith(("lat_","sm_"))]].sum()
    print(f"SM share of importance (faulted-line task, aggregated): {sm_share*100:.1f}%")
    print("top 10:")
    for k, v in imp.head(10).items():
        print(f"   {k:28} {v:.4f}")
