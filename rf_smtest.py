"""
rf_smtest.py
============
Random-Forest test of the SMtest_8PMU pair (8 PMUs, 3 DG).

Question: how much do the smart meters actually buy, and does the new
Im(d) residual feature help?

Method notes (why this is not a single train/test split):
  * 5-fold CV repeated over 3 seeds = 15 fits per configuration, so every
    sample is tested and we get a mean +/- std. A single 373-row test split
    cannot resolve a ~10% MAE difference from noise.
  * SEPARATE MODEL PER CONFIGURATION. Nothing is pooled: each fit sees one
    dataframe. The two source CSVs hold the SAME 2000 events and differ only
    in the 867 SM columns, so no configuration gets more DATA than another --
    only different COLUMNS.
  * SM encodings tested two ways:
      raw : all 867 binary meter columns (1=dark, 0=powered, NaN=dropout)
      agg : physically-meaningful summary -- per-lateral dark fraction (one
            feature per fused lateral) + global counts. 867 sparse binary
            columns is a poor encoding for a tree; the information the meters
            actually carry is WHICH LATERAL went dark.

Leakage guard: all meta columns dropped (fault_line / fault_frac / zone /
chain_attach_km are ground truth, not measurements).
"""
import os, json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

BASE = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2\SMtest_8PMU\3DG\Faulty"
MAPJSON = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2\Faulty\lateral_downstream_sm.json"
META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km"}
SENTINEL = -999.0
SEEDS = (0, 1, 2)
NFOLD = 5

with open(MAPJSON) as f:
    DOWNSTREAM = json.load(f)


def sm_aggregate(df):
    """867 raw meter columns -> per-lateral dark fraction + global counts."""
    smc = [c for c in df.columns if c.endswith("_outage")]
    if not smc:
        return pd.DataFrame(index=df.index)
    ids = [c[:-len("_outage")] for c in smc]
    M = df[smc].to_numpy(float)
    pos = {s: j for j, s in enumerate(ids)}
    out = {}
    for ln, members in DOWNSTREAM.items():
        cols = [pos[s] for s in members if s in pos]
        if not cols:
            continue
        sub = M[:, cols]
        rep = ~np.isnan(sub)                      # meters still reporting
        n_rep = rep.sum(1)
        n_dark = np.nansum(np.where(rep, sub, 0.0), 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = np.where(n_rep > 0, n_dark / np.maximum(n_rep, 1), SENTINEL)
        out[f"lat_{ln}_darkfrac"] = frac
        out[f"lat_{ln}_ndark"] = n_dark
    rep_all = ~np.isnan(M)
    out["sm_n_reporting"] = rep_all.sum(1)
    out["sm_n_dark"] = np.nansum(np.where(rep_all, M, 0.0), 1)
    out["sm_frac_dark"] = out["sm_n_dark"] / np.maximum(out["sm_n_reporting"], 1)
    return pd.DataFrame(out, index=df.index)


def build_X(df, target, use_resid, sm_mode, agg_cache):
    y_all = pd.to_numeric(df[target], errors="coerce")
    keep = y_all.notna().to_numpy()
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
        X = pd.concat([X, df[smc].apply(pd.to_numeric, errors="coerce")], axis=1)
        cols = cols + smc
    elif sm_mode == "agg":
        A = agg_cache
        X = pd.concat([X, A], axis=1)
        cols = cols + list(A.columns)
    Xv = np.nan_to_num(X.to_numpy(float), nan=SENTINEL, posinf=SENTINEL, neginf=SENTINEL)
    return Xv[keep], y_all[keep].to_numpy(float), cols


def evaluate(df, target, use_resid, sm_mode, tag, agg_cache, max_features=0.3):
    X, y, cols = build_X(df, target, use_resid, sm_mode, agg_cache)
    maes, meds, r2s = [], [], []
    last = None
    for seed in SEEDS:
        kf = KFold(n_splits=NFOLD, shuffle=True, random_state=seed)
        for tr, te in kf.split(X):
            # fresh model every fit; sees only this dataframe's rows
            rf = RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1,
                                       max_features=max_features, min_samples_leaf=2)
            rf.fit(X[tr], y[tr])
            p = rf.predict(X[te]); e = np.abs(p - y[te])
            maes.append(e.mean()*1000); meds.append(np.median(e)*1000)
            r2s.append(1 - np.sum((p-y[te])**2)/np.sum((y[te]-y[te].mean())**2))
            last = (rf, cols)
    mae, med = np.array(maes), np.array(meds)
    print(f"  {tag:26} feats={len(cols):5}  MAE={mae.mean():7.1f} +/- {mae.std():5.1f} m   "
          f"median={med.mean():6.1f} m   R2={np.mean(r2s):6.3f}", flush=True)
    return dict(tag=tag, mae=mae, med=med, rf=last[0], cols=last[1], n=len(y))


if __name__ == "__main__":
    nosm = pd.read_csv(os.path.join(BASE, "noSM", "results.csv"), low_memory=False)
    sm50 = pd.read_csv(os.path.join(BASE, "050pct", "results.csv"), low_memory=False)
    assert nosm["fault_id"].equals(sm50["fault_id"]), "event sets differ!"
    AGG = sm_aggregate(sm50)
    print(f"rows: noSM={len(nosm)}  050pct={len(sm50)}  | same events: True")
    print(f"SM aggregate features built: {AGG.shape[1]}  "
          f"({NFOLD}-fold CV x {len(SEEDS)} seeds = {NFOLD*len(SEEDS)} fits per config)\n")

    store = {}
    for target in ("true_dist_km", "true_path_km"):
        print(f"=== TARGET: {target} ===")
        rs = {}
        rs["base"] = evaluate(nosm, target, False, None,  "no SM,  no resid", AGG)
        rs["res"]  = evaluate(nosm, target, True,  None,  "no SM,  + resid",  AGG)
        rs["raw"]  = evaluate(sm50, target, False, "raw", "SM raw 867 cols",  AGG)
        rs["agg"]  = evaluate(sm50, target, False, "agg", "SM aggregated",    AGG)
        rs["both"] = evaluate(sm50, target, True,  "agg", "SM agg + resid",   AGG)
        store[target] = rs
        b = rs["base"]["mae"]
        print(f"  -- vs baseline (paired over {len(b)} folds) --")
        for k in ("res", "raw", "agg", "both"):
            d = rs[k]["mae"] - b
            sig = "significant" if abs(d.mean()) > 2*d.std()/np.sqrt(len(d)) else "not significant"
            print(f"     {rs[k]['tag']:22} {d.mean():+7.1f} m  ({d.mean()/b.mean()*100:+5.1f}%)  {sig}")
        print()

    best = store["true_path_km"]["both"]
    imp = pd.Series(best["rf"].feature_importances_, index=best["cols"]).sort_values(ascending=False)
    print("=== top 12 features (true_path_km, SM agg + resid) ===")
    for k, v in imp.head(12).items():
        print(f"   {k:28} {v:.4f}")
    grp = {"PMU feats":0.0, "d_* distance est":0.0, "resid_*":0.0, "SM (aggregated)":0.0}
    for k, v in imp.items():
        if k.startswith("lat_") or k.startswith("sm_"): grp["SM (aggregated)"] += v
        elif k.startswith("resid_"): grp["resid_*"] += v
        elif k.startswith("d_"): grp["d_* distance est"] += v
        else: grp["PMU feats"] += v
    print("\n=== importance by group ===")
    for k, v in sorted(grp.items(), key=lambda x: -x[1]):
        print(f"   {k:20} {v*100:5.1f}%")
