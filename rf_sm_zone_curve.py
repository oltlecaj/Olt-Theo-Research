"""
rf_sm_zone_curve.py
===================
Do smart meters help ZONE accuracy more when fewer PMUs are deployed?

Sweeps PMU count 1, 2, 3, 4, 6, 8 (the sparse sets nest inside the 4-PMU set,
so this is a progressive ablation) and compares zone-ID accuracy with and
without smart meters (aggregated encoding, 50% dropout).

If meters substitute for missing synchrophasors, the gain should be large at
1-2 PMUs and shrink as PMUs are added. Flat gain means meters add a fixed
small amount regardless of PMU coverage.

Fresh model per cell, never pooled. Within a PMU count the two CSVs hold the
same 2000 events and differ only in the 867 SM columns.
"""
import os, json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

ROOT = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
MAPJSON = os.path.join(ROOT, "Faulty", "lateral_downstream_sm.json")
META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km"}
SENTINEL = -999.0
SEEDS = (0, 1, 2)
NFOLD = 5
PMU_COUNTS = (1, 2, 3, 4, 6, 8)

with open(MAPJSON) as f:
    DOWNSTREAM = json.load(f)


def sm_aggregate(df):
    smc = [c for c in df.columns if c.endswith("_outage")]
    ids = [c[:-len("_outage")] for c in smc]
    M = df[smc].to_numpy(float); pos = {s: j for j, s in enumerate(ids)}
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


def zone_acc(df, agg):
    cols = [c for c in df.columns if c not in META and not c.endswith("_outage")]
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    if agg is not None:
        X = pd.concat([X, agg], axis=1)
    X = np.nan_to_num(X.to_numpy(float), nan=SENTINEL, posinf=SENTINEL, neginf=SENTINEL)
    y = df["zone"].to_numpy()
    sc = []
    for seed in SEEDS:
        for tr, te in StratifiedKFold(NFOLD, shuffle=True, random_state=seed).split(X, y):
            m = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1,
                                       max_features="sqrt").fit(X[tr], y[tr])
            sc.append((m.predict(X[te]) == y[te]).mean()*100)
    return np.array(sc), X.shape[1]


if __name__ == "__main__":
    rows = []
    print(f"zone ID, 19 classes, {NFOLD}-fold x {len(SEEDS)} seeds = {NFOLD*len(SEEDS)} fits per cell\n")
    print(f"  {'PMUs':>5} {'feats(noSM)':>12} {'no SM':>9} {'+ SM':>9} {'SM gain':>9}   sig")
    for n in PMU_COUNTS:
        base = os.path.join(ROOT, f"SMtest_{n}PMU", "3DG", "Faulty")
        nosm = pd.read_csv(os.path.join(base, "noSM", "results.csv"), low_memory=False)
        sm50 = pd.read_csv(os.path.join(base, "050pct", "results.csv"), low_memory=False)
        assert nosm["fault_id"].equals(sm50["fault_id"])
        agg = sm_aggregate(sm50)
        a, nf = zone_acc(nosm, None)
        b, _ = zone_acc(sm50, agg)
        d = b.mean() - a.mean()
        se = np.sqrt(a.std()**2 + b.std()**2)/np.sqrt(len(a))
        sig = "SIG" if abs(d) > 2*se else "ns"
        rows.append(dict(npmu=n, nfeat=nf, nosm=a.mean(), sm=b.mean(), gain=d, sig=sig))
        print(f"  {n:>5} {nf:>12} {a.mean():>8.2f}% {b.mean():>8.2f}% {d:>+8.2f} pts   {sig}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(r"C:\EPRI_Ckt7_DER_Project\rf_sm_zone_curve.csv", index=False)
    print("\n=== does the SM gain shrink as PMUs are added? ===")
    lo = df[df.npmu <= 2]["gain"].mean(); hi = df[df.npmu >= 6]["gain"].mean()
    print(f"  mean gain at 1-2 PMUs : {lo:+.2f} pts")
    print(f"  mean gain at 6-8 PMUs : {hi:+.2f} pts")
    r = np.corrcoef(df.npmu, df.gain)[0, 1]
    print(f"  corr(PMU count, SM gain) = {r:+.3f}")
    print(f"  -> {'YES, meters matter more when PMUs are sparse' if lo - hi > 1.0 and r < -0.5 else 'NO clear substitution effect'}")
    print("\n  PMU count effect for reference (no meters): "
          f"{df.iloc[0]['nosm']:.1f}% @1PMU -> {df.iloc[-1]['nosm']:.1f}% @8PMU "
          f"({df.iloc[-1]['nosm']-df.iloc[0]['nosm']:+.1f} pts)")
    print("  saved rf_sm_zone_curve.csv")
