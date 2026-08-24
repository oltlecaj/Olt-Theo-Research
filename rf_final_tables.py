"""
rf_final_tables.py
==================
The two requested accuracy tables on the FINAL datasets:

  1. ZONE classification accuracy   -- per dataset (PMU count x DG) x fault type
  2. FAULT-TYPE classification acc. -- per dataset (PMU count x DG) x fault type

"Dataset" = {4,6,8} PMUs x {0,1,2,3} DG, at a fixed meter dropout (default 50%).
Out-of-fold predictions (majority vote over seeds) so every event is scored by
a model that never trained on it. A fresh model per dataset -- nothing pooled.

Note the two distinct "zone" ideas:
  fault zone -> `zone` column, 19 trunk sections   : TARGET of table 1
  SM zone    -> `smz_*` feature columns             : never a target
"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

ROOT = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2\Final"
META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km"}
SENT = -999.0
SEEDS = (0, 1, 2)
NFOLD = 5
DPCT = int(sys.argv[1]) if len(sys.argv) > 1 else 50
ORDER = ["SLG_A","SLG_B","SLG_C","LL_AB","LL_BC","LL_CA","LLG_ABG","LLG_ACG","LLG_BCG","3PH"]


def oof(X, y):
    votes = []
    for sd in SEEDS:
        p = np.empty(len(y), dtype=object)
        for tr, te in StratifiedKFold(NFOLD, shuffle=True, random_state=sd).split(X, y):
            m = RandomForestClassifier(n_estimators=200, random_state=sd, n_jobs=-1,
                                       max_features="sqrt").fit(X[tr], y[tr])
            p[te] = m.predict(X[te])
        votes.append(p)
    V = np.array(votes, dtype=object)
    out = np.empty(len(y), dtype=object)
    for i in range(len(y)):
        v, c = np.unique(V[:, i], return_counts=True)
        out[i] = v[np.argmax(c)]
    return out


results = {}
for npmu in (4, 6, 8):
    for ndg in (0, 1, 2, 3):
        f = os.path.join(ROOT, f"{npmu}PMU", f"{ndg}DG", f"{DPCT:03d}pct", "results.csv")
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f, low_memory=False)
        cols = [c for c in df.columns if c not in META]
        X = np.nan_to_num(df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float),
                          nan=SENT, posinf=SENT, neginf=SENT)
        zone = df["zone"].to_numpy(); ft = df["fault_type"].to_numpy()
        results[(npmu, ndg)] = dict(zone=zone, ft=ft, pz=oof(X, zone), pf=oof(X, ft),
                                    nf=len(cols))
        print(f"  fitted {npmu}PMU {ndg}DG  ({len(cols)} features)", flush=True)

keys = sorted(results)
types = [t for t in ORDER if t in set(results[keys[0]]["ft"])] if keys else []

print("\n" + "=" * 100)
print(f"1. ZONE CLASSIFICATION accuracy (%)  --  meter dropout {DPCT}%")
print("=" * 100)
hdr = f"  {'dataset':<12}" + "".join(f"{t:>9}" for t in types) + f"{'OVERALL':>10}"
print(hdr); print("  " + "-" * (len(hdr) - 2))
for npmu in (4, 6, 8):
    for ndg in (0, 1, 2, 3):
        r = results.get((npmu, ndg))
        if not r:
            continue
        row = f"  {f'{npmu}PMU {ndg}DG':<12}"
        for t in types:
            m = r["ft"] == t
            row += f"{(r['pz'][m]==r['zone'][m]).mean()*100:>9.1f}"
        row += f"{(r['pz']==r['zone']).mean()*100:>10.1f}"
        print(row)

print("\n" + "=" * 100)
print(f"2. FAULT-TYPE CLASSIFICATION accuracy (%, per-class recall)  --  dropout {DPCT}%")
print("=" * 100)
print(hdr); print("  " + "-" * (len(hdr) - 2))
for npmu in (4, 6, 8):
    for ndg in (0, 1, 2, 3):
        r = results.get((npmu, ndg))
        if not r:
            continue
        row = f"  {f'{npmu}PMU {ndg}DG':<12}"
        for t in types:
            m = r["ft"] == t
            row += f"{(r['pf'][m]==t).mean()*100:>9.1f}"
        row += f"{(r['pf']==r['ft']).mean()*100:>10.1f}"
        print(row)

rows = []
for (npmu, ndg), r in results.items():
    for t in types:
        m = r["ft"] == t
        rows.append(dict(npmu=npmu, ndg=ndg, dropout=DPCT, fault_type=t, n=int(m.sum()),
                         zone_acc=(r['pz'][m]==r['zone'][m]).mean()*100,
                         ftype_recall=(r['pf'][m]==t).mean()*100))
out = rf"C:\EPRI_Ckt7_DER_Project\final_accuracy_{DPCT:03d}pct.csv"
pd.DataFrame(rows).to_csv(out, index=False)
print(f"\nsaved {out}")
