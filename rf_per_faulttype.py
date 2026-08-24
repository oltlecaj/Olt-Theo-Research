"""
rf_per_faulttype.py
===================
Accuracy broken down by fault type, on the 2-level-fuse / TCC-fuse-model
dataset (8 PMUs, 3 DG, 50% meter dropout, IEEE-1547 DG trip).

  1. ZONE classification (19 classes)  -- accuracy within each fault type
  2. FAULT-TYPE classification (10)    -- per-class recall + precision

Both run with and without the consolidated smart-meter zones so the meter
contribution is visible per fault type. Out-of-fold predictions: every event
is predicted exactly once by a model that never saw it.
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

BASE = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2\Fuse2Level\3DG\B_consolidated\results.csv"
META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km"}
SENT = -999.0
SEEDS = (0, 1, 2)
NFOLD = 5


def build(df, use_sm):
    cols = [c for c in df.columns if c not in META and (use_sm or not c.startswith("smz_"))]
    X = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    return np.nan_to_num(X, nan=SENT, posinf=SENT, neginf=SENT)


def oof(X, y):
    """Out-of-fold predictions, majority-voted across seeds."""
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
        vals, cnt = np.unique(V[:, i], return_counts=True)
        out[i] = vals[np.argmax(cnt)]
    return out


if __name__ == "__main__":
    df = pd.read_csv(BASE, low_memory=False)
    ft = df["fault_type"].to_numpy()
    zone = df["zone"].to_numpy()
    Xn, Xs = build(df, False), build(df, True)
    print(f"rows={len(df)}   fault types={len(set(ft))}   zones={len(set(zone))}")
    print(f"features: no-SM={Xn.shape[1]}  with-SM={Xs.shape[1]}\n")

    pz_n, pz_s = oof(Xn, zone), oof(Xs, zone)
    pf_n, pf_s = oof(Xn, ft), oof(Xs, ft)

    order = ["SLG_A","SLG_B","SLG_C","LL_AB","LL_BC","LL_CA",
             "LLG_ABG","LLG_ACG","LLG_BCG","3PH"]
    order = [t for t in order if t in set(ft)] + sorted(set(ft) - set(order))

    print("=" * 74)
    print("1. ZONE CLASSIFICATION accuracy, per fault type")
    print("=" * 74)
    print(f"  {'fault type':<12}{'n':>6}{'no SM':>10}{'+ SM':>10}{'SM gain':>10}")
    for t in order:
        m = ft == t
        a = (pz_n[m] == zone[m]).mean()*100
        b = (pz_s[m] == zone[m]).mean()*100
        print(f"  {t:<12}{m.sum():>6}{a:>9.1f}%{b:>9.1f}%{b-a:>+9.1f}")
    print(f"  {'OVERALL':<12}{len(ft):>6}"
          f"{(pz_n==zone).mean()*100:>9.1f}%{(pz_s==zone).mean()*100:>9.1f}%"
          f"{((pz_s==zone).mean()-(pz_n==zone).mean())*100:>+9.1f}")

    print()
    print("=" * 74)
    print("2. FAULT-TYPE CLASSIFICATION, per fault type (recall / precision)")
    print("=" * 74)
    print(f"  {'fault type':<12}{'n':>6}{'recall noSM':>13}{'recall +SM':>12}"
          f"{'prec +SM':>10}")
    for t in order:
        m = ft == t
        rn = (pf_n[m] == t).mean()*100
        rs = (pf_s[m] == t).mean()*100
        pred = pf_s == t
        pr = (ft[pred] == t).mean()*100 if pred.sum() else float("nan")
        print(f"  {t:<12}{m.sum():>6}{rn:>12.1f}%{rs:>11.1f}%{pr:>9.1f}%")
    print(f"  {'OVERALL':<12}{len(ft):>6}{(pf_n==ft).mean()*100:>12.1f}%"
          f"{(pf_s==ft).mean()*100:>11.1f}%")

    # grouped view: does it at least get the FAMILY right?
    def fam(a):
        return np.array(["SLG" if str(x).startswith("SLG") else
                         "LL" if str(x).startswith("LL_") else
                         "LLG" if str(x).startswith("LLG") else "3PH" for x in a])
    print(f"\n  fault FAMILY accuracy (SLG/LL/LLG/3PH): "
          f"no SM {(fam(pf_n)==fam(ft)).mean()*100:.1f}%   "
          f"+SM {(fam(pf_s)==fam(ft)).mean()*100:.1f}%")
