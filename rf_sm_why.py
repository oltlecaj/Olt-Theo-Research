"""
rf_sm_why.py
============
Diagnose WHY smart meters add only ~1.4 zone-accuracy points at 8 PMUs.

Candidate explanations, each measured rather than assumed:
  H1  Meters are SILENT on most events. A meter only carries information when
      a fuse blows; if nothing blows, every meter reports "powered" and the
      SM block is a constant. -> measure the fraction of events with >=1 dark
      meter, and the SM gain split by that.
  H2  Coverage: many faults are upstream of every fuse, so no meter can ever
      see them.
  H3  Granularity: a blown fuse identifies a LATERAL, but zones are trunk
      sections. If one fuse pattern spans several zones the meters cannot
      resolve zone even when they do fire.
  H4  Redundancy: at 8 PMUs the synchrophasors already know what the meters
      would tell us. -> SM-only model vs PMU-only model.
"""
import os, json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from rf_sm_zone_curve import sm_aggregate, META, SENTINEL

ROOT = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
SEEDS = (0, 1, 2)
NFOLD = 5


def matrix(df, agg, mode):
    cols = [c for c in df.columns if c not in META and not c.endswith("_outage")]
    pmu = df[cols].apply(pd.to_numeric, errors="coerce")
    if mode == "pmu":
        X = pmu
    elif mode == "sm":
        X = agg
    else:
        X = pd.concat([pmu, agg], axis=1)
    return np.nan_to_num(X.to_numpy(float), nan=SENTINEL, posinf=SENTINEL, neginf=SENTINEL)


def cv_pred(X, y):
    """Out-of-fold predictions so every event gets a prediction exactly once."""
    out = np.empty(len(y), dtype=object)
    for seed in SEEDS[:1]:
        for tr, te in StratifiedKFold(NFOLD, shuffle=True, random_state=seed).split(X, y):
            m = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1,
                                       max_features="sqrt").fit(X[tr], y[tr])
            out[te] = m.predict(X[te])
    return out


def acc(X, y):
    s = []
    for seed in SEEDS:
        for tr, te in StratifiedKFold(NFOLD, shuffle=True, random_state=seed).split(X, y):
            m = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1,
                                       max_features="sqrt").fit(X[tr], y[tr])
            s.append((m.predict(X[te]) == y[te]).mean()*100)
    return np.mean(s)


if __name__ == "__main__":
    N = 8
    base = os.path.join(ROOT, f"SMtest_{N}PMU", "3DG", "Faulty")
    nosm = pd.read_csv(os.path.join(base, "noSM", "results.csv"), low_memory=False)
    sm50 = pd.read_csv(os.path.join(base, "050pct", "results.csv"), low_memory=False)
    agg = sm_aggregate(sm50)
    y = nosm["zone"].to_numpy()

    smc = [c for c in sm50.columns if c.endswith("_outage")]
    M = sm50[smc].to_numpy(float)
    n_dark = np.nansum(np.where(~np.isnan(M), M, 0.0), 1)
    fired = n_dark > 0

    print("=== H1/H2: are the meters even saying anything? ===")
    print(f"  events with >=1 dark meter : {fired.sum():4d} / {len(fired)}  ({fired.mean()*100:.1f}%)")
    print(f"  events where ALL meters report 'powered' (SM block carries no signal): "
          f"{(~fired).sum()} ({(~fired).mean()*100:.1f}%)")
    print(f"  median dark meters when it fires: {np.median(n_dark[fired]):.0f} "
          f"(of ~{int(np.nanmax((~np.isnan(M)).sum(1)))} reporting)")

    print("\n=== H3: when meters DO fire, do they pin the zone? ===")
    sig = pd.Series([tuple(np.where(~np.isnan(M[i]) & (M[i] > 0))[0][:40]) for i in range(len(M))])
    fz = pd.DataFrame({"sig": sig[fired].astype(str), "zone": y[fired]})
    g = fz.groupby("sig")["zone"].agg(["nunique", "count"])
    multi = g[g["nunique"] > 1]
    print(f"  distinct dark-meter patterns: {len(g)}")
    print(f"  patterns mapping to >1 zone : {len(multi)}  "
          f"covering {multi['count'].sum()} events ({multi['count'].sum()/fired.sum()*100:.1f}% of fired)")
    print(f"  mean zones per pattern      : {g['nunique'].mean():.2f}")

    print("\n=== H4: what does each block know on its own? (zone acc) ===")
    a_pmu = acc(matrix(nosm, agg, "pmu"), y)
    a_sm  = acc(matrix(nosm, agg, "sm"), y)
    a_both= acc(matrix(sm50, agg, "both"), y)
    print(f"  PMU only : {a_pmu:5.2f}%")
    print(f"  SM  only : {a_sm:5.2f}%   (majority-class baseline = "
          f"{pd.Series(y).value_counts(normalize=True).max()*100:.1f}%)")
    print(f"  both     : {a_both:5.2f}%   -> meters add {a_both-a_pmu:+.2f} pts on top of PMUs")

    print("\n=== the decisive split: SM gain on fired vs silent events ===")
    p_pmu = cv_pred(matrix(nosm, agg, "pmu"), y)
    p_both = cv_pred(matrix(sm50, agg, "both"), y)
    for name, mask in (("meters fired ", fired), ("meters silent", ~fired)):
        if mask.sum() == 0:
            continue
        ap = (p_pmu[mask] == y[mask]).mean()*100
        ab = (p_both[mask] == y[mask]).mean()*100
        print(f"  {name} (n={mask.sum():4d}, {mask.mean()*100:4.1f}%): "
              f"PMU only {ap:5.2f}%  ->  +SM {ab:5.2f}%   gain {ab-ap:+5.2f} pts")
    print("\n  (a large gain confined to 'fired' events, diluted by the silent majority,")
    print("   is the signature of H1 -- meters are informative but rarely speak.)")
