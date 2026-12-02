"""
rf_sat_compare.py
=================
Baseline vs CT-saturation on 8 PMU / 3 DG / 50% dropout.

Identical model, seeds and folds on both datasets. The row that matters is the
ANALYTIC two-ended formula vs the learned regressor: saturation is a systematic
bias, so the learner should be able to absorb it and the closed-form should not.
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import StratifiedKFold, KFold

R = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
BASE = os.path.join(R, "Final data set", "8PMU", "3DG", "050pct", "results.csv")
SAT = os.path.join(R, "Final_data_set_SAT", "8PMU", "3DG", "050pct", "results.csv")
META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km","zone_equal","sm_fired"}
SENT, SEEDS, NFOLD = -999.0, (0, 1), 5


def load(f):
    d = pd.read_csv(f, low_memory=False)
    base = [c for c in d.columns if c not in META and not c.startswith("smz_")]
    sm = [c for c in d.columns if c.startswith("smz_")]
    num = lambda cs: np.nan_to_num(
        d[cs].apply(pd.to_numeric, errors="coerce").to_numpy(float),
        nan=SENT, posinf=SENT, neginf=SENT)
    return d, num(base), num(base + sm), d["sm_fired"].to_numpy() > 0.5


def vote(P):
    return np.array([max(set(c), key=list(c).count) for c in zip(*P)], dtype=object)


def zone_acc(Xa, Xb, y, fired):
    A = []
    for sd in SEEDS:
        pa = np.empty(len(y), object); pc = np.empty(len(y), object)
        c = lambda: RandomForestClassifier(n_estimators=200, random_state=sd,
                                           n_jobs=-1, max_features="sqrt")
        for tr, te in StratifiedKFold(NFOLD, shuffle=True, random_state=sd).split(Xa, y):
            pa[te] = c().fit(Xa[tr], y[tr]).predict(Xa[te])
            trf, trs = tr[fired[tr]], tr[~fired[tr]]
            tef, tes = te[fired[te]], te[~fired[te]]
            if len(tef):
                pc[tef] = (c().fit(Xb[trf], y[trf]).predict(Xb[tef])
                           if len(trf) > 20 else pa[tef])
            if len(tes):
                pc[tes] = (c().fit(Xa[trs], y[trs]).predict(Xa[tes])
                           if len(trs) > 20 else pa[tes])
        A.append(pc)
    return (vote(A) == y).mean() * 100


def type_acc(X, y):
    A = []
    for sd in SEEDS:
        p = np.empty(len(y), object)
        for tr, te in StratifiedKFold(NFOLD, shuffle=True, random_state=sd).split(X, y):
            p[te] = RandomForestClassifier(n_estimators=200, random_state=sd, n_jobs=-1,
                                           max_features="sqrt").fit(X[tr], y[tr]).predict(X[te])
        A.append(p)
    return (vote(A) == y).mean() * 100


def dist_err(X, y):
    k = ~np.isnan(y)
    Xk, yk = X[k], y[k]
    acc = np.zeros(len(yk))
    for sd in SEEDS:
        p = np.full(len(yk), np.nan)
        for tr, te in KFold(NFOLD, shuffle=True, random_state=sd).split(Xk):
            p[te] = RandomForestRegressor(n_estimators=200, random_state=sd, n_jobs=-1,
                                          max_features=0.3,
                                          min_samples_leaf=2).fit(Xk[tr], yk[tr]).predict(Xk[te])
        acc += np.abs(p - yk)
    return (acc / len(SEEDS)) * 1000.0, k


def analytic_err(d, y):
    dc = [c for c in d.columns if c.startswith("d_") and c.endswith("_km")]
    est = d[dc].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    with np.errstate(invalid="ignore"):
        e = np.nanmean(est, axis=1)
    k = (~np.isnan(y)) & (~np.isnan(e))
    return np.abs(e[k] - y[k]) * 1000.0, k


res = {}
for tag, f in (("baseline", BASE), ("saturated", SAT)):
    d, Xa, Xb, fired = load(f)
    y = d["true_dist_km"].to_numpy(float)
    de, _ = dist_err(Xa, y)
    ae, _ = analytic_err(d, y)
    res[tag] = dict(
        zone=zone_acc(Xa, Xb, d["zone_equal"].astype(str).to_numpy(), fired),
        ftype=type_acc(Xa, d["fault_type"].astype(str).to_numpy()),
        ml_mae=de.mean(), ml_med=np.median(de),
        an_mae=ae.mean(), an_med=np.median(ae), n_an=len(ae))
    print(f"  {tag} done", flush=True)

b, s = res["baseline"], res["saturated"]
print("\n" + "=" * 66)
print("8 PMU / 3 DG / 50% dropout      baseline    saturated      change")
print("=" * 66)
rows = [("zone accuracy (%)", "zone", "%", 1),
        ("fault-type accuracy (%)", "ftype", "%", 1),
        ("ML distance MAE (m)", "ml_mae", "m", 1),
        ("ML distance median (m)", "ml_med", "m", 1),
        ("ANALYTIC formula MAE (m)", "an_mae", "m", 1),
        ("ANALYTIC formula median (m)", "an_med", "m", 1)]
for lab, k, u, dp in rows:
    ch = s[k] - b[k]
    print(f"{lab:<30}{b[k]:>10.{dp}f}{s[k]:>13.{dp}f}{ch:>+12.{dp}f}")
print("=" * 66)
print(f"analytic evaluated on {b['n_an']} events with a valid two-ended estimate")
print(f"\nML advantage over analytic (MAE):")
print(f"  baseline : {b['an_mae']/b['ml_mae']:.2f}x")
print(f"  saturated: {s['an_mae']/s['ml_mae']:.2f}x")
