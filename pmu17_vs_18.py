"""
pmu17_vs_18.py
==============
PMU17 and PMU18 sit 80 m apart, both inside zone 7. Which one earns its place?

Control is the 8-PMU set with BOTH removed:
    base = PMU2, PMU4, PMU5, PMU8, PMU9, PMU11
then measure base+17, base+18, and base+both. That isolates each sensor's
marginal contribution and shows how much the second one adds once the first
is already there.

Scored on zone accuracy, distance MAE, and fault-type accuracy. PMU channels
only - the analytic d_*/resid_* features depend on which pairs exist, so
including them would not compare like with like.
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import StratifiedKFold, KFold
import advanced_pmu_fault_simulation as fs
import build_pmu_2_4_8_11_nodg as B
import build_complete_eq16 as C
from add_path_distance import topology, make_lateral_run

RAW = os.path.join(C.SRCROOT, "3DG", "Faulty", "raw", "results.csv")
ALL = [f"PMU{i}" for i in range(1, 20)]
BASE = ["PMU2", "PMU4", "PMU5", "PMU8", "PMU9", "PMU11"]
SENT, SEEDS = -999.0, (0, 1)


def zacc(X, y):
    o = []
    for sd in SEEDS:
        p = np.empty(len(y), object)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=sd).split(X, y):
            p[te] = RandomForestClassifier(n_estimators=200, random_state=sd, n_jobs=-1,
                                           max_features="sqrt").fit(X[tr], y[tr]).predict(X[te])
        o.append((p == y).mean()*100)
    return float(np.mean(o))


def dmae(X, t):
    k = ~np.isnan(t); Xk, tk = X[k], t[k]; a = np.zeros(len(tk))
    for sd in SEEDS:
        p = np.full(len(tk), np.nan)
        for tr, te in KFold(5, shuffle=True, random_state=sd).split(Xk):
            p[te] = RandomForestRegressor(n_estimators=200, random_state=sd, n_jobs=-1,
                                          max_features=0.3,
                                          min_samples_leaf=2).fit(Xk[tr], tk[tr]).predict(Xk[te])
        a += np.abs(p - tk)
    return float((a/len(SEEDS)).mean()*1000)


if __name__ == "__main__":
    lz = C.equal_zone_map()
    raw = pd.read_csv(RAW, low_memory=False)
    if "sample_id" in raw.columns:
        raw = raw.rename(columns={"sample_id": "fault_id"})
    sm = [c[4:] for c in raw.columns if c.startswith("pre_SM")]
    noisy, _ = fs.apply_noise_to_raw(raw, [l for l, _ in fs.PMU_LINES], sm, C.NOISE_SEED)
    B.TARGET, B.PAIRS = ALL, []
    feats = B.compute_features(noisy, ALL)

    zone = raw["fault_line"].astype(str).str.upper().map(lz)
    ok = zone.notna().to_numpy() & raw["converged"].astype(bool).to_numpy()
    y = zone[ok].astype(str).to_numpy()
    ft = raw.loc[ok, "fault_type"].astype(str).to_numpy()

    _m, _p, _k, _c = topology(); RUN = make_lateral_run(_m, _p, _k, _c)
    fl = raw["fault_line"].values
    ff = pd.to_numeric(raw["fault_frac"], errors="coerce").values
    akm = pd.to_numeric(raw["chain_attach_km"], errors="coerce").to_numpy()
    dist = (akm + np.array([RUN(l, f) for l, f in zip(fl, ff)]))[ok]

    cols = {p: [c for c in feats.columns if c.startswith(p + "_")] for p in ALL}

    def mat(sel):
        cs = [c for p in sel for c in cols[p]]
        return np.nan_to_num(feats.loc[ok, cs].apply(pd.to_numeric, errors="coerce")
                             .to_numpy(float), nan=SENT, posinf=SENT, neginf=SENT)

    print(f"base = {', '.join(BASE)}   ({len(y)} events)\n")
    print(f"{'configuration':<26}{'zone acc':>10}{'dist MAE':>11}{'type acc':>10}")
    print("-"*57)
    res = {}
    for lab, sel in [("base (6 PMU)", BASE),
                     ("base + PMU17", BASE + ["PMU17"]),
                     ("base + PMU18", BASE + ["PMU18"]),
                     ("base + both (8 PMU)", BASE + ["PMU17", "PMU18"])]:
        X = mat(sel)
        r = (zacc(X, y), dmae(X, dist), zacc(X, ft))
        res[lab] = r
        print(f"{lab:<26}{r[0]:>9.1f}%{r[1]:>10.1f}m{r[2]:>9.1f}%", flush=True)

    b = res["base (6 PMU)"]
    print("-"*57)
    print(f"{'marginal value':<26}{'zone':>10}{'distance':>11}{'type':>10}")
    for lab in ("base + PMU17", "base + PMU18"):
        r = res[lab]
        print(f"{'  ' + lab[7:]:<26}{r[0]-b[0]:>+9.1f}{b[1]-r[1]:>+10.1f}m{r[2]-b[2]:>+9.1f}")
    both = res["base + both (8 PMU)"]
    best1 = max(res["base + PMU17"][0], res["base + PMU18"][0])
    print(f"\nsecond sensor adds {both[0]-best1:+.1f} pts of zone accuracy "
          f"once the better of the two is already placed")
