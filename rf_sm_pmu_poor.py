"""
rf_sm_pmu_poor.py
=================
In regions the PMUs cover poorly, do smart meters take over -- or do the PMUs
still dominate even there?

"PMU-poor" is made concrete per event:

    dist_to_nearest_PMU = min over on-trunk PMUs |chain_attach_km - pmu_km|
                          + lateral_run_km

i.e. how far along the trunk the fault's attachment point sits from the
closest PMU, plus how far it then runs out a lateral. Faults deep on a lateral
between two widely spaced PMUs score high; faults sitting on top of a PMU
score ~0.

Events are split into quartiles of that distance, and zone accuracy is
measured WITH and WITHOUT the smart-meter columns inside each quartile. If
meters compensate for missing PMU coverage, their contribution should grow
with the distance. If PMUs dominate everywhere, the gain stays flat.

Out-of-fold predictions so every event is scored by a model that never trained
on it; the same folds are used for both feature sets (paired).
"""
import os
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

# on-trunk PMU positions along the PMU2->PMU11 chain (km), from build_geometry
PMU_KM = {
    4: [0.0, 0.841, 1.907, 2.719],                    # PMU2,4,8,11
    6: [0.0, 0.841, 1.044, 1.907, 2.719],             # +PMU5   (PMU18 off-trunk)
    8: [0.0, 0.841, 1.044, 1.907, 2.385, 2.719],      # +PMU9   (PMU17/18 off-trunk)
}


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


def run(npmu, ndg=3, dpct=50):
    df = pd.read_csv(os.path.join(ROOT, f"{npmu}PMU", f"{ndg}DG", f"{dpct:03d}pct",
                                  "results.csv"), low_memory=False)
    akm = pd.to_numeric(df["chain_attach_km"], errors="coerce").to_numpy()
    lat = pd.to_numeric(df["lateral_run_km"], errors="coerce").to_numpy()
    pk = np.array(PMU_KM[npmu])
    along = np.min(np.abs(akm[:, None] - pk[None, :]), axis=1)
    dist = along + np.nan_to_num(lat, nan=0.0)

    ok = ~np.isnan(dist)
    d = df[ok].reset_index(drop=True)
    dist = dist[ok]
    y = d["zone"].to_numpy()

    def X_of(with_sm):
        cols = [c for c in d.columns if c not in META
                and (with_sm or not c.startswith("smz_"))]
        return np.nan_to_num(d[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float),
                             nan=SENT, posinf=SENT, neginf=SENT)

    p_no = oof(X_of(False), y)
    p_sm = oof(X_of(True), y)

    q = np.percentile(dist, [25, 50, 75])
    bins = np.digitize(dist, q)
    labels = [f"Q1 nearest  (<{q[0]:.2f} km)", f"Q2 ({q[0]:.2f}-{q[1]:.2f} km)",
              f"Q3 ({q[1]:.2f}-{q[2]:.2f} km)", f"Q4 farthest (>{q[2]:.2f} km)"]
    print(f"\n{'='*82}\n{npmu} PMU / {ndg} DG / {dpct}% dropout   "
          f"n={len(y)}   median dist to nearest PMU = {np.median(dist):.2f} km\n{'='*82}")
    print(f"  {'stratum':<26}{'n':>6}{'no SM':>10}{'+ SM':>10}{'SM gain':>10}")
    for b in range(4):
        m = bins == b
        a = (p_no[m] == y[m]).mean()*100
        s = (p_sm[m] == y[m]).mean()*100
        print(f"  {labels[b]:<26}{m.sum():>6}{a:>9.1f}%{s:>9.1f}%{s-a:>+9.1f}")
    a = (p_no == y).mean()*100; s = (p_sm == y).mean()*100
    print(f"  {'OVERALL':<26}{len(y):>6}{a:>9.1f}%{s:>9.1f}%{s-a:>+9.1f}")
    # does the fault even sit behind a fuse whose meters can see it?
    smz = [c for c in d.columns if c.startswith("smz_") and c.endswith("_ndark")]
    if smz:
        fired = (d[smz].fillna(0).to_numpy() > 0).any(axis=1)
        print(f"\n  meters reported an outage in: ", end="")
        for b in range(4):
            m = bins == b
            print(f"{labels[b][:2]} {fired[m].mean()*100:.0f}%   ", end="")
        print()


if __name__ == "__main__":
    for n in (4, 8):
        run(n)
