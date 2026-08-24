"""
zone_by_zone_sm.py
==================
Do smart meters rescue the ZONES the PMUs are worst at?

Per fault zone, side by side:
    PMU-only accuracy      (no smz_* columns)
    PMU + SM accuracy
    the SM gain
sorted worst-PMU-first, so it is immediately visible whether the meters lift
the weak zones or only pad the already-strong ones.

Also reported per zone, to explain WHY: how often a fault in that zone
actually operates a fuse, and how many meters sit behind the fuse(s) that
would go dark.

Finally correlates PMU-only accuracy against SM gain. Strongly negative =>
meters compensate where PMUs are weak. Near zero => meters help everywhere
alike, i.e. they are not a targeted fix for PMU blind spots.
"""
import os, csv
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

ROOT = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
SRC = os.path.join(ROOT, "Fuse2Level", "3DG", "Faulty")
FUSECSV = r"C:\EPRI_Ckt7_DER_Project\fuse_sizing_2level.csv"
META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km"}
SENT = -999.0
SEEDS = (0, 1, 2)
NFOLD = 5
TCC_C = np.array([2, 2.1, 3, 4, 6, 22, 50])
TCC_T = np.array([300, 100, 10.1, 4, 1.4, 0.1, 0.02])
DG_FUSES = {"175038", "255473"}


def melt(cur, rating):
    c = np.asarray(cur, float)/rating
    o = np.full(c.shape, np.inf)
    m = np.isfinite(c) & (c >= TCC_C[0])
    o[m] = np.exp(np.interp(np.log(c[m]), np.log(TCC_C), np.log(TCC_T)))
    return o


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


def run(npmu):
    df = pd.read_csv(os.path.join(ROOT, "Final", f"{npmu}PMU", "3DG", "050pct",
                                  "results.csv"), low_memory=False)
    y = df["zone"].to_numpy()

    def X_of(with_sm):
        cols = [c for c in df.columns if c not in META
                and (with_sm or not c.startswith("smz_"))]
        return np.nan_to_num(df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float),
                             nan=SENT, posinf=SENT, neginf=SENT)

    p_no = oof(X_of(False), y)
    p_sm = oof(X_of(True), y)

    # did a fuse operate, and how many meters went dark?
    lc = pd.read_csv(os.path.join(SRC, "lateral_currents.csv")) \
           .set_index("fault_id").reindex(df["fault_id"].values)
    rat = {r["line"].upper(): float(r["link"]) for r in csv.DictReader(open(FUSECSV))}
    anyblow = np.zeros(len(df), bool)
    for ln, r in rat.items():
        if ln in lc.columns:
            lim = min(0.5, 0.16) if ln in DG_FUSES else 0.5
            anyblow |= melt(pd.to_numeric(lc[ln], errors="coerce").to_numpy(), r) < lim
    ndark_cols = [c for c in df.columns if c.startswith("smz_") and c.endswith("_ndark")]
    ndark = df[ndark_cols].fillna(0).to_numpy().sum(axis=1) if ndark_cols else np.zeros(len(df))

    rows = []
    for z in sorted(set(y)):
        m = y == z
        rows.append(dict(zone=z, n=int(m.sum()),
                         pmu=(p_no[m] == z).mean()*100,
                         both=(p_sm[m] == z).mean()*100,
                         fired=anyblow[m].mean()*100,
                         dark=float(np.median(ndark[m & anyblow])) if (m & anyblow).sum() else 0.0))
    for r in rows:
        r["gain"] = r["both"] - r["pmu"]
    rows.sort(key=lambda r: r["pmu"])

    print(f"\n{'='*88}")
    print(f"{npmu} PMU / 3 DG / 50% dropout   overall: PMU-only "
          f"{(p_no==y).mean()*100:.1f}%  ->  +SM {(p_sm==y).mean()*100:.1f}%")
    print(f"{'='*88}")
    print(f"  {'zone':>5}{'n':>6}{'PMU only':>11}{'PMU+SM':>10}{'SM gain':>10}"
          f"{'fuse fires':>12}{'median dark':>13}")
    print(f"  {'-'*5:>5}{'-'*6:>6}{'-'*11:>11}{'-'*10:>10}{'-'*10:>10}{'-'*12:>12}{'-'*13:>13}")
    for r in rows:
        print(f"  {r['zone']:>5}{r['n']:>6}{r['pmu']:>10.1f}%{r['both']:>9.1f}%"
              f"{r['gain']:>+9.1f}{r['fired']:>11.0f}%{r['dark']:>13.0f}")

    pmu = np.array([r["pmu"] for r in rows]); gain = np.array([r["gain"] for r in rows])
    n = np.array([r["n"] for r in rows]); fired = np.array([r["fired"] for r in rows])
    print(f"\n  corr(PMU-only accuracy, SM gain) = {np.corrcoef(pmu, gain)[0,1]:+.3f}")
    print(f"     (strongly negative => meters rescue the weak zones)")
    print(f"  corr(fuse fire rate,   SM gain) = {np.corrcoef(fired, gain)[0,1]:+.3f}")
    w = pmu < np.median(pmu)
    print(f"\n  weakest half of zones (PMU-only < {np.median(pmu):.1f}%): "
          f"mean SM gain {np.average(gain[w], weights=n[w]):+.2f} pts")
    print(f"  strongest half                             : "
          f"mean SM gain {np.average(gain[~w], weights=n[~w]):+.2f} pts")


if __name__ == "__main__":
    for npmu in (8, 4):
        run(npmu)
