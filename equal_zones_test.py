"""
equal_zones_test.py
===================
The existing 19 fault zones are wildly uneven -- zone 7 is 43 m, zone 5 is
2571 m (60x). Zones shorter than the distance estimator's error (median 27 m,
MAE 72 m) are physically unresolvable, and five of them score ~0%.

This re-segments the MV feeder into 20 zones of roughly EQUAL conductor length
and re-runs zone classification on the identical feature set (6 PMU / 3 DG /
50% dropout). Only the target label changes; no feature is touched.

Segmentation: depth-first walk of the MV tree from the substation,
accumulating conductor length and closing a zone every total/20 km. DFS keeps
each zone contiguous rather than scattering same-radius branches together.

Fair-comparison note: with equal zones the majority class shrinks a lot (zone
5 currently holds 25% of all faults), so the naive baseline drops too. Both
baselines are reported.
"""
import os
from collections import defaultdict, deque
import numpy as np
import pandas as pd
import opendssdirect as dss
import advanced_pmu_fault_simulation as fs
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

RESULTS = (r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
           r"\Final\6PMU\3DG\050pct\results.csv")
OUT = (r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
       r"\Final\6PMU\3DG\050pct_equalzones")
NZONE = 20
META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km","zone_equal"}
SENT = -999.0
SEEDS = (0, 1, 2)
NFOLD = 5


def build_equal_zones():
    dss.Basic.Start(0)
    dss.Command(f'Redirect "{fs.MASTER}"')
    dss.Command("Set VoltageBases=[115, 12.47, 0.48]")
    dss.Command("CalcVoltageBases"); dss.Command("Solve")
    mvs = set(fs.get_3phase_mv_buses())

    adj = defaultdict(list); LEN = {}
    i = dss.Lines.First()
    while i > 0:
        nm = dss.Lines.Name().upper()
        b1 = dss.Lines.Bus1().split(".")[0].upper(); b2 = dss.Lines.Bus2().split(".")[0].upper()
        L = dss.Lines.Length()/1000.0
        dss.Circuit.SetActiveElement(f"Line.{nm}")
        if dss.CktElement.Enabled():
            adj[b1].append((b2, nm, L)); adj[b2].append((b1, nm, L))
            LEN[nm] = L
        i = dss.Lines.Next()

    dss.Meters.First(); el = dss.Meters.MeteredElement(); tm = dss.Meters.MeteredTerminal()
    dss.Circuit.SetActiveElement(el)
    SUB = dss.CktElement.BusNames()[tm-1].split(".")[0].upper()

    # MV-only subgraph reachable from the substation
    seen = {SUB}; order = []
    stack = [SUB]
    parent = {SUB: None}
    while stack:                       # DFS so zones stay contiguous
        x = stack.pop()
        kids = [(nb, nm, L) for nb, nm, L in adj[x] if nb not in seen]
        kids.sort(key=lambda t: -t[2])
        for nb, nm, L in kids:
            seen.add(nb); parent[nb] = (x, nm)
            order.append((nm, x, nb, L))
            stack.append(nb)

    mv_order = [(nm, a, b, L) for nm, a, b, L in order if a in mvs or b in mvs]
    total = sum(L for _, _, _, L in mv_order)
    target = total / NZONE
    line_zone = {}; acc = 0.0; z = 1
    for nm, a, b, L in mv_order:
        line_zone[nm] = z
        acc += L
        if acc >= target and z < NZONE:
            z += 1; acc = 0.0
    print(f"MV conductor total: {total:.3f} km   target per zone: {target:.3f} km")
    zl = defaultdict(float)
    for nm, zz in line_zone.items():
        zl[zz] += LEN.get(nm, 0.0)
    lens = np.array([zl[k] for k in sorted(zl)])
    print(f"equal zones built: {len(zl)}   length min {lens.min():.3f} / "
          f"median {np.median(lens):.3f} / max {lens.max():.3f} km")
    print(f"  (old 19 zones ranged 0.043 to 2.571 km -> 60x spread; "
          f"new spread {lens.max()/max(lens.min(),1e-9):.1f}x)")
    return line_zone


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


if __name__ == "__main__":
    lz = build_equal_zones()
    df = pd.read_csv(RESULTS, low_memory=False)
    fl = df["fault_line"].astype(str).str.upper()
    df["zone_equal"] = fl.map(lz)
    miss = df["zone_equal"].isna().sum()
    print(f"\nevents mapped to an equal zone: {len(df)-miss} / {len(df)}  (unmapped {miss})")
    d = df[df["zone_equal"].notna()].reset_index(drop=True)
    ye = d["zone_equal"].astype(int).to_numpy()
    yo = d["zone"].to_numpy()

    vc_e = pd.Series(ye).value_counts()
    vc_o = pd.Series(yo).value_counts()
    print(f"  OLD zones: {len(vc_o)} classes, largest holds {vc_o.max()/len(yo)*100:.1f}% "
          f"of faults, smallest {vc_o.min()}")
    print(f"  NEW zones: {len(vc_e)} classes, largest holds {vc_e.max()/len(ye)*100:.1f}% "
          f"of faults, smallest {vc_e.min()}")

    def X_of(with_sm):
        cols = [c for c in d.columns if c not in META
                and (with_sm or not c.startswith("smz_"))]
        return np.nan_to_num(d[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float),
                             nan=SENT, posinf=SENT, neginf=SENT)

    Xn, Xs = X_of(False), X_of(True)
    print(f"\n{'target':<22}{'classes':>9}{'majority baseline':>19}{'PMU only':>11}{'PMU+SM':>10}")
    for lbl, y in (("OLD 19 uneven zones", yo), (f"NEW {NZONE} equal zones", ye)):
        a = (oof(Xn, y) == y).mean()*100
        b = (oof(Xs, y) == y).mean()*100
        base = pd.Series(y).value_counts(normalize=True).max()*100
        print(f"{lbl:<22}{len(set(y)):>9}{base:>18.1f}%{a:>10.1f}%{b:>9.1f}%", flush=True)

    os.makedirs(OUT, exist_ok=True)
    d.to_csv(os.path.join(OUT, "results.csv"), index=False)
    print(f"\nsaved -> {os.path.join(OUT, 'results.csv')}  (adds a `zone_equal` column)")
