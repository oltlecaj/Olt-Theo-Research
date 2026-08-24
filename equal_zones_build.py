"""
equal_zones_build.py
====================
Re-segment the feeder into equal-length CONNECTED zones, merge any zone that
falls below the distance estimator's resolution, relabel the 6 PMU / 3 DG /
50% dropout dataset, and compare classification against the current zones.

Why re-segment: the current 19 zones run 43 m to 2571 m (60x spread). Five of
them are shorter than the distance error (median 27 m, MAE 72 m) and score
~0% -- they are physically unresolvable, not badly modelled. The current
scheme also leaves many MV lines with no zone at all.

Method: BFS tree from the substation, then a BOTTOM-UP subtree partition --
accumulate conductor length from the leaves and cut the edge above a node once
its unassigned subtree reaches total/NZONE. Every resulting zone is a single
connected piece (a traversal-order cut is not: it slices across DFS backtrack
points and leaves zones in disconnected fragments).

MERGE_BELOW_KM folds any undersized zone into an adjacent one, so no zone sits
inside the estimator's error bar.

Only the TARGET label changes; every feature is untouched.
"""
import os
from collections import defaultdict, deque
import numpy as np
import pandas as pd
import opendssdirect as dss
import advanced_pmu_fault_simulation as fs
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

SRC = (r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
       r"\Final\6PMU\3DG\050pct\results.csv")
OUT = (r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
       r"\Final\6PMU\3DG\050pct_equalzones")
NZONE = 20
MERGE_BELOW_KM = 0.30          # ~4x the 72 m MAE
META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km","zone_equal"}
SENT = -999.0
SEEDS = (0, 1, 2)
NFOLD = 5


def partition():
    dss.Basic.Start(0)
    dss.Command(f'Redirect "{fs.MASTER}"')
    dss.Command("Set VoltageBases=[115, 12.47, 0.48]")
    dss.Command("CalcVoltageBases"); dss.Command("Solve")
    mvs = set(fs.get_3phase_mv_buses())
    adj = defaultdict(list)
    i = dss.Lines.First()
    while i > 0:
        nm = dss.Lines.Name().upper()
        b1 = dss.Lines.Bus1().split(".")[0].upper(); b2 = dss.Lines.Bus2().split(".")[0].upper()
        L = dss.Lines.Length()/1000.0
        dss.Circuit.SetActiveElement(f"Line.{nm}")
        if dss.CktElement.Enabled():
            adj[b1].append((b2, nm, L)); adj[b2].append((b1, nm, L))
        i = dss.Lines.Next()
    dss.Meters.First(); el = dss.Meters.MeteredElement(); tm = dss.Meters.MeteredTerminal()
    dss.Circuit.SetActiveElement(el)
    SUB = dss.CktElement.BusNames()[tm-1].split(".")[0].upper()

    par = {SUB: None}; parline = {}; order = [SUB]; q = deque([SUB])
    while q:
        x = q.popleft()
        for nb, nm, L in adj[x]:
            if nb not in par:
                par[nb] = x; parline[nb] = (nm, L); order.append(nb); q.append(nb)
    kids = defaultdict(list)
    for b, p in par.items():
        if p is not None:
            kids[p].append(b)

    mvl = lambda nm, a, b: (a in mvs or b in mvs)
    total = sum(L for b, (nm, L) in parline.items() if mvl(nm, par[b], b))
    target = total/NZONE
    acc = defaultdict(float); zol = {}; z = [0]

    def close(root, zid):
        st = [root]
        while st:
            x = st.pop()
            if x in parline and x not in zol:
                zol[x] = zid
            for c in kids[x]:
                if c not in zol:
                    st.append(c)

    for b in reversed(order):
        nl = parline.get(b)
        own = nl[1] if nl and mvl(nl[0], par[b], b) else 0.0
        acc[b] += own
        if acc[b] >= target and par[b] is not None:
            z[0] += 1; close(b, z[0]); acc[b] = 0.0
        if par[b] is not None:
            acc[par[b]] += acc[b]
    z[0] += 1
    for b in order:
        if b in parline and b not in zol:
            zol[b] = z[0]

    def lengths(zmap):
        out = defaultdict(float)
        for b, zz in zmap.items():
            nm, L = parline[b]
            if mvl(nm, par[b], b):
                out[zz] += L
        return out

    zl = lengths(zol)
    print(f"MV total {total:.3f} km, target {target:.3f} km -> {len(zl)} connected zones")
    print(f"  before merge: min {min(zl.values()):.3f}  median "
          f"{np.median(list(zl.values())):.3f}  max {max(zl.values()):.3f} km")

    # ---- merge undersized zones into an adjacent zone ----
    merged = 0
    while True:
        zl = lengths(zol)
        small = [zz for zz, L in zl.items() if L < MERGE_BELOW_KM]
        if not small:
            break
        zz = min(small, key=lambda k: zl[k])
        members = [b for b, v in zol.items() if v == zz]
        nbrs = defaultdict(float)
        for b in members:                      # neighbours across the boundary
            for cand in [par.get(b)] + kids.get(b, []):
                if cand is not None and zol.get(cand) not in (None, zz):
                    nbrs[zol[cand]] += 1
        if not nbrs:
            break
        into = max(nbrs, key=lambda k: (nbrs[k], -zl.get(k, 0)))
        for b in members:
            zol[b] = into
        merged += 1
        print(f"  merged zone {zz} ({zl[zz]:.3f} km) into zone {into}")
    # renumber consecutively
    remap = {old: i+1 for i, old in enumerate(sorted(set(zol.values())))}
    zol = {b: remap[v] for b, v in zol.items()}
    zl = lengths(zol)
    lens = np.array([zl[k] for k in sorted(zl)])
    print(f"  after {merged} merge(s): {len(zl)} zones, min {lens.min():.3f}  "
          f"median {np.median(lens):.3f}  max {lens.max():.3f} km  "
          f"spread {lens.max()/lens.min():.1f}x")
    return {parline[b][0]: zz for b, zz in zol.items()}, zl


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
    lz, zl = partition()
    df = pd.read_csv(SRC, low_memory=False)
    df["zone_equal"] = df["fault_line"].astype(str).str.upper().map(lz)
    miss = int(df["zone_equal"].isna().sum())
    print(f"\nevents mapped: {len(df)-miss} / {len(df)}  (unmapped {miss})")
    d = df[df["zone_equal"].notna()].reset_index(drop=True)
    ye = d["zone_equal"].astype(int).to_numpy(); yo = d["zone"].to_numpy()

    def X_of(sm):
        cols = [c for c in d.columns if c not in META and (sm or not c.startswith("smz_"))]
        return np.nan_to_num(d[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float),
                             nan=SENT, posinf=SENT, neginf=SENT)
    Xn, Xs = X_of(False), X_of(True)

    print(f"\n{'zoning':<26}{'classes':>9}{'majority':>10}{'PMU only':>11}{'PMU+SM':>10}")
    print("-"*68)
    for lbl, y in ((f"CURRENT {len(set(yo))} uneven zones", yo),
                   (f"EQUAL {len(set(ye))} zones", ye)):
        a = (oof(Xn, y) == y).mean()*100
        b = (oof(Xs, y) == y).mean()*100
        base = pd.Series(y).value_counts(normalize=True).max()*100
        print(f"{lbl:<26}{len(set(y)):>9}{base:>9.1f}%{a:>10.1f}%{b:>9.1f}%", flush=True)

    p = oof(Xs, ye)
    print(f"\nper-zone (EQUAL zoning, PMU+SM):")
    print(f"  {'zone':>5}{'km':>8}{'n':>6}{'acc':>9}")
    for zz in sorted(set(ye)):
        m = ye == zz
        print(f"  {zz:>5}{zl.get(zz, float('nan')):>8.3f}{m.sum():>6}"
              f"{(p[m]==zz).mean()*100:>8.1f}%")
    os.makedirs(OUT, exist_ok=True)
    d.to_csv(os.path.join(OUT, "results.csv"), index=False)
    print(f"\nsaved -> {os.path.join(OUT, 'results.csv')}")
