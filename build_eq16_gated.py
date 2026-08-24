"""
build_eq16_gated.py
===================
Final sweep on the corrected zone definition:
    4 / 6 / 8 PMU  x  3 DG  x  10% and 50% meter dropout,
    16 equal-length connected zones,
    evaluated with the TWO-SPECIALIST SMART-METER GATE.

Zone definition: bottom-up subtree partition of the MV feeder into equal
conductor lengths, then merge anything under 0.30 km (~4x the 72 m distance
MAE) so no zone sits inside the estimator's resolution. Result: 16 connected
zones, 0.495-1.104 km, covering all 219 MV lines. The stock 19 zones ran
0.043-2.571 km and five of them -- shorter than the error bar -- scored ~0%.

The gate: meters help when a fuse operates (+2.5 to +3.6 pts) and HURT when
none does (-0.5 to -3.3), because 147 constant columns dilute a forest's split
sampling. So route each event by whether any meter reported an outage:
    fired  -> model trained WITH meter features
    silent -> model trained WITHOUT them
The gate is observable at inference (it needs no knowledge of fault location),
so this is not leakage.

Writes Final/{n}PMU/3DG/{dpct}pct_eq16/results.csv (adds `zone_equal`,
`sm_fired`) and prints no-SM / all-SM / gated for every dataset.
"""
import os
from collections import defaultdict, deque
import numpy as np
import pandas as pd
import opendssdirect as dss
import advanced_pmu_fault_simulation as fs
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

ROOT = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2\Final"
NZONE, MERGE_BELOW_KM = 20, 0.30
PMUS, DROPS, NDG = (4, 6, 8), (10, 50), 3
META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km","zone_equal","sm_fired"}
SENT = -999.0
SEEDS = (0, 1)
NFOLD = 5


def equal_zone_map():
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

    def lengths(zm):
        o = defaultdict(float)
        for b, zz in zm.items():
            nm, L = parline[b]
            if mvl(nm, par[b], b):
                o[zz] += L
        return o

    while True:
        zl = lengths(zol)
        small = [k for k, v in zl.items() if v < MERGE_BELOW_KM]
        if not small:
            break
        zz = min(small, key=lambda k: zl[k])
        members = [b for b, v in zol.items() if v == zz]
        nb = defaultdict(int)
        for b in members:
            for cand in [par.get(b)] + kids.get(b, []):
                if cand is not None and zol.get(cand) not in (None, zz):
                    nb[zol[cand]] += 1
        if not nb:
            break
        into = max(nb, key=nb.get)
        for b in members:
            zol[b] = into
    remap = {o: i+1 for i, o in enumerate(sorted(set(zol.values())))}
    zol = {b: remap[v] for b, v in zol.items()}
    zl = lengths(zol)
    lens = np.array([zl[k] for k in sorted(zl)])
    print(f"equal zones: {len(zl)}   {lens.min():.3f}-{lens.max():.3f} km "
          f"(spread {lens.max()/lens.min():.1f}x)")
    return {parline[b][0]: zz for b, zz in zol.items()}


def mk(sd):
    return RandomForestClassifier(n_estimators=200, random_state=sd, n_jobs=-1,
                                  max_features="sqrt")


def evaluate(d, y, fired, base_cols, sm_cols):
    num = lambda c: np.nan_to_num(d[c].apply(pd.to_numeric, errors="coerce").to_numpy(float),
                                  nan=SENT, posinf=SENT, neginf=SENT)
    Xa, Xb = num(base_cols), num(base_cols + sm_cols)
    out = {k: [] for k in ("A", "B", "C")}
    for sd in SEEDS:
        pa = np.empty(len(y), object); pb = np.empty(len(y), object); pc = np.empty(len(y), object)
        for tr, te in StratifiedKFold(NFOLD, shuffle=True, random_state=sd).split(Xa, y):
            pa[te] = mk(sd).fit(Xa[tr], y[tr]).predict(Xa[te])
            pb[te] = mk(sd).fit(Xb[tr], y[tr]).predict(Xb[te])
            trf, trs = tr[fired[tr]], tr[~fired[tr]]
            tef, tes = te[fired[te]], te[~fired[te]]
            if len(tef):
                pc[tef] = (mk(sd).fit(Xb[trf], y[trf]).predict(Xb[tef])
                           if len(trf) > 20 else pb[tef])
            if len(tes):
                pc[tes] = (mk(sd).fit(Xa[trs], y[trs]).predict(Xa[tes])
                           if len(trs) > 20 else pa[tes])
        for k, p in (("A", pa), ("B", pb), ("C", pc)):
            out[k].append(p)
    return {k: v[0] if len(v) == 1 else
            np.array([max(set(col), key=list(col).count) for col in zip(*v)], dtype=object)
            for k, v in out.items()}


if __name__ == "__main__":
    lz = equal_zone_map()
    rows = []
    print(f"\n{'dataset':<16}{'fired%':>8}{'no SM':>9}{'all SM':>9}{'GATED':>9}"
          f"{'gate-all':>10}{'lowZ gate':>11}{'grass gate':>12}")
    print("-"*84)
    for npmu in PMUS:
        for dp in DROPS:
            f = os.path.join(ROOT, f"{npmu}PMU", f"{NDG}DG", f"{dp:03d}pct", "results.csv")
            d = pd.read_csv(f, low_memory=False)
            d["zone_equal"] = d["fault_line"].astype(str).str.upper().map(lz)
            d = d[d["zone_equal"].notna()].reset_index(drop=True)
            nd = [c for c in d.columns if c.startswith("smz_") and c.endswith("_ndark")]
            fired = (d[nd].fillna(0).to_numpy() > 0).any(axis=1)
            d["sm_fired"] = fired.astype(float)
            y = d["zone_equal"].astype(int).to_numpy()
            imp = d["impedance_type"].to_numpy()
            low = np.isin(imp, ("bolted", "arc"))
            base_cols = [c for c in d.columns if c not in META and not c.startswith("smz_")]
            sm_cols = [c for c in d.columns if c.startswith("smz_")]
            P = evaluate(d, y, fired, base_cols, sm_cols)
            a, b, c = [(P[k] == y).mean()*100 for k in "ABC"]
            lzg = (P["C"][low] == y[low]).mean()*100
            gzg = (P["C"][~low] == y[~low]).mean()*100
            print(f"{f'{npmu}PMU {dp}% drop':<16}{fired.mean()*100:>7.1f}%{a:>8.1f}%{b:>8.1f}%"
                  f"{c:>8.1f}%{c-b:>+9.2f}{lzg:>10.1f}%{gzg:>11.1f}%", flush=True)
            rows.append(dict(npmu=npmu, dropout=dp, fired_pct=fired.mean()*100,
                             no_sm=a, all_sm=b, gated=c, low_z=lzg, grass=gzg))
            out = os.path.join(ROOT, f"{npmu}PMU", f"{NDG}DG", f"{dp:03d}pct_eq16")
            os.makedirs(out, exist_ok=True)
            d.to_csv(os.path.join(out, "results.csv"), index=False)
    pd.DataFrame(rows).to_csv(r"C:\EPRI_Ckt7_DER_Project\eq16_gated_results.csv", index=False)
    print("-"*84)
    print("saved datasets -> Final/{n}PMU/3DG/{dp}pct_eq16/results.csv")
    print("saved summary  -> eq16_gated_results.csv")
