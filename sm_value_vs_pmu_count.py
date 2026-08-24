"""
sm_value_vs_pmu_count.py
========================
THE smart-meter question, on the corrected setup:

  (a) How much do meters help LOCALIZATION as PMU count drops?
  (b) Do they help the zones the PMUs handle WORST?

Swept over 1, 2, 3, 4, 6, 8 PMUs at 3 DG / 50% dropout, against the 16
equal-length connected zones, with meters applied through the TWO-SPECIALIST
GATE (fired events -> model with meters, silent -> model without; the gate is
observable at inference so it is not leakage).

The sparse sets nest inside the 4-PMU set, so this is a clean progressive
ablation rather than a change of placement strategy:
    1 PMU  PMU2                       (no pair -> no two-ended distance)
    2 PMU  PMU2, PMU11
    3 PMU  PMU2, PMU8, PMU11
    4 PMU  + PMU4
    6 PMU  + PMU5, PMU18
    8 PMU  + PMU9, PMU17

1/2/3 PMU are built here from the Fuse2Level 3DG raw; 4/6/8 are read from the
already-built Final/*_eq16 datasets.
"""
import os, csv, json
from collections import defaultdict, deque
import numpy as np
import pandas as pd
import advanced_pmu_fault_simulation as fs
import build_pmu_2_4_8_11_nodg as B
import opendssdirect as dss
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

ROOT = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
FINAL = os.path.join(ROOT, "Final")
SRC = os.path.join(ROOT, "Fuse2Level", "3DG", "Faulty")
FUSECSV = r"C:\EPRI_Ckt7_DER_Project\fuse_sizing_2level.csv"
ZONES = json.load(open(r"C:\EPRI_Ckt7_DER_Project\sm_zones_2level.json"))
PARENT = json.load(open(r"C:\EPRI_Ckt7_DER_Project\sm_zone_parent.json"))
DP, NDG = 50, 3
NZONE, MERGE_BELOW = 20, 0.30
SENT = -999.0; SEEDS = (0, 1); NFOLD = 5
TCC_C = np.array([2, 2.1, 3, 4, 6, 22, 50]); TCC_T = np.array([300, 100, 10.1, 4, 1.4, .1, .02])
DG_FUSES = {"175038", "255473"}
SPARSE = {1: ["PMU2"], 2: ["PMU2", "PMU11"], 3: ["PMU2", "PMU8", "PMU11"]}
META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km","zone_equal","sm_fired"}


def melt(c, r):
    x = np.asarray(c, float)/r; o = np.full(x.shape, np.inf)
    m = np.isfinite(x) & (x >= 2)
    o[m] = np.exp(np.interp(np.log(x[m]), np.log(TCC_C), np.log(TCC_T)))
    return o


def equal_zone_map():
    dss.Basic.Start(0); dss.Command(f'Redirect "{fs.MASTER}"')
    dss.Command("Set VoltageBases=[115,12.47,0.48]"); dss.Command("CalcVoltageBases"); dss.Command("Solve")
    mvs = set(fs.get_3phase_mv_buses()); adj = defaultdict(list)
    i = dss.Lines.First()
    while i > 0:
        nm = dss.Lines.Name().upper()
        b1 = dss.Lines.Bus1().split(".")[0].upper(); b2 = dss.Lines.Bus2().split(".")[0].upper()
        L = dss.Lines.Length()/1000.0
        dss.Circuit.SetActiveElement(f"Line.{nm}")
        if dss.CktElement.Enabled():
            adj[b1].append((b2, nm, L)); adj[b2].append((b1, nm, L))
        i = dss.Lines.Next()
    dss.Meters.First(); e = dss.Meters.MeteredElement(); t = dss.Meters.MeteredTerminal()
    dss.Circuit.SetActiveElement(e); SUB = dss.CktElement.BusNames()[t-1].split(".")[0].upper()
    par = {SUB: None}; pl = {}; order = [SUB]; q = deque([SUB])
    while q:
        x = q.popleft()
        for nb, nm, L in adj[x]:
            if nb not in par:
                par[nb] = x; pl[nb] = (nm, L); order.append(nb); q.append(nb)
    kids = defaultdict(list)
    for b, p in par.items():
        if p is not None: kids[p].append(b)
    mvl = lambda nm, a, b: (a in mvs or b in mvs)
    tot = sum(L for b, (nm, L) in pl.items() if mvl(nm, par[b], b)); tgt = tot/NZONE
    acc = defaultdict(float); zol = {}; z = [0]
    def close(root, zid):
        st = [root]
        while st:
            x = st.pop()
            if x in pl and x not in zol: zol[x] = zid
            for c in kids[x]:
                if c not in zol: st.append(c)
    for b in reversed(order):
        nl = pl.get(b); own = nl[1] if nl and mvl(nl[0], par[b], b) else 0.0
        acc[b] += own
        if acc[b] >= tgt and par[b] is not None:
            z[0] += 1; close(b, z[0]); acc[b] = 0.0
        if par[b] is not None: acc[par[b]] += acc[b]
    z[0] += 1
    for b in order:
        if b in pl and b not in zol: zol[b] = z[0]
    def lens(zm):
        o = defaultdict(float)
        for b, zz in zm.items():
            nm, L = pl[b]
            if mvl(nm, par[b], b): o[zz] += L
        return o
    while True:
        zl = lens(zol); small = [k for k, v in zl.items() if v < MERGE_BELOW]
        if not small: break
        zz = min(small, key=lambda k: zl[k]); mem = [b for b, v in zol.items() if v == zz]
        nb = defaultdict(int)
        for b in mem:
            for cand in [par.get(b)] + kids.get(b, []):
                if cand is not None and zol.get(cand) not in (None, zz): nb[zol[cand]] += 1
        if not nb: break
        into = max(nb, key=nb.get)
        for b in mem: zol[b] = into
    remap = {o: i+1 for i, o in enumerate(sorted(set(zol.values())))}
    zol = {b: remap[v] for b, v in zol.items()}
    return {pl[b][0]: zz for b, zz in zol.items()}


def build_sparse(npmu, lz):
    """Build a 1/2/3-PMU eq16 dataset from the Fuse2Level 3DG raw."""
    B.TARGET = list(dict.fromkeys(SPARSE[npmu] + ["PMU2", "PMU11"]))
    B.PAIRS = []
    raw = pd.read_csv(os.path.join(SRC, "raw", "results.csv"), low_memory=False)
    if "sample_id" in raw.columns: raw = raw.rename(columns={"sample_id": "fault_id"})
    sm_ids = [c[4:] for c in raw.columns if c.startswith("pre_SM")]
    noisy, _ = fs.apply_noise_to_raw(raw, [l for l, _ in fs.PMU_LINES], sm_ids, 10000)
    B.TARGET = SPARSE[npmu]
    feats = B.compute_features(noisy, B.TARGET)

    rat = {r["line"].upper(): float(r["link"]) for r in csv.DictReader(open(FUSECSV))}
    lc = pd.read_csv(os.path.join(SRC, "lateral_currents.csv")).set_index("fault_id") \
           .reindex(raw["fault_id"].values)
    blown = {}
    for ln, r in rat.items():
        if ln in lc.columns:
            lim = min(0.5, 0.16) if ln in DG_FUSES else 0.5
            blown[ln] = melt(pd.to_numeric(lc[ln], errors="coerce").to_numpy(), r) < lim
    def anc(f):
        o, x = [], f
        while x: o.append(x); x = PARENT.get(x)
        return o
    idx = {s: j for j, s in enumerate(sm_ids)}
    dark = np.zeros((len(raw), len(sm_ids)), bool); zcols = {}
    for zz, mem in ZONES.items():
        cols = [idx[s] for s in mem if s in idx]
        if not cols: continue
        zcols[zz] = cols
        if zz == "UNFUSED": continue
        ch = [f for f in anc(zz) if f in blown]
        if ch: dark[np.ix_(np.logical_or.reduce([blown[f] for f in ch]), cols)] = True
    rng = np.random.default_rng(DP*1000+1); rep = rng.random(dark.shape) >= DP/100.0
    cols = {}
    for zz, ii in sorted(zcols.items(), key=lambda x: str(x[0])):
        r_ = rep[:, ii]; d_ = dark[:, ii] & r_
        nr = r_.sum(1).astype(float); nd = d_.sum(1).astype(float)
        cols[f"smz_{zz}_nrep"] = nr; cols[f"smz_{zz}_ndark"] = nd
        with np.errstate(invalid="ignore"):
            cols[f"smz_{zz}_frac"] = np.where(nr > 0, nd/np.maximum(nr, 1), np.nan)
    sm = pd.DataFrame(cols)
    out = pd.concat([raw[["fault_id","fault_type","fault_line","fault_frac","zone",
                          "impedance_type","converged"]].reset_index(drop=True),
                     feats.reset_index(drop=True), sm], axis=1)
    out["zone_equal"] = out["fault_line"].astype(str).str.upper().map(lz)
    nd = [c for c in out.columns if c.startswith("smz_") and c.endswith("_ndark")]
    out["sm_fired"] = ((out[nd].fillna(0).to_numpy() > 0).any(axis=1)).astype(float)
    return out[out["zone_equal"].notna()].reset_index(drop=True)


def clf(sd):
    return RandomForestClassifier(n_estimators=200, random_state=sd, n_jobs=-1, max_features="sqrt")


def vote(P):
    A = np.array(P, dtype=object)
    return np.array([max(set(c), key=list(c).count) for c in zip(*A)], dtype=object)


def evaluate(d):
    y = d["zone_equal"].astype(int).to_numpy()
    fired = d["sm_fired"].to_numpy() > 0.5
    base = [c for c in d.columns if c not in META and not c.startswith("smz_")]
    smc = [c for c in d.columns if c.startswith("smz_")]
    num = lambda c: np.nan_to_num(d[c].apply(pd.to_numeric, errors="coerce").to_numpy(float),
                                  nan=SENT, posinf=SENT, neginf=SENT)
    Xa, Xb = num(base), num(base + smc)
    A, C = [], []
    for sd in SEEDS:
        pa = np.empty(len(y), object); pc = np.empty(len(y), object)
        for tr, te in StratifiedKFold(NFOLD, shuffle=True, random_state=sd).split(Xa, y):
            pa[te] = clf(sd).fit(Xa[tr], y[tr]).predict(Xa[te])
            trf, trs = tr[fired[tr]], tr[~fired[tr]]
            tef, tes = te[fired[te]], te[~fired[te]]
            if len(tef): pc[tef] = clf(sd).fit(Xb[trf], y[trf]).predict(Xb[tef]) if len(trf) > 20 else pa[tef]
            if len(tes): pc[tes] = clf(sd).fit(Xa[trs], y[trs]).predict(Xa[tes]) if len(trs) > 20 else pa[tes]
        A.append(pa); C.append(pc)
    return y, vote(A), vote(C), d["impedance_type"].to_numpy()


if __name__ == "__main__":
    lz = equal_zone_map()
    res = {}
    for n in (1, 2, 3, 4, 6, 8):
        if n in SPARSE:
            d = build_sparse(n, lz)
        else:
            d = pd.read_csv(os.path.join(FINAL, f"{n}PMU", f"{NDG}DG", f"{DP:03d}pct_eq16",
                                         "results.csv"), low_memory=False)
        y, pa, pc, imp = evaluate(d)
        res[n] = (y, pa, pc, imp)
        print(f"  fitted {n} PMU  (n={len(y)})", flush=True)

    print("\n" + "="*78)
    print(f"(a) SMART-METER VALUE vs PMU COUNT   16 equal zones, {NDG} DG, {DP}% dropout")
    print("="*78)
    print(f"  {'PMUs':>5}{'PMU only':>11}{'+ meters (gated)':>19}{'SM gain':>11}"
          f"{'low-Z gain':>13}{'grass gain':>13}")
    print("  " + "-"*70)
    rows = []
    for n in (1, 2, 3, 4, 6, 8):
        y, pa, pc, imp = res[n]
        a = (pa == y).mean()*100; c = (pc == y).mean()*100
        low = np.isin(imp, ("bolted", "arc"))
        lg = (pc[low] == y[low]).mean()*100 - (pa[low] == y[low]).mean()*100
        gg = (pc[~low] == y[~low]).mean()*100 - (pa[~low] == y[~low]).mean()*100
        rows.append((n, a, c, c-a, lg, gg))
        print(f"  {n:>5}{a:>10.1f}%{c:>18.1f}%{c-a:>+11.2f}{lg:>+13.2f}{gg:>+13.2f}")
    npmu = np.array([r[0] for r in rows]); gain = np.array([r[3] for r in rows])
    print(f"\n  corr(PMU count, SM gain) = {np.corrcoef(npmu, gain)[0,1]:+.3f}"
          f"   (negative => meters matter more when PMUs are sparse)")

    print("\n" + "="*78)
    print("(b) DO METERS HELP THE ZONES THE PMUs HANDLE WORST?")
    print("="*78)
    for n in (2, 4, 8):
        y, pa, pc, imp = res[n]
        zz = []
        for z in sorted(set(y)):
            m = y == z
            zz.append((z, int(m.sum()), (pa[m] == z).mean()*100, (pc[m] == z).mean()*100))
        zz.sort(key=lambda t: t[2])
        pmu = np.array([t[2] for t in zz]); g = np.array([t[3]-t[2] for t in zz])
        w = pmu < np.median(pmu)
        print(f"\n  {n} PMU  -- worst 5 zones for the PMUs:")
        print(f"     {'zone':>5}{'n':>6}{'PMU only':>11}{'gated':>10}{'SM gain':>10}")
        for z, cnt, p_, c_ in zz[:5]:
            print(f"     {z:>5}{cnt:>6}{p_:>10.1f}%{c_:>9.1f}%{c_-p_:>+10.1f}")
        print(f"     corr(PMU acc, SM gain) = {np.corrcoef(pmu, g)[0,1]:+.3f}   "
              f"weakest half {g[w].mean():+.2f} pts | strongest half {g[~w].mean():+.2f} pts")
