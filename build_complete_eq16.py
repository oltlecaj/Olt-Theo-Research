"""
build_complete_eq16.py
======================
COMPLETE dataset matrix on the corrected setup:

    PMU deployment : 1, 2, 3, 4, 6, 8
    DG penetration : 0, 1, 2, 3   (0 / 1.6 / 3.2 / 4.8 MW ~ 0 / 30 / 61 / 91%)
    SM dropout     : 10, 20, 50, 80, 100 %
    -> 120 datasets

Corrected setup:
  * 16 equal-length CONNECTED fault zones (0.495-1.104 km, spread 2.2x),
    covering all 219 MV lines. The stock 19 zones ran 0.043-2.571 km and five
    of them were shorter than the 72 m distance error -> unresolvable.
  * 48 fuses, two levels (20 laterals + 28 sub-laterals), uniform 2.5x sizing.
  * TCC time-based fuse operation (melt time < 0.5 s clearing; 0.16 s on
    DG-path fuses per IEEE 1547). The old "I > 2x rating" rule ignored time
    and produced ~74% phantom operations.
  * Smart meters grouped into 49 SM zones (fuse protection groups), plus an
    `sm_fired` flag so the two-specialist gate can be applied downstream.

Both zone labels are kept: `zone` (original 19) and `zone_equal` (new 16), so
either target can be used. 1/2/3 PMU have no PMU pair and therefore no
two-ended distance columns.

Layout: PMU_dataset_v2/Final_eq16/{n}PMU/{d}DG/{dp:03d}pct/results.csv
"""
import os, csv, json
from collections import defaultdict, deque
import numpy as np
import pandas as pd
import opendssdirect as dss
import advanced_pmu_fault_simulation as fs
import build_pmu_2_4_8_11_nodg as B
from add_path_distance import topology, make_lateral_run

ROOT = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
SRCROOT = os.path.join(ROOT, "Fuse2Level")
OUT = os.path.join(ROOT, "Final_eq16")
FUSECSV = r"C:\EPRI_Ckt7_DER_Project\fuse_sizing_2level.csv"
ZONES = json.load(open(r"C:\EPRI_Ckt7_DER_Project\sm_zones_2level.json"))
PARENT = json.load(open(r"C:\EPRI_Ckt7_DER_Project\sm_zone_parent.json"))
RATINGS = {r["line"].upper(): float(r["link"]) for r in csv.DictReader(open(FUSECSV))}

PMU_SETS = {
    1: (["PMU2"], []),
    2: (["PMU2", "PMU11"], [("PMU2", "PMU11")]),
    3: (["PMU2", "PMU8", "PMU11"], [("PMU2", "PMU8"), ("PMU8", "PMU11")]),
    4: (["PMU2", "PMU4", "PMU8", "PMU11"],
        [("PMU2", "PMU4"), ("PMU4", "PMU8"), ("PMU8", "PMU11")]),
    6: (["PMU2", "PMU4", "PMU5", "PMU8", "PMU11", "PMU18"],
        [("PMU2", "PMU4"), ("PMU4", "PMU5"), ("PMU5", "PMU8"), ("PMU8", "PMU11")]),
    8: (["PMU2", "PMU4", "PMU5", "PMU8", "PMU9", "PMU11", "PMU17", "PMU18"],
        [("PMU2", "PMU4"), ("PMU4", "PMU5"), ("PMU5", "PMU8"),
         ("PMU8", "PMU9"), ("PMU9", "PMU11")]),
}
DGS, DROPS = (0, 1, 2, 3), (10, 20, 50, 80, 100)
NZONE, MERGE_BELOW = 20, 0.30
NOISE_SEED = 10000
TCC_C = np.array([2, 2.1, 3, 4, 6, 22, 50])
TCC_T = np.array([300, 100, 10.1, 4, 1.4, 0.1, 0.02])
T_CLEAR, T_1547 = 0.5, 0.16
DG_FUSES = {"175038", "255473"}
CANON = ["fault_id", "fault_type", "fault_line", "fault_frac", "zone", "impedance_type",
         "r_ground", "r_phase", "load_L1", "cap_CP_NR_613", "cap_CP_85W_900",
         "chain_attach_km", "fault_on_chain", "converged"]


def melt(cur, rating):
    c = np.asarray(cur, float)/rating
    o = np.full(c.shape, np.inf)
    m = np.isfinite(c) & (c >= TCC_C[0])
    o[m] = np.exp(np.interp(np.log(c[m]), np.log(TCC_C), np.log(TCC_T)))
    return o


def ancestors(f):
    o, x = [], f
    while x:
        o.append(x); x = PARENT.get(x)
    return o


def equal_zone_map():
    dss.Basic.Start(0); dss.Command(f'Redirect "{fs.MASTER}"')
    dss.Command("Set VoltageBases=[115,12.47,0.48]")
    dss.Command("CalcVoltageBases"); dss.Command("Solve")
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
    dss.Circuit.SetActiveElement(e)
    SUB = dss.CktElement.BusNames()[t-1].split(".")[0].upper()
    par = {SUB: None}; pl = {}; order = [SUB]; q = deque([SUB])
    while q:
        x = q.popleft()
        for nb, nm, L in adj[x]:
            if nb not in par:
                par[nb] = x; pl[nb] = (nm, L); order.append(nb); q.append(nb)
    kids = defaultdict(list)
    for b, p in par.items():
        if p is not None:
            kids[p].append(b)
    mvl = lambda nm, a, b: (a in mvs or b in mvs)
    tot = sum(L for b, (nm, L) in pl.items() if mvl(nm, par[b], b))
    tgt = tot/NZONE
    acc = defaultdict(float); zol = {}; z = [0]

    def close(root, zid):
        st = [root]
        while st:
            x = st.pop()
            if x in pl and x not in zol:
                zol[x] = zid
            for c in kids[x]:
                if c not in zol:
                    st.append(c)

    for b in reversed(order):
        nl = pl.get(b)
        own = nl[1] if nl and mvl(nl[0], par[b], b) else 0.0
        acc[b] += own
        if acc[b] >= tgt and par[b] is not None:
            z[0] += 1; close(b, z[0]); acc[b] = 0.0
        if par[b] is not None:
            acc[par[b]] += acc[b]
    z[0] += 1
    for b in order:
        if b in pl and b not in zol:
            zol[b] = z[0]

    def lens(zm):
        o = defaultdict(float)
        for b, zz in zm.items():
            nm, L = pl[b]
            if mvl(nm, par[b], b):
                o[zz] += L
        return o

    while True:
        zl = lens(zol)
        small = [k for k, v in zl.items() if v < MERGE_BELOW]
        if not small:
            break
        zz = min(small, key=lambda k: zl[k])
        mem = [b for b, v in zol.items() if v == zz]
        nb = defaultdict(int)
        for b in mem:
            for cand in [par.get(b)] + kids.get(b, []):
                if cand is not None and zol.get(cand) not in (None, zz):
                    nb[zol[cand]] += 1
        if not nb:
            break
        into = max(nb, key=nb.get)
        for b in mem:
            zol[b] = into
    remap = {o: i+1 for i, o in enumerate(sorted(set(zol.values())))}
    zol = {b: remap[v] for b, v in zol.items()}
    zl = lens(zol); la = np.array([zl[k] for k in sorted(zl)])
    print(f"equal zones: {len(zl)}  {la.min():.3f}-{la.max():.3f} km "
          f"(spread {la.max()/la.min():.1f}x)", flush=True)
    return {pl[b][0]: zz for b, zz in zol.items()}


def prep(npmu, ndg, geom, RUN_FN, lz):
    labels, pairs = PMU_SETS[npmu]
    B.TARGET, B.PAIRS = labels, pairs
    PATHS, KM_AT, _, BUS1 = geom
    src = os.path.join(SRCROOT, f"{ndg}DG", "Faulty")
    raw = pd.read_csv(os.path.join(src, "raw", "results.csv"), low_memory=False)
    if "sample_id" in raw.columns:
        raw = raw.rename(columns={"sample_id": "fault_id"})
    for c in CANON:
        if c not in raw.columns:
            raw[c] = np.nan
    sm_ids = [c[4:] for c in raw.columns if c.startswith("pre_SM")]
    noisy, _ = fs.apply_noise_to_raw(raw, [l for l, _ in fs.PMU_LINES], sm_ids, NOISE_SEED)
    feats = B.compute_features(noisy, labels)

    dist = pd.DataFrame(index=raw.index); resid = pd.DataFrame(index=raw.index)
    truth = np.full(len(raw), np.nan)
    if pairs:
        BOUNDS = {(a, b): (KM_AT[BUS1[a]], KM_AT[BUS1[b]]) for a, b in pairs}
        dist = pd.DataFrame(np.nan, index=raw.index,
                            columns=[f"d_{a}_{b}_km" for a, b in pairs])
        resid = pd.DataFrame(np.nan, index=raw.index,
                             columns=[f"resid_{a}_{b}_km" for a, b in pairs])
        akm = pd.to_numeric(raw["chain_attach_km"], errors="coerce").to_numpy()
        for pi, (a, b) in enumerate(pairs):
            lo, hi = BOUNDS[(a, b)]
            sel = (~np.isnan(akm)) & ((akm >= lo) if pi == 0 else (akm > lo)) & (akm <= hi)
            if not sel.any():
                continue
            km, R, X = B.cum_profile(PATHS[(a, b)]); Zt = R[-1] + 1j*X[-1]
            sub = noisy.loc[sel]
            Va, Ia = B.seq1(sub, a, "V"), B.seq1(sub, a, "I")
            Vb, Ib = B.seq1(sub, b, "V"), B.seq1(sub, b, "I")
            den = Ia + Ib; bad = np.abs(den) < 1e-6
            Za = np.where(bad, np.nan, (Va - Vb + Zt*Ib)/np.where(bad, 1.0, den))
            dist.loc[sel, f"d_{a}_{b}_km"] = B.x_to_km(np.imag(Za), km, X)
            z_avg = Zt/km[-1] if km[-1] > 0 else np.nan
            resid.loc[sel, f"resid_{a}_{b}_km"] = np.imag(Za/z_avg)
            truth[sel] = akm[sel] - lo
    fl = raw["fault_line"].values
    ff = pd.to_numeric(raw["fault_frac"], errors="coerce").values
    latv = np.array([RUN_FN(l, f) for l, f in zip(fl, ff)])
    lat = np.where(np.isnan(truth), np.nan, latv)

    lc = pd.read_csv(os.path.join(src, "lateral_currents.csv")).set_index("fault_id") \
           .reindex(raw["fault_id"].values)
    blown = {}
    for ln, r in RATINGS.items():
        if ln in lc.columns:
            lim = min(T_CLEAR, T_1547) if ln in DG_FUSES else T_CLEAR
            blown[ln] = melt(pd.to_numeric(lc[ln], errors="coerce").to_numpy(), r) < lim
        else:
            blown[ln] = np.zeros(len(raw), bool)
    idx = {s: j for j, s in enumerate(sm_ids)}
    dark = np.zeros((len(raw), len(sm_ids)), bool); zcols = {}
    for zz, mem in ZONES.items():
        cols = [idx[s] for s in mem if s in idx]
        if not cols:
            continue
        zcols[zz] = cols
        if zz == "UNFUSED":
            continue
        ch = [f for f in ancestors(zz) if f in blown]
        if ch:
            dark[np.ix_(np.logical_or.reduce([blown[f] for f in ch]), cols)] = True

    bad = ~raw["converged"].astype(bool).values
    feats.iloc[bad, :] = np.nan
    if len(dist.columns):
        dist.iloc[bad, :] = np.nan; resid.iloc[bad, :] = np.nan
    truth[bad] = np.nan; lat[bad] = np.nan
    meta = raw[CANON].reset_index(drop=True)
    meta["zone_equal"] = meta["fault_line"].astype(str).str.upper().map(lz)
    return dict(meta=meta, feats=feats.reset_index(drop=True),
                dist=dist.reset_index(drop=True), resid=resid.reset_index(drop=True),
                truth=truth, lat=lat, dark=dark, zcols=zcols, bad=bad)


def write(p, npmu, ndg, dp):
    rng = np.random.default_rng(dp*1000 + 1)
    rep = rng.random(p["dark"].shape) >= dp/100.0
    cols = {}
    for zz, ii in sorted(p["zcols"].items(), key=lambda x: str(x[0])):
        r = rep[:, ii]; d = p["dark"][:, ii] & r
        nr = r.sum(1).astype(float); nd = d.sum(1).astype(float)
        cols[f"smz_{zz}_nrep"] = nr
        cols[f"smz_{zz}_ndark"] = nd
        with np.errstate(invalid="ignore"):
            cols[f"smz_{zz}_frac"] = np.where(nr > 0, nd/np.maximum(nr, 1), np.nan)
    sm = pd.DataFrame(cols); sm.iloc[p["bad"], :] = np.nan
    lab = pd.DataFrame({"true_dist_km": p["truth"], "lateral_run_km": p["lat"],
                        "true_path_km": p["truth"] + p["lat"]})
    parts = [p["meta"], p["feats"]]
    if len(p["dist"].columns):
        parts += [p["dist"], p["resid"]]
    parts += [lab, sm]
    full = pd.concat([x.reset_index(drop=True) for x in parts], axis=1)
    ndk = [c for c in full.columns if c.startswith("smz_") and c.endswith("_ndark")]
    full["sm_fired"] = ((full[ndk].fillna(0).to_numpy() > 0).any(axis=1)).astype(float)
    full = full[full["zone_equal"].notna()].reset_index(drop=True)
    o = os.path.join(OUT, f"{npmu}PMU", f"{ndg}DG", f"{dp:03d}pct")
    os.makedirs(o, exist_ok=True)
    full.to_csv(os.path.join(o, "results.csv"), index=False)
    return len(full), len(full.columns)


if __name__ == "__main__":
    lz = equal_zone_map()
    B.TARGET = sorted({p for l, _ in PMU_SETS.values() for p in l}, key=lambda s: int(s[3:]))
    B.PAIRS = sorted({pr for _, prs in PMU_SETS.values() for pr in prs})
    geom = B.build_geometry()
    _m, _p, _k, _c = topology()
    RUN_FN = make_lateral_run(_m, _p, _k, _c)
    n_files = 0
    for npmu in (1, 2, 3, 4, 6, 8):
        for ndg in DGS:
            p = prep(npmu, ndg, geom, RUN_FN, lz)
            for dp in DROPS:
                rows, ncol = write(p, npmu, ndg, dp)
                n_files += 1
            print(f"  {npmu}PMU {ndg}DG: {rows} rows x {ncol} cols  x {len(DROPS)} dropouts",
                  flush=True)
    print(f"\nDONE - {n_files} datasets -> {OUT}")
