"""
build_topology_comparison.py
============================
Builds the two 7-PMU feature datasets that are compared, from ONE simulation run
per DER level that recorded both deployments (dgsweep_fault_raw.py with
DGSWEEP_EXTRA_PMUS = topology_deployment.csv):

    baseline : PMU2, PMU4, PMU5, PMU8, PMU9, PMU11, PMU17   (8-PMU set minus PMU18)
    topology : T4, T5, T2, T3, T6, T1, T7                    (chain order, sub -> leaf)

Everything except PMU location is the frozen baseline pipeline (build_complete_eq16.py):
same events, same noise model / CT rule, same 31 features per PMU, same analytic
two-ended columns (consecutive chain pairs), same 2-level fuses + TCC, same 49 SM
zones and dropout RNG, same 16 equal-length zones (zone_equal).

Deployment-specific columns (labels, never features):
    chain_attach_km, fault_on_chain  -> recomputed on the deployment's own chain
    true_dist_km, lateral_run_km, true_path_km -> per-section, deployment's chain
Added, deployment-independent label:
    sub_dist_km   conductor distance from the substation meter bus to the fault point

Noise: the baseline is noised with the IDENTICAL call used for the shipped datasets
(19 labels + meters, seed 10000). The T channels are noised by a separate call of the
same function (seed NOISE_SEED_T, declared before any results were seen), so the
baseline RNG stream is untouched.

Checks run before writing anything (abort on failure):
  1. baseline columns of the new raw == the shipped Fuse2Level raw (string-identical)
  2. the shipped pipeline (build_complete_eq16.prep/write) still reproduces the shipped
     Final data set 8PMU/3DG/050pct byte-for-byte
  3. this script's generic prep, run with the 8-PMU spec on the new raw, gives the
     identical frame
  4. generic chain_attach reproduces the simulator's chain_attach_km for the baseline

Out: PMU_dataset_v2/Topology_Comparison/datasets/{dep}/results_{dep}_7PMU_{d}DG_{dp}pct.csv
"""
import os, sys, csv, filecmp, tempfile
sys.path.insert(0, r"C:\EPRI_Ckt7_DER_Project")
from collections import defaultdict, deque
import numpy as np
import pandas as pd
import opendssdirect as dss
import advanced_pmu_fault_simulation as fs
import build_complete_eq16 as E          # imports build_pmu_2_4_8_11_nodg -> patches CT ratings
import build_pmu_2_4_8_11_nodg as B
from add_path_distance import topology as apd_topology, make_lateral_run

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
CMP = os.path.join(ROOT, "Topology_Comparison")
RAWDIR = os.path.join(CMP, "raw")
OUTDIR = os.path.join(CMP, "datasets")
SHIPPED_RAW = os.path.join(ROOT, "Fuse2Level", "{d}DG", "Faulty", "raw", "results.csv")
SHIPPED_LAT = os.path.join(ROOT, "Fuse2Level", "{d}DG", "Faulty", "lateral_currents.csv")
SHIPPED_8PMU_3DG_50 = os.path.join(ROOT, "Final data set", "8PMU", "3DG", "050pct", "results.csv")

NOISE_SEED = E.NOISE_SEED            # 10000, baseline (unchanged)
NOISE_SEED_T = 10100                 # topology channels, separate stream
DGS, DROPS = E.DGS, E.DROPS

TOPO = list(csv.DictReader(open(os.path.join(HERE, "topology_deployment.csv"))))
TOPO.sort(key=lambda r: int(r["chain_pos"]))
T_LABELS = [r["label"] for r in TOPO]                       # T4 T5 T2 T3 T6 T1 T7
fs.CT_RATINGS.update({r["label"]: float(r["ct"]) for r in TOPO})

DEPLOY = {
    "baseline": dict(labels=["PMU2", "PMU4", "PMU5", "PMU8", "PMU9", "PMU11", "PMU17"],
                     pairs=E.PMU_SETS[8][1], chain=("PMU2", "PMU11")),
    "topology": dict(labels=T_LABELS,
                     pairs=[(T_LABELS[j], T_LABELS[j+1]) for j in range(len(T_LABELS)-1)],
                     chain=(T_LABELS[0], T_LABELS[-1])),
}
SPEC8 = dict(labels=E.PMU_SETS[8][0], pairs=E.PMU_SETS[8][1], chain=("PMU2", "PMU11"))


# ------------------------------------------------------------------ geometry
def load_geometry():
    dss.Basic.Start(0); dss.Command(f'Redirect "{fs.MASTER}"')
    dss.Command("Set VoltageBases=[115, 12.47, 0.48]"); dss.Command("CalcVoltageBases")
    dss.Command("Solve")
    meta, adj = {}, defaultdict(list)
    i = dss.Lines.First()
    while i > 0:
        nm = dss.Lines.Name().upper()
        d = dict(L=dss.Lines.Length(), r1=dss.Lines.R1(), x1=dss.Lines.X1(),
                 b1=dss.Lines.Bus1().split(".")[0].upper(), b2=dss.Lines.Bus2().split(".")[0].upper())
        dss.Circuit.SetActiveElement(f"Line.{nm}"); d["en"] = dss.CktElement.Enabled()
        meta[nm] = d
        if d["en"]:
            adj[d["b1"]].append((d["b2"], nm)); adj[d["b2"]].append((d["b1"], nm))
        i = dss.Lines.Next()
    dss.Meters.First(); el = dss.Meters.MeteredElement(); tm = dss.Meters.MeteredTerminal()
    dss.Circuit.SetActiveElement(el); sub = dss.CktElement.BusNames()[tm-1].split(".")[0].upper()
    parent = {sub: None}; subkm = {sub: 0.0}; q = deque([sub])
    while q:
        x = q.popleft()
        for nb, nm in adj[x]:
            if nb not in parent:
                parent[nb] = (x, nm); subkm[nb] = subkm[x] + meta[nm]["L"]/1000.0; q.append(nb)
    return dict(meta=meta, adj=adj, parent=parent, subkm=subkm, sub=sub)


def meas_bus(G, lbl):
    """Bus where the PMU measures: baseline = bus1 (as read_state); T = upstream end."""
    if lbl.startswith("PMU"):
        return G["meta"][dict(fs.PMU_LINES)[lbl].upper()]["b1"]
    r = next(r for r in TOPO if r["label"] == lbl); m = G["meta"][r["mount_line"].upper()]
    up = m["b1"] if r["bus1_is_upstream"] == "True" else m["b2"]
    assert G["parent"][r["bus"].upper()][0] == up, f"{lbl}: measured bus is not upstream"
    return up


def bfs_path(G, a, b):
    prev = {a: None}; qq = deque([a])
    while qq:
        x = qq.popleft()
        if x == b: break
        for nb, nm in G["adj"][x]:
            if nb not in prev: prev[nb] = (x, nm); qq.append(nb)
    segs = []; x = b
    while prev[x] is not None:
        p, nm = prev[x]; segs.append((p, nm, x)); x = p
    return list(reversed(segs))


def upstream_end(G, nm):
    """Same rule as dgsweep_fault_raw.upstream_end."""
    d = G["meta"][nm]; a, b = d["b1"], d["b2"]; par = G["parent"]
    if par.get(b) and par[b][0] == a: return a, b
    if par.get(a) and par[a][0] == b: return b, a
    da = 0; x = a
    while par.get(x): x = par[x][0]; da += 1
    db = 0; x = b
    while par.get(x): x = par[x][0]; db += 1
    return (a, b) if da <= db else (b, a)


def chain_geometry(G, spec):
    """Measurement buses, chain km map, pair impedance profiles, attach fn, lateral-run fn."""
    MB = {l: meas_bus(G, l) for l in spec["labels"]}
    c0, c1 = spec["chain"]
    km_at = {MB[c0]: 0.0}; k = 0.0; info = {}
    for a, nm, b in bfs_path(G, MB[c0], MB[c1]):
        info[nm] = (a, k, G["meta"][nm]["L"]); k += G["meta"][nm]["L"]/1000.0; km_at[b] = k
    paths = {(a, b): [(G["meta"][nm]["L"], G["meta"][nm]["r1"], G["meta"][nm]["x1"])
                      for _, nm, _ in bfs_path(G, MB[a], MB[b])] for a, b in spec["pairs"]}
    pos = {l: km_at.get(MB[l], np.nan) for l in spec["labels"]}

    def attach(nm, frac):
        """Replicates dgsweep_fault_raw.chain_attach on this chain."""
        nm = str(nm).upper(); d = G["meta"][nm]
        if nm in info:
            bus_a, km_a, L = info[nm]
            along = frac if d["b1"] == bus_a else (1.0 - frac)
            return km_a + along*L/1000.0, 1
        up, _ = upstream_end(G, nm); x = up
        while x is not None and x not in km_at:
            pr = G["parent"].get(x); x = pr[0] if pr else None
        return (np.nan, 0) if x is None else (km_at[x], 0)

    am, ap, _, _ = apd_topology()
    run_fn = make_lateral_run(am, ap, km_at, set(info))
    return dict(MB=MB, km_at=km_at, paths=paths, pos=pos, attach=attach, run=run_fn)


def sub_dist(G, nm, frac):
    nm = str(nm).upper(); d = G["meta"][nm]; up, _ = upstream_end(G, nm)
    along = frac if d["b1"] == up else (1.0 - frac)
    return G["subkm"][up] + along*d["L"]/1000.0


# ------------------------------------------------------------------ prep / write
def prep(raw, lc, noisy, spec, CG, lz, akm_override=None):
    """build_complete_eq16.prep with the deployment's labels/pairs/chain injected."""
    labels, pairs = spec["labels"], spec["pairs"]
    feats = B.compute_features(noisy, labels)
    raw = raw.copy()
    if akm_override is not None:
        raw["chain_attach_km"], raw["fault_on_chain"] = akm_override
    dist = pd.DataFrame(index=raw.index); resid = pd.DataFrame(index=raw.index)
    truth = np.full(len(raw), np.nan)
    if pairs:
        BOUNDS = {(a, b): (CG["pos"][a], CG["pos"][b]) for a, b in pairs}
        dist = pd.DataFrame(np.nan, index=raw.index, columns=[f"d_{a}_{b}_km" for a, b in pairs])
        resid = pd.DataFrame(np.nan, index=raw.index, columns=[f"resid_{a}_{b}_km" for a, b in pairs])
        akm = pd.to_numeric(raw["chain_attach_km"], errors="coerce").to_numpy()
        for pi, (a, b) in enumerate(pairs):
            lo, hi = BOUNDS[(a, b)]
            sel = (~np.isnan(akm)) & ((akm >= lo) if pi == 0 else (akm > lo)) & (akm <= hi)
            if not sel.any():
                continue
            km, R, X = B.cum_profile(CG["paths"][(a, b)]); Zt = R[-1] + 1j*X[-1]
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
    latv = np.array([CG["run"](l, f) for l, f in zip(fl, ff)])
    lat = np.where(np.isnan(truth), np.nan, latv)

    lc = lc.set_index("fault_id").reindex(raw["fault_id"].values)
    blown = {}
    for ln, r in E.RATINGS.items():
        if ln in lc.columns:
            lim = min(E.T_CLEAR, E.T_1547) if ln in E.DG_FUSES else E.T_CLEAR
            blown[ln] = E.melt(pd.to_numeric(lc[ln], errors="coerce").to_numpy(), r) < lim
        else:
            blown[ln] = np.zeros(len(raw), bool)
    sm_ids = [c[4:] for c in raw.columns if c.startswith("pre_SM")]
    idx = {s: j for j, s in enumerate(sm_ids)}
    dark = np.zeros((len(raw), len(sm_ids)), bool); zcols = {}
    for zz, mem in E.ZONES.items():
        cols = [idx[s] for s in mem if s in idx]
        if not cols:
            continue
        zcols[zz] = cols
        if zz == "UNFUSED":
            continue
        ch = [f for f in E.ancestors(zz) if f in blown]
        if ch:
            dark[np.ix_(np.logical_or.reduce([blown[f] for f in ch]), cols)] = True

    bad = ~raw["converged"].astype(bool).values
    feats.iloc[bad, :] = np.nan
    if len(dist.columns):
        dist.iloc[bad, :] = np.nan; resid.iloc[bad, :] = np.nan
    truth[bad] = np.nan; lat[bad] = np.nan
    meta = raw[E.CANON].reset_index(drop=True)
    meta["zone_equal"] = meta["fault_line"].astype(str).str.upper().map(lz)
    return dict(meta=meta, feats=feats.reset_index(drop=True),
                dist=dist.reset_index(drop=True), resid=resid.reset_index(drop=True),
                truth=truth, lat=lat, dark=dark, zcols=zcols, bad=bad)


def assemble(p, dp, subd=None):
    """build_complete_eq16.write without the file write; optional sub_dist_km label."""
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
    lab = {"true_dist_km": p["truth"], "lateral_run_km": p["lat"],
           "true_path_km": p["truth"] + p["lat"]}
    if subd is not None:
        lab["sub_dist_km"] = np.where(p["bad"], np.nan, subd)
    lab = pd.DataFrame(lab)
    parts = [p["meta"], p["feats"]]
    if len(p["dist"].columns):
        parts += [p["dist"], p["resid"]]
    parts += [lab, sm]
    full = pd.concat([x.reset_index(drop=True) for x in parts], axis=1)
    ndk = [c for c in full.columns if c.startswith("smz_") and c.endswith("_ndark")]
    full["sm_fired"] = ((full[ndk].fillna(0).to_numpy() > 0).any(axis=1)).astype(float)
    return full[full["zone_equal"].notna()].reset_index(drop=True)


def noisy_for(raw, sm_ids):
    """Baseline: identical call to the shipped build. T channels: separate stream."""
    nb, _ = fs.apply_noise_to_raw(raw, [l for l, _ in fs.PMU_LINES], sm_ids, NOISE_SEED)
    nt, _ = fs.apply_noise_to_raw(raw, T_LABELS, [], NOISE_SEED_T)
    tcols = [c for c in raw.columns if any(c.startswith(f"{p}_{t}_") for t in T_LABELS for p in ("pre", "flt"))]
    nb[tcols] = nt[tcols]
    return nb


def die(msg):
    sys.exit(f"ABORT: {msg}")


if __name__ == "__main__":
    lz = E.equal_zone_map()
    G = load_geometry()
    CG = {k: chain_geometry(G, s) for k, s in DEPLOY.items()}
    CG8 = chain_geometry(G, SPEC8)
    for dep, s in DEPLOY.items():
        print(f"{dep}: labels {s['labels']}")
        print("   pos km on chain:", {l: round(v, 3) for l, v in CG[dep]["pos"].items()})
        print("   sub km of meas bus:", {l: round(G["subkm"][CG[dep]["MB"][l]], 3) for l in s["labels"]})
        print("   pairs:", s["pairs"])

    # ---- check 2: shipped pipeline still reproduces the shipped file ----
    tmp = tempfile.mkdtemp()
    E.OUT = tmp
    B.TARGET = sorted({p for l, _ in E.PMU_SETS.values() for p in l}, key=lambda s: int(s[3:]))
    B.PAIRS = sorted({pr for _, prs in E.PMU_SETS.values() for pr in prs})
    geomE = B.build_geometry()
    am, ap, ak, ac = apd_topology(); runE = make_lateral_run(am, ap, ak, ac)
    pE = E.prep(8, 3, geomE, runE, lz); E.write(pE, 8, 3, 50)
    f_rebuilt = os.path.join(tmp, "8PMU", "3DG", "050pct", "results.csv")
    if not filecmp.cmp(f_rebuilt, SHIPPED_8PMU_3DG_50, shallow=False):
        die("shipped pipeline does not reproduce Final data set/8PMU/3DG/050pct")
    print("CHECK 2 ok: shipped pipeline reproduces 8PMU/3DG/050pct byte-for-byte")
    ref8 = pd.read_csv(SHIPPED_8PMU_3DG_50, low_memory=False)
    G = load_geometry()      # E/B re-started the DSS engine; reload for safety

    for d in DGS:
        rawp = os.path.join(RAWDIR, f"raw_both_{d}DG.csv")
        latp = os.path.join(RAWDIR, f"lateral_currents_{d}DG.csv")
        raw = pd.read_csv(rawp, low_memory=False)
        lc = pd.read_csv(latp)
        # ---- check 1: baseline columns identical to shipped raw ----
        old = pd.read_csv(SHIPPED_RAW.format(d=d), dtype=str)
        new_s = pd.read_csv(rawp, dtype=str, usecols=list(old.columns))[old.columns]
        if len(raw) != 2000 or not new_s.equals(old):
            die(f"{d}DG: new raw baseline columns differ from shipped Fuse2Level raw")
        if not pd.read_csv(latp, dtype=str).equals(pd.read_csv(SHIPPED_LAT.format(d=d), dtype=str)):
            die(f"{d}DG: lateral currents differ from shipped")
        del old, new_s
        print(f"\n{d}DG  CHECK 1 ok: 2000 events, baseline columns + lateral currents identical to shipped")

        sm_ids = [c[4:] for c in raw.columns if c.startswith("pre_SM")]
        noisy = noisy_for(raw, sm_ids)
        ff = pd.to_numeric(raw["fault_frac"], errors="coerce").to_numpy()
        subd = np.array([sub_dist(G, l, f) for l, f in zip(raw["fault_line"], ff)])

        # ---- check 4: generic chain_attach == simulator's column (baseline chain) ----
        att = [CG["baseline"]["attach"](l, f) for l, f in zip(raw["fault_line"], ff)]
        a_gen = np.array([a for a, _ in att])
        a_sim = pd.to_numeric(raw["chain_attach_km"], errors="coerce").to_numpy()
        on_gen = np.array([o for _, o in att])
        # tolerance 1e-6 km (1 mm): the simulator used the unrounded fault_frac, the CSV
        # stores it to 6 decimals (observed max difference 0.0006 m)
        if not (np.allclose(a_gen, a_sim, equal_nan=True, atol=1e-6, rtol=0)
                and (on_gen == raw["fault_on_chain"].to_numpy()).all()):
            die(f"{d}DG: generic chain_attach does not reproduce simulator chain_attach_km")
        print(f"{d}DG  CHECK 4 ok: generic chain_attach reproduces simulator column")

        # ---- check 3 (3DG): generic prep with 8-PMU spec == shipped 8PMU/3DG/050pct ----
        if d == 3:
            f8 = assemble(prep(raw, lc, noisy, SPEC8, CG8, lz), 50)
            f8p = os.path.join(tmp, "generic8.csv"); f8.to_csv(f8p, index=False)
            if not filecmp.cmp(f8p, SHIPPED_8PMU_3DG_50, shallow=False):
                die("generic prep (8-PMU spec, new raw) does not reproduce the shipped file")
            print(f"{d}DG  CHECK 3 ok: generic prep + new raw reproduce shipped 8PMU/3DG/050pct byte-for-byte")

        for dep, spec in DEPLOY.items():
            cg = CG[dep]
            if dep == "topology":
                att = [cg["attach"](l, f) for l, f in zip(raw["fault_line"], ff)]
                # full precision: rounding to 6 dp can push chain-end attachments a hair past
                # the last PMU's position and silently drop them from the last section
                akm = (np.array([a for a, _ in att]),
                       np.array([o for _, o in att]))
            else:
                akm = None
            p = prep(raw, lc, noisy, spec, cg, lz, akm_override=akm)
            o = os.path.join(OUTDIR, dep); os.makedirs(o, exist_ok=True)
            for dp in DROPS:
                full = assemble(p, dp, subd)
                if dp == 50: fired50 = full["sm_fired"].mean()
                fn = os.path.join(o, f"results_{dep}_7PMU_{d}DG_{dp}pct.csv")
                full.to_csv(fn, index=False)
            n_sec = int(np.isfinite(full["true_dist_km"]).sum())
            n_an = int(full[[c for c in full.columns if c.startswith("d_")]].notna().any(axis=1).sum())
            print(f"{d}DG  {dep:<9} {len(full)} rows x {full.shape[1]} cols | per-section target n={n_sec}"
                  f" | analytic n={n_an} | sm_fired @50% {fired50:.1%}")
    print(f"\nDONE -> {OUTDIR}")
