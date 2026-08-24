"""
sm_zone_grouping_test.py
========================
Should smart meters be grouped by FAULT ZONE (19) instead of by fuse
protection group (48)?

Theory says grouping by fuse is a SUFFICIENT STATISTIC -- every meter behind a
fuse goes dark together, so "which fuses operated" is the whole signal, and any
other grouping is a function of that same pattern (data-processing inequality:
it can match or lose information, never gain). Zone grouping can actively lose
information when two different fuses both feed meters in one zone.

But an aligned representation can still be easier for a model to exploit even
at equal information, so this measures it rather than assuming.

Not leakage: a METER's zone is a fixed, known topological property (we know
where every meter is). It is not the FAULT's zone, which stays the target.

Compared, all on identical folds:
    FUSE-grouped   (current)  49 groups x 3
    ZONE-grouped   (proposed) 19 groups x 3
    BOTH
    no meters at all          (reference)
"""
import os, csv, json
import numpy as np
import pandas as pd
from collections import defaultdict, deque
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
import opendssdirect as dss
import advanced_pmu_fault_simulation as fs

ROOT = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
SRC = os.path.join(ROOT, "Fuse2Level", "3DG", "Faulty")
FUSECSV = r"C:\EPRI_Ckt7_DER_Project\fuse_sizing_2level.csv"
SM_CSV = r"C:\EPRI_Ckt7_DER_Project\smart_meter_locations.csv"
META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km"}
SENT = -999.0
SEEDS = (0, 1, 2)
NFOLD = 5
DROP = 50
TCC_C = np.array([2, 2.1, 3, 4, 6, 22, 50])
TCC_T = np.array([300, 100, 10.1, 4, 1.4, 0.1, 0.02])
DG_FUSES = {"175038", "255473"}


def meter_fault_zone():
    """Each meter -> the FAULT zone its MV feed bus sits in (fixed topology)."""
    dss.Basic.Start(0)
    dss.Command(f'Redirect "{fs.MASTER}"')
    dss.Command("Set VoltageBases=[115, 12.47, 0.48]")
    dss.Command("CalcVoltageBases"); dss.Command("Solve")
    mv = fs.get_3phase_mv_buses(); mvs = set(mv)
    adj_mv, _ = fs.build_mv_adjacency(mvs)
    bz = fs.build_bus_zone_map(adj_mv, mvs)
    adj = defaultdict(list)
    i = dss.Lines.First()
    while i > 0:
        nm = dss.Lines.Name().upper()
        b1 = dss.Lines.Bus1().split(".")[0].upper(); b2 = dss.Lines.Bus2().split(".")[0].upper()
        dss.Circuit.SetActiveElement(f"Line.{nm}")
        if dss.CktElement.Enabled():
            adj[b1].append(b2); adj[b2].append(b1)
        i = dss.Lines.Next()
    i = dss.Transformers.First()
    while i > 0:
        nm = dss.Transformers.Name().upper(); dss.Circuit.SetActiveElement(f"Transformer.{nm}")
        bs = [b.split(".")[0].upper() for b in dss.CktElement.BusNames()]
        for a in range(len(bs)):
            for b in range(a+1, len(bs)):
                adj[bs[a]].append(bs[b]); adj[bs[b]].append(bs[a])
        i = dss.Transformers.Next()

    def zone_of(start):
        seen = {start}; q = deque([start])
        while q:
            x = q.popleft()
            if x in bz and bz[x] >= 1:
                return bz[x]
            for nb in adj[x]:
                if nb not in seen:
                    seen.add(nb); q.append(nb)
        return None

    out = {}
    for r in csv.DictReader(open(SM_CSV)):
        sid = r.get("Name") or list(r.values())[0]
        z = zone_of(r["Bus1"].split(".")[0].upper())
        if z:
            out[sid] = z
    return out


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
    return np.array([np.unique(V[:, i], return_counts=True)[0][
        np.argmax(np.unique(V[:, i], return_counts=True)[1])] for i in range(len(y))], dtype=object)


def main():
    print("mapping meters to fault zones...")
    m2z = meter_fault_zone()
    print(f"  {len(m2z)} meters mapped to {len(set(m2z.values()))} fault zones")

    df = pd.read_csv(os.path.join(ROOT, "Final", "8PMU", "3DG", f"{DROP:03d}pct",
                                  "results.csv"), low_memory=False)
    raw = pd.read_csv(os.path.join(SRC, "raw", "results.csv"), low_memory=False,
                      usecols=lambda c: c.startswith("pre_SM") or c in ("fault_id", "sample_id"))
    if "sample_id" in raw.columns:
        raw = raw.rename(columns={"sample_id": "fault_id"})
    sm_ids = [c[4:] for c in raw.columns if c.startswith("pre_SM")]
    idx = {s: j for j, s in enumerate(sm_ids)}

    lc = pd.read_csv(os.path.join(SRC, "lateral_currents.csv")) \
           .set_index("fault_id").reindex(df["fault_id"].values)
    rat = {r["line"].upper(): float(r["link"]) for r in csv.DictReader(open(FUSECSV))}
    ZONES = json.load(open(r"C:\EPRI_Ckt7_DER_Project\sm_zones_2level.json"))
    PARENT = json.load(open(r"C:\EPRI_Ckt7_DER_Project\sm_zone_parent.json"))

    blown = {}
    for ln, r in rat.items():
        if ln in lc.columns:
            lim = min(0.5, 0.16) if ln in DG_FUSES else 0.5
            blown[ln] = melt(pd.to_numeric(lc[ln], errors="coerce").to_numpy(), r) < lim

    def anc(f):
        o, x = [], f
        while x:
            o.append(x); x = PARENT.get(x)
        return o

    dark = np.zeros((len(df), len(sm_ids)), bool)
    for z, mem in ZONES.items():
        cols = [idx[s] for s in mem if s in idx]
        if not cols or z == "UNFUSED":
            continue
        chain = [f for f in anc(z) if f in blown]
        if chain:
            kill = np.logical_or.reduce([blown[f] for f in chain])
            dark[np.ix_(kill, cols)] = True

    rng = np.random.default_rng(DROP*1000 + 1)
    rep = rng.random(dark.shape) >= DROP/100.0

    def feats(mapping, tag):
        groups = defaultdict(list)
        for s, g in mapping.items():
            if s in idx:
                groups[g].append(idx[s])
        cols = {}
        for g, ii in sorted(groups.items(), key=lambda x: str(x[0])):
            r = rep[:, ii]; d = dark[:, ii] & r
            nr = r.sum(1).astype(float); nd = d.sum(1).astype(float)
            cols[f"{tag}_{g}_nrep"] = nr
            cols[f"{tag}_{g}_ndark"] = nd
            with np.errstate(invalid="ignore"):
                cols[f"{tag}_{g}_frac"] = np.where(nr > 0, nd/np.maximum(nr, 1), np.nan)
        return pd.DataFrame(cols), len(groups)

    fuse_map = {s: z for z, mem in ZONES.items() for s in mem}
    F, nf = feats(fuse_map, "fz")
    Z, nz = feats(m2z, "zn")
    print(f"  fuse-grouped: {nf} groups -> {F.shape[1]} cols")
    print(f"  zone-grouped: {nz} groups -> {Z.shape[1]} cols\n")

    base_cols = [c for c in df.columns if c not in META and not c.startswith("smz_")]
    Xb = df[base_cols].apply(pd.to_numeric, errors="coerce")
    y = df["zone"].to_numpy()

    def score(extra, label):
        X = Xb if extra is None else pd.concat([Xb, extra], axis=1)
        Xv = np.nan_to_num(X.to_numpy(float), nan=SENT, posinf=SENT, neginf=SENT)
        a = (oof(Xv, y) == y).mean()*100
        print(f"  {label:34} feats={Xv.shape[1]:4}   zone accuracy = {a:6.2f}%", flush=True)
        return a

    b = score(None, "no meters (reference)")
    f = score(F, "FUSE-grouped (current, 49 groups)")
    z = score(Z, "ZONE-grouped (proposed, 19)")
    both = score(pd.concat([F, Z], axis=1), "BOTH groupings")
    print(f"\n  fuse-grouping gain : {f-b:+.2f} pts")
    print(f"  zone-grouping gain : {z-b:+.2f} pts")
    print(f"  both               : {both-b:+.2f} pts")
    print(f"  zone vs fuse       : {z-f:+.2f} pts")


if __name__ == "__main__":
    main()
