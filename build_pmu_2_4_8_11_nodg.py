"""
build_pmu_2_4_8_11_nodg.py
==========================
Final NO-DG custom dataset. Changes vs build_pmu_2_4_8_11_dataset.py:

1. NO DG penetration -- built from the NoDG raw runs; CT noise uses the
   no-DG CT ratings (ct_ratings_nodg.csv), fuses use fuse_sizing_nodg.csv.
2. VOLTAGE MAGNITUDES restored as features (magnitude columns only):
   Va Vb Vc dVa dVb dVc V0 V1 V2 dV0_mag dV1_mag dV2_mag  (+18 current
   features as before -> 30 features per PMU).
3. DISTANCE ONLY FOR THE BOUNDING PAIR: each fault is attached to the
   PMU2->PMU11 chain (walk from fault bus toward the substation until the
   chain is met). Only the column of the section containing the attachment
   is filled; the other two are blank. Faults upstream of PMU2, beyond
   PMU11, or off-chain-at-the-far-end are blank in all three. The Clean
   (no-fault) branch is blank in all three.
   In deployment the faulted section comes from comparing the PMUs' fault
   current magnitudes; here the simulation's section knowledge stands in
   for that scheme.

SM binary outage: 1 = downstream of a fuse whose during-fault current
exceeds min-melt (2 x no-DG rating), 0 = power, blank = 50% dropout.

Output: PMU_dataset_v2/Custom_PMU_2_4_8_11_noDG/{Faulty,Clean}/results.csv
"""
import os
import csv
import json
import numpy as np
import pandas as pd
from collections import defaultdict, deque
import opendssdirect as dss
import advanced_pmu_fault_simulation as fs

BASE    = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
SRC     = os.path.join(BASE, "NoDG")
OUT     = os.path.join(BASE, "Custom_PMU_2_4_8_11_noDG")
CTCSV   = r"C:\EPRI_Ckt7_DER_Project\ct_ratings_nodg.csv"
FUSECSV = r"C:\EPRI_Ckt7_DER_Project\fuse_sizing_nodg.csv"
MAPJSON = os.path.join(BASE, "Faulty", "lateral_downstream_sm.json")  # topology-only

TARGET   = ["PMU2", "PMU4", "PMU8", "PMU11"]
PAIRS    = [("PMU2", "PMU4"), ("PMU4", "PMU8"), ("PMU8", "PMU11")]
PMU_LINE = dict(fs.PMU_LINES)
V_BASE   = 12470.0 / np.sqrt(3)
MELT_X   = 2.0
DROPOUT  = 0.50
_A       = fs._A_OP

# no-DG CT ratings -> patch the noise model
with open(CTCSV) as f:
    fs.CT_RATINGS = {r["pmu"]: float(r["ct"]) for r in csv.DictReader(f)}
print("CT ratings (no-DG) patched:", fs.CT_RATINGS)

# ------------------------------------------------------------ geometry
def build_geometry():
    """Pair segment profiles + chain km map + BFS parent tree from substation."""
    dss.Basic.Start(0)
    dss.Command(f'Redirect "{fs.MASTER}"')
    dss.Command("Set VoltageBases=[115, 12.47, 0.48]")
    dss.Command("CalcVoltageBases")
    dss.Command("Solve")
    adj = defaultdict(list); info = {}
    i = dss.Lines.First()
    while i > 0:
        nm = dss.Lines.Name().upper()
        b1 = dss.Lines.Bus1().split(".")[0].upper()
        b2 = dss.Lines.Bus2().split(".")[0].upper()
        dss.Circuit.SetActiveElement(f"Line.{nm}")
        if dss.CktElement.Enabled():
            adj[b1].append((b2, nm)); adj[b2].append((b1, nm))
        info[nm] = dict(L=dss.Lines.Length(), r1=dss.Lines.R1(), x1=dss.Lines.X1())
        i = dss.Lines.Next()

    bus1 = {}
    for lbl in TARGET:
        dss.Circuit.SetActiveElement(f"Line.{PMU_LINE[lbl]}")
        bus1[lbl] = dss.CktElement.BusNames()[0].split(".")[0].upper()

    dss.Meters.First()
    elem = dss.Meters.MeteredElement(); term = dss.Meters.MeteredTerminal()
    dss.Circuit.SetActiveElement(elem)
    sub = dss.CktElement.BusNames()[term - 1].split(".")[0].upper()

    parent = {sub: None}
    q = deque([sub])
    while q:
        x = q.popleft()
        for nb, nm in adj[x]:
            if nb not in parent:
                parent[nb] = (x, nm); q.append(nb)

    def seg_path(a, b):
        """Chain of line names from a to b using the parent tree via BFS."""
        prev = {a: None}; qq = deque([a])
        while qq:
            x = qq.popleft()
            if x == b:
                break
            for nb, nm in adj[x]:
                if nb not in prev:
                    prev[nb] = (x, nm); qq.append(nb)
        segs = []; x = b
        while prev[x] is not None:
            p, nm = prev[x]; segs.append((p, nm, x)); x = p
        return list(reversed(segs))

    # chain km map PMU2 -> PMU11
    chain = seg_path(bus1["PMU2"], bus1["PMU11"])
    km_at = {bus1["PMU2"]: 0.0}; k = 0.0
    for p, nm, nxt in chain:
        k += info[nm]["L"] / 1000.0
        km_at[nxt] = k

    paths = {}
    for a, b in PAIRS:
        segs = seg_path(bus1[a], bus1[b])
        paths[(a, b)] = [(info[nm]["L"], info[nm]["r1"], info[nm]["x1"])
                         for _, nm, _ in segs]
    return paths, km_at, parent, bus1

def cum_profile(segs):
    km = np.concatenate([[0.0], np.cumsum([L / 1000.0 for L, _, _ in segs])])
    R  = np.concatenate([[0.0], np.cumsum([L * r for L, r, _ in segs])])
    X  = np.concatenate([[0.0], np.cumsum([L * x for L, _, x in segs])])
    return km, R, X

def x_to_km(x_est, km, X):
    x_est = np.asarray(x_est, dtype=float)
    out = np.interp(x_est, X, km)
    lo = x_est < X[0]; hi = x_est > X[-1]
    out[lo] = km[0] + (x_est[lo] - X[0]) * (km[1] - km[0]) / (X[1] - X[0])
    out[hi] = km[-1] + (x_est[hi] - X[-1]) * (km[-1] - km[-2]) / (X[-1] - X[-2])
    return out

def attach_km(fault_bus, km_at, parent):
    """km along chain where this fault's path meets it; None if it never does
    or only at the far end (beyond PMU11)."""
    b = fault_bus.upper()
    if b in km_at:
        return km_at[b]
    x = b
    while x is not None and x not in km_at:
        pr = parent.get(x)
        x = pr[0] if pr else None
    if x is None:
        return None
    return km_at[x]

# ------------------------------------------------------------ features
def _num(df, col):
    return pd.to_numeric(df[col], errors="coerce").values.astype(float)

def phasor(noisy, lbl, name):
    m = _num(noisy, f"flt_{lbl}_{name}")
    g = _num(noisy, f"flt_{lbl}_{name}_ang")
    return m, m * np.exp(1j * np.radians(g))

def phasor_pre(noisy, lbl, name):
    m = _num(noisy, f"pre_{lbl}_{name}")
    g = _num(noisy, f"pre_{lbl}_{name}_ang")
    return m, m * np.exp(1j * np.radians(g))

def _wrap180(x):
    return (x + 180.0) % 360.0 - 180.0

FEAT_ORDER = [
    "Ia", "Ib", "Ic", "dIa", "dIb", "dIc",
    "dIa_ang", "dIb_ang", "dIc_ang",
    "I0", "I1", "I2",
    "dI0_mag", "dI0_ang", "dI1_mag", "dI1_ang", "dI2_mag", "dI2_ang",
    "Va", "Vb", "Vc", "dVa", "dVb", "dVc",
    "V0", "V1", "V2", "dV0_mag", "dV0_ang", "dV1_mag", "dV2_mag",
]

def compute_features(noisy, pmu_labels):
    a = _A
    cols = {}
    for lbl in pmu_labels:
        ia_f, Ia_f = phasor(noisy, lbl, "Ia"); ia_p, Ia_p = phasor_pre(noisy, lbl, "Ia")
        ib_f, Ib_f = phasor(noisy, lbl, "Ib"); ib_p, Ib_p = phasor_pre(noisy, lbl, "Ib")
        ic_f, Ic_f = phasor(noisy, lbl, "Ic"); ic_p, Ic_p = phasor_pre(noisy, lbl, "Ic")
        ga_f = _num(noisy, f"flt_{lbl}_Ia_ang"); ga_p = _num(noisy, f"pre_{lbl}_Ia_ang")
        gb_f = _num(noisy, f"flt_{lbl}_Ib_ang"); gb_p = _num(noisy, f"pre_{lbl}_Ib_ang")
        gc_f = _num(noisy, f"flt_{lbl}_Ic_ang"); gc_p = _num(noisy, f"pre_{lbl}_Ic_ang")

        cols[f"{lbl}_Ia"], cols[f"{lbl}_Ib"], cols[f"{lbl}_Ic"] = ia_f, ib_f, ic_f
        cols[f"{lbl}_dIa"] = ia_f - ia_p
        cols[f"{lbl}_dIb"] = ib_f - ib_p
        cols[f"{lbl}_dIc"] = ic_f - ic_p
        cols[f"{lbl}_dIa_ang"] = _wrap180(ga_f - ga_p)
        cols[f"{lbl}_dIb_ang"] = _wrap180(gb_f - gb_p)
        cols[f"{lbl}_dIc_ang"] = _wrap180(gc_f - gc_p)

        cols[f"{lbl}_I0"] = np.abs((Ia_f + Ib_f + Ic_f) / 3)
        cols[f"{lbl}_I1"] = np.abs((Ia_f + a * Ib_f + a**2 * Ic_f) / 3)
        cols[f"{lbl}_I2"] = np.abs((Ia_f + a**2 * Ib_f + a * Ic_f) / 3)
        dIa, dIb, dIc = Ia_f - Ia_p, Ib_f - Ib_p, Ic_f - Ic_p
        dI0 = (dIa + dIb + dIc) / 3
        dI1 = (dIa + a * dIb + a**2 * dIc) / 3
        dI2 = (dIa + a**2 * dIb + a * dIc) / 3
        cols[f"{lbl}_dI0_mag"] = np.abs(dI0); cols[f"{lbl}_dI0_ang"] = np.degrees(np.angle(dI0))
        cols[f"{lbl}_dI1_mag"] = np.abs(dI1); cols[f"{lbl}_dI1_ang"] = np.degrees(np.angle(dI1))
        cols[f"{lbl}_dI2_mag"] = np.abs(dI2); cols[f"{lbl}_dI2_ang"] = np.degrees(np.angle(dI2))

        va_f, Va_f = phasor(noisy, lbl, "Va"); va_p, Va_p = phasor_pre(noisy, lbl, "Va")
        vb_f, Vb_f = phasor(noisy, lbl, "Vb"); vb_p, Vb_p = phasor_pre(noisy, lbl, "Vb")
        vc_f, Vc_f = phasor(noisy, lbl, "Vc"); vc_p, Vc_p = phasor_pre(noisy, lbl, "Vc")
        cols[f"{lbl}_Va"], cols[f"{lbl}_Vb"], cols[f"{lbl}_Vc"] = va_f, vb_f, vc_f
        cols[f"{lbl}_dVa"] = va_f - va_p
        cols[f"{lbl}_dVb"] = vb_f - vb_p
        cols[f"{lbl}_dVc"] = vc_f - vc_p
        cols[f"{lbl}_V0"] = np.abs((Va_f + Vb_f + Vc_f) / 3)
        cols[f"{lbl}_V1"] = np.abs((Va_f + a * Vb_f + a**2 * Vc_f) / 3)
        cols[f"{lbl}_V2"] = np.abs((Va_f + a**2 * Vb_f + a * Vc_f) / 3)
        dVa, dVb, dVc = Va_f - Va_p, Vb_f - Vb_p, Vc_f - Vc_p
        dV0 = (dVa + dVb + dVc) / 3
        cols[f"{lbl}_dV0_mag"] = np.abs(dV0)
        cols[f"{lbl}_dV0_ang"] = np.degrees(np.angle(dV0))
        cols[f"{lbl}_dV1_mag"] = np.abs((dVa + a * dVb + a**2 * dVc) / 3)
        cols[f"{lbl}_dV2_mag"] = np.abs((dVa + a**2 * dVb + a * dVc) / 3)

    order = [f"{lbl}_{s}" for lbl in pmu_labels for s in FEAT_ORDER]
    return pd.DataFrame(cols)[order]

def seq1(noisy, lbl, kind):
    ph = {}
    for p in ("a", "b", "c"):
        m = _num(noisy, f"flt_{lbl}_{kind}{p}")
        g = _num(noisy, f"flt_{lbl}_{kind}{p}_ang")
        ph[p] = m * np.exp(1j * np.radians(g))
    s = (ph["a"] + _A * ph["b"] + _A**2 * ph["c"]) / 3.0
    return s * V_BASE if kind == "V" else s

# ------------------------------------------------------------ build
def build(branch, seed, dropout, geometry):
    paths, km_at, parent, bus1 = geometry
    print(f"\n=== {branch} ===")
    raw = pd.read_csv(os.path.join(SRC, branch, "raw", "results.csv"), low_memory=False)
    all_labels = [l for l, _ in fs.PMU_LINES]
    sm_ids     = [c[4:] for c in raw.columns if c.startswith("pre_SM")]
    meta_cols  = [c for c in raw.columns if not (c.startswith("pre_") or c.startswith("flt_"))]
    print(f"  raw {len(raw)} rows | {len(sm_ids)} SMs")

    noisy, rng = fs.apply_noise_to_raw(raw, all_labels, sm_ids, seed)
    feats = compute_features(noisy, TARGET)

    # ---- distances: bounding pair only ----
    s24  = km_at[bus1["PMU4"]]
    s48  = km_at[bus1["PMU8"]]
    s811 = km_at[bus1["PMU11"]]
    dist = pd.DataFrame(np.nan, index=raw.index,
                        columns=[f"d_{a}_{b}_km" for a, b in PAIRS])
    truth = np.full(len(raw), np.nan)   # true distance from the section's near PMU
    if branch == "Faulty":
        akm = np.array([attach_km(b, km_at, parent) if isinstance(b, str) and b else None
                        for b in raw["fault_bus"].values], dtype=object)
        akm_f = np.array([np.nan if v is None else float(v) for v in akm])
        # far-end guard: attachment exactly at chain end but fault not ON it
        end_bus = bus1["PMU11"]
        beyond  = (akm_f == s811) & (raw["fault_bus"].str.upper() != end_bus)
        akm_f[beyond] = np.nan
        bounds = {("PMU2", "PMU4"):  (0.0, s24),
                  ("PMU4", "PMU8"):  (s24, s48),
                  ("PMU8", "PMU11"): (s48, s811)}
        n_in = 0
        for (a, b) in PAIRS:
            lo, hi = bounds[(a, b)]
            sel = (~np.isnan(akm_f)) & (akm_f >= lo) & (akm_f <= hi) \
                  if (a, b) == PAIRS[0] else \
                  (~np.isnan(akm_f)) & (akm_f > lo) & (akm_f <= hi)
            if not sel.any():
                continue
            km, R, X = cum_profile(paths[(a, b)])
            Zt = R[-1] + 1j * X[-1]
            sub = noisy.loc[sel]
            Va, Ia = seq1(sub, a, "V"), seq1(sub, a, "I")
            Vb, Ib = seq1(sub, b, "V"), seq1(sub, b, "I")
            den = Ia + Ib
            bad = np.abs(den) < 1e-6
            Za  = np.where(bad, np.nan, (Va - Vb + Zt * Ib) / np.where(bad, 1.0, den))
            dist.loc[sel, f"d_{a}_{b}_km"] = x_to_km(np.imag(Za), km, X)
            truth[sel] = akm_f[sel] - lo          # true dist from near PMU (same frame)
            n_in += int(sel.sum())
        print(f"  faults assigned to a PMU section: {n_in} / {len(raw)}  "
              f"(rest blank: outside PMU2..PMU11 span)")

    # ---- smart meters ----
    sm_mat = np.zeros((len(raw), len(sm_ids)), dtype=float)
    sm_idx = {s: j for j, s in enumerate(sm_ids)}
    if branch == "Faulty":
        lat = pd.read_csv(os.path.join(SRC, "Faulty", "lateral_currents.csv"))
        with open(MAPJSON) as f:
            downstream = json.load(f)
        ratings = {r["line"].upper(): float(r["link"])
                   for r in csv.DictReader(open(FUSECSV))}
        lat = lat.set_index("fault_id").reindex(raw["fault_id"].values)
        blown_any = np.zeros(len(raw), dtype=bool)
        for ln, rate in ratings.items():
            amps  = pd.to_numeric(lat[ln], errors="coerce").to_numpy()
            blown = amps > MELT_X * rate
            cols  = [sm_idx[s] for s in downstream.get(ln, []) if s in sm_idx]
            if cols:
                sm_mat[np.ix_(blown, cols)] = 1.0
            blown_any |= blown
        print(f"  events with >=1 blown fuse: {blown_any.sum()} / {len(raw)}")
        mask = rng.random((len(raw), len(sm_ids))) < dropout
        sm_mat[mask] = np.nan
        print(f"  dropout: {dropout:.0%} -> blank")
    sm_out = pd.DataFrame(sm_mat, index=raw.index,
                          columns=[f"{s}_outage" for s in sm_ids])

    bad = ~raw["converged"].astype(bool).values
    if bad.any():
        feats.iloc[bad, :] = np.nan
        dist.iloc[bad, :]  = np.nan
        truth[bad] = np.nan
        sm_out.iloc[bad, :] = np.nan

    truth_df = pd.DataFrame({"true_dist_km": truth})
    full = pd.concat([raw[meta_cols].reset_index(drop=True),
                      feats.reset_index(drop=True),
                      dist.reset_index(drop=True),
                      truth_df.reset_index(drop=True),
                      sm_out.reset_index(drop=True)], axis=1)
    dst = os.path.join(OUT, branch)
    os.makedirs(dst, exist_ok=True)
    p = os.path.join(dst, "results.csv")
    full.to_csv(p, index=False)
    print(f"  -> {p}")
    print(f"     {len(full)} rows x {len(full.columns)} cols "
          f"({len(meta_cols)} meta + {feats.shape[1]} PMU + {dist.shape[1]} dist "
          f"+ 1 true_dist + {len(sm_ids)} SM)")

if __name__ == "__main__":
    geometry = build_geometry()
    _, km_at, _, bus1 = geometry
    print(f"chain: PMU4 @ {km_at[bus1['PMU4']]:.3f} km, PMU8 @ {km_at[bus1['PMU8']]:.3f} km, "
          f"PMU11 @ {km_at[bus1['PMU11']]:.3f} km")
    build("Clean",  2025000, 0.0,     geometry)
    build("Faulty", 10000,   DROPOUT, geometry)
    print("\nDONE")
