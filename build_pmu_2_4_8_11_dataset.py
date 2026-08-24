"""
build_pmu_2_4_8_11_dataset.py
=============================
Final custom dataset: PMU2/PMU4/PMU8/PMU11 + two-ended fault-distance
features + fuse-driven binary smart meters.

Features per row:
  meta (11)
  4 PMUs x 18 current-only features (incl. per-phase angle deltas)  = 72
  3 distance features: d_PMU2_PMU4_km, d_PMU4_PMU8_km, d_PMU8_PMU11_km
      d solved from  V_A - Z_A(d)*I_A = V_B - (Z_T - Z_A(d))*I_B  using
      complex POSITIVE-SEQUENCE phasors (noisy, i.e. what the PMU reports)
      and the ACTUAL cumulative per-segment line impedance; the complex
      Z_A estimate is mapped to km through the path's cumulative X profile
      (linear extrapolation outside the section -> out-of-range values are
      kept, they tell the model the fault is not in that section).
      PMU voltages are used ONLY here and are not output as features.
  867 smart meters, binary: 1 = outage (meter is downstream of a fuse whose
      during-fault current exceeds its minimum-melt = 2 x rated), 0 = power,
      blank = dropout (Faulty only, 50%).

Outputs: PMU_dataset_v2/Custom_PMU_2_4_8_11/{Faulty,Clean}/results.csv
"""
import os
import csv
import json
import numpy as np
import pandas as pd
from collections import defaultdict, deque
import opendssdirect as dss
import advanced_pmu_fault_simulation as fs
from build_4pmu_dataset import compute_current_features

BASE    = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
OUT     = os.path.join(BASE, "Custom_PMU_2_4_8_11")
FUSECSV = r"C:\EPRI_Ckt7_DER_Project\fuse_sizing.csv"

TARGET   = ["PMU2", "PMU4", "PMU8", "PMU11"]
PAIRS    = [("PMU2", "PMU4"), ("PMU4", "PMU8"), ("PMU8", "PMU11")]
PMU_LINE = dict(fs.PMU_LINES)
V_BASE   = 12470.0 / np.sqrt(3)          # LN volts for pu conversion
MELT_X   = 2.0                            # min-melt = 2 x fuse rating
DROPOUT  = 0.50
_A       = fs._A_OP

# ---------------------------------------------------------------- geometry
def build_paths():
    """Segment chains (length_m, r1, x1 per segment) for each PMU pair."""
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

    def bfs_path(a, b):
        prev = {a: None}; q = deque([a])
        while q:
            x = q.popleft()
            if x == b:
                break
            for nb, nm in adj[x]:
                if nb not in prev:
                    prev[nb] = (x, nm); q.append(nb)
        segs = []; x = b
        while prev[x] is not None:
            p, nm = prev[x]; segs.append(nm); x = p
        return list(reversed(segs))

    paths = {}
    for a, b in PAIRS:
        segs = bfs_path(bus1[a], bus1[b])
        paths[(a, b)] = [(info[s]["L"], info[s]["r1"], info[s]["x1"]) for s in segs]
    return paths

def cum_profile(segs):
    """Cumulative (km, R, X) arrays including origin."""
    km = np.concatenate([[0.0], np.cumsum([L / 1000.0 for L, _, _ in segs])])
    R  = np.concatenate([[0.0], np.cumsum([L * r for L, r, _ in segs])])
    X  = np.concatenate([[0.0], np.cumsum([L * x for L, _, x in segs])])
    return km, R, X

def x_to_km(x_est, km, X):
    """Map estimated reactance to km via the cumulative X profile.
    Linear interpolation inside; linear extrapolation with end-segment
    slope outside (keeps out-of-section information)."""
    x_est = np.asarray(x_est, dtype=float)
    out = np.interp(x_est, X, km)
    lo = x_est < X[0]
    hi = x_est > X[-1]
    s0 = (km[1] - km[0]) / (X[1] - X[0])
    s1 = (km[-1] - km[-2]) / (X[-1] - X[-2])
    out[lo] = km[0] + (x_est[lo] - X[0]) * s0
    out[hi] = km[-1] + (x_est[hi] - X[-1]) * s1
    return out

# ---------------------------------------------------------------- phasors
def _num(df, col):
    return pd.to_numeric(df[col], errors="coerce").values.astype(float)

def seq1(noisy, lbl, kind):
    """Positive-sequence complex phasor from noisy during-fault phasors.
    kind: 'I' (amps) or 'V' (pu -> volts)."""
    ph = {}
    for p in ("a", "b", "c"):
        m = _num(noisy, f"flt_{lbl}_{kind}{p}")
        g = _num(noisy, f"flt_{lbl}_{kind}{p}_ang")
        ph[p] = m * np.exp(1j * np.radians(g))
    s = (ph["a"] + _A * ph["b"] + _A**2 * ph["c"]) / 3.0
    return s * V_BASE if kind == "V" else s

def distance_features(noisy, paths):
    out = {}
    for a, b in PAIRS:
        km, R, X = cum_profile(paths[(a, b)])
        Zt = R[-1] + 1j * X[-1]
        Va, Ia = seq1(noisy, a, "V"), seq1(noisy, a, "I")
        Vb, Ib = seq1(noisy, b, "V"), seq1(noisy, b, "I")
        den = Ia + Ib
        bad = np.abs(den) < 1e-6
        Za  = np.where(bad, np.nan, (Va - Vb + Zt * Ib) / np.where(bad, 1.0, den))
        out[f"d_{a}_{b}_km"] = x_to_km(np.imag(Za), km, X)
    return pd.DataFrame(out, index=noisy.index)

# ---------------------------------------------------------------- build
def build(branch, seed, dropout):
    print(f"\n=== {branch} ===")
    raw = pd.read_csv(os.path.join(BASE, branch, "raw", "results.csv"), low_memory=False)
    all_labels = [l for l, _ in fs.PMU_LINES]
    sm_ids     = [c[4:] for c in raw.columns if c.startswith("pre_SM")]
    meta_cols  = [c for c in raw.columns if not (c.startswith("pre_") or c.startswith("flt_"))]
    print(f"  raw {len(raw)} rows | {len(sm_ids)} SMs")

    noisy, rng = fs.apply_noise_to_raw(raw, all_labels, sm_ids, seed)
    feats = compute_current_features(noisy, TARGET, sm_ids)
    pmu_cols = [c for c in feats.columns if c.startswith("PMU")]
    feats = feats[pmu_cols]                                    # drop SM V/dV

    dist = distance_features(noisy, PATHS)

    # ---- smart meters: binary outage ----
    sm_mat = np.zeros((len(raw), len(sm_ids)), dtype=float)
    sm_idx = {s: j for j, s in enumerate(sm_ids)}
    if branch == "Faulty":
        lat = pd.read_csv(os.path.join(BASE, branch, "lateral_currents.csv"))
        with open(os.path.join(BASE, branch, "lateral_downstream_sm.json")) as f:
            downstream = json.load(f)
        ratings = {}
        with open(FUSECSV) as f:
            for r in csv.DictReader(f):
                ratings[r["line"].upper()] = float(r["link"])
        lat = lat.set_index("fault_id").reindex(raw["fault_id"].values)
        blown_count = np.zeros(len(raw), dtype=int)
        for ln, rate in ratings.items():
            amps  = pd.to_numeric(lat[ln], errors="coerce").to_numpy()
            blown = amps > MELT_X * rate
            cols  = [sm_idx[s] for s in downstream.get(ln, []) if s in sm_idx]
            if cols:
                sm_mat[np.ix_(blown, cols)] = 1.0
            blown_count += blown.astype(int)
        print(f"  events with >=1 blown fuse: {(blown_count > 0).sum()} / {len(raw)}")
        mask = rng.random((len(raw), len(sm_ids))) < dropout
        sm_mat[mask] = np.nan
        print(f"  dropout applied: {dropout:.0%} -> blank")
    sm_out = pd.DataFrame(sm_mat, index=raw.index,
                          columns=[f"{s}_outage" for s in sm_ids])

    # diverged rows: everything blank
    bad = ~raw["converged"].astype(bool).values
    if bad.any():
        feats.iloc[bad, :] = np.nan
        dist.iloc[bad, :]  = np.nan
        sm_out.iloc[bad, :] = np.nan

    full = pd.concat([raw[meta_cols].reset_index(drop=True),
                      feats.reset_index(drop=True),
                      dist.reset_index(drop=True),
                      sm_out.reset_index(drop=True)], axis=1)

    dst = os.path.join(OUT, branch)
    os.makedirs(dst, exist_ok=True)
    p = os.path.join(dst, "results.csv")
    full.to_csv(p, index=False)
    print(f"  -> {p}")
    print(f"     {len(full)} rows x {len(full.columns)} cols "
          f"({len(meta_cols)} meta + {len(pmu_cols)} PMU + {dist.shape[1]} dist + {len(sm_ids)} SM)")

if __name__ == "__main__":
    PATHS = build_paths()
    for (a, b) in PAIRS:
        km, R, X = cum_profile(PATHS[(a, b)])
        print(f"{a}->{b}: {len(PATHS[(a,b)])} segs, {km[-1]:.3f} km, "
              f"Z1={R[-1]:.3f}+j{X[-1]:.3f}")
    build("Clean",  2025000, dropout=0.0)
    build("Faulty", 10000,   dropout=DROPOUT)
    print("\nDONE")
