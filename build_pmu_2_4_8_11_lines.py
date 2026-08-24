"""
build_pmu_2_4_8_11_lines.py
===========================
Final dataset with MID-LINE faults. Same feature contract as
build_pmu_2_4_8_11_nodg.py (which it imports), except:

  * Faulty raw comes from NoDG_lines/Faulty (faults placed along lines).
  * The chain attachment point is read from the raw meta column
    `chain_attach_km` (computed during simulation, continuous for the 593
    faults that sit ON the PMU2->PMU11 chain) instead of being re-derived
    from a fault bus.
  * Clean reuses NoDG/Clean/raw unchanged -- with no fault there is no line
    split, so that solve is already correct. Its meta is padded with the
    fault-only columns so Faulty and Clean concatenate cleanly.

Output: PMU_dataset_v2/Custom_PMU_2_4_8_11_lines/{Faulty,Clean}/results.csv
"""
import os
import csv
import json
import numpy as np
import pandas as pd
import advanced_pmu_fault_simulation as fs
import build_pmu_2_4_8_11_nodg as B     # geometry, features, noise (CT patch applied)

BASE     = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
SRC_FLT  = os.path.join(BASE, "NoDG_lines", "Faulty")
SRC_CLN  = os.path.join(BASE, "NoDG_lines", "Clean")
OUT      = os.path.join(BASE, "Custom_PMU_2_4_8_11_lines")
FUSECSV  = r"C:\EPRI_Ckt7_DER_Project\fuse_sizing_nodg.csv"
MAPJSON  = os.path.join(BASE, "Faulty", "lateral_downstream_sm.json")

# One canonical meta schema for BOTH branches so they concatenate cleanly.
# (Clean's old `sample_id` is renamed to fault_id; `fault_bus` is dropped --
#  faults are line-based now.)
CANON_META = ["fault_id", "fault_type", "fault_line", "fault_frac", "zone",
              "impedance_type", "r_ground", "r_phase", "load_L1",
              "cap_CP_NR_613", "cap_CP_85W_900",
              "chain_attach_km", "fault_on_chain", "converged"]
MELT_X, DROPOUT = 2.0, 0.50


def build(branch, raw_path, seed, dropout, geometry):
    paths, km_at, parent, bus1 = geometry
    print(f"\n=== {branch} ===")
    raw = pd.read_csv(raw_path, low_memory=False)
    all_labels = [l for l, _ in fs.PMU_LINES]
    sm_ids     = [c[4:] for c in raw.columns if c.startswith("pre_SM")]
    if "sample_id" in raw.columns and "fault_id" not in raw.columns:
        raw = raw.rename(columns={"sample_id": "fault_id"})
    for c in CANON_META:                       # pad whatever the branch lacks
        if c not in raw.columns:
            raw[c] = np.nan
    meta_cols = CANON_META                     # drops fault_bus, fixes ordering
    print(f"  raw {len(raw)} rows | {len(sm_ids)} SMs | {len(meta_cols)} meta")

    noisy, rng = fs.apply_noise_to_raw(raw, all_labels, sm_ids, seed)
    feats = B.compute_features(noisy, B.TARGET)

    # ---- distance: bounding pair only, from the simulated attachment ----
    s24, s48, s811 = km_at[bus1["PMU4"]], km_at[bus1["PMU8"]], km_at[bus1["PMU11"]]
    dist  = pd.DataFrame(np.nan, index=raw.index,
                         columns=[f"d_{a}_{b}_km" for a, b in B.PAIRS])
    truth = np.full(len(raw), np.nan)
    if branch == "Faulty":
        akm = pd.to_numeric(raw["chain_attach_km"], errors="coerce").to_numpy()
        bounds = {("PMU2", "PMU4"): (0.0, s24),
                  ("PMU4", "PMU8"): (s24, s48),
                  ("PMU8", "PMU11"): (s48, s811)}
        n_in = 0
        for pi, (a, b) in enumerate(B.PAIRS):
            lo, hi = bounds[(a, b)]
            sel = (~np.isnan(akm)) & ((akm >= lo) if pi == 0 else (akm > lo)) & (akm <= hi)
            if not sel.any():
                continue
            km, R, X = B.cum_profile(paths[(a, b)])
            Zt = R[-1] + 1j * X[-1]
            sub = noisy.loc[sel]
            Va, Ia = B.seq1(sub, a, "V"), B.seq1(sub, a, "I")
            Vb, Ib = B.seq1(sub, b, "V"), B.seq1(sub, b, "I")
            den = Ia + Ib
            bad = np.abs(den) < 1e-6
            Za  = np.where(bad, np.nan, (Va - Vb + Zt * Ib) / np.where(bad, 1.0, den))
            dist.loc[sel, f"d_{a}_{b}_km"] = B.x_to_km(np.imag(Za), km, X)
            truth[sel] = akm[sel] - lo
            n_in += int(sel.sum())
        on = pd.to_numeric(raw["fault_on_chain"], errors="coerce").fillna(0).to_numpy()
        print(f"  in-span faults: {n_in}/{len(raw)}   of which ON-chain (continuous): "
              f"{int(((~np.isnan(truth)) & (on == 1)).sum())}")

    # ---- smart meters: binary outage ----
    sm_mat = np.zeros((len(raw), len(sm_ids)), dtype=float)
    sm_idx = {s: j for j, s in enumerate(sm_ids)}
    if branch == "Faulty":
        lat = pd.read_csv(os.path.join(SRC_FLT, "lateral_currents.csv"))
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

    full = pd.concat([raw[meta_cols].reset_index(drop=True),
                      feats.reset_index(drop=True),
                      dist.reset_index(drop=True),
                      pd.DataFrame({"true_dist_km": truth}),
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
    geom = B.build_geometry()
    build("Clean",  os.path.join(SRC_CLN, "raw", "results.csv"), 2025000, 0.0, geom)
    build("Faulty", os.path.join(SRC_FLT, "raw", "results.csv"), 10000, DROPOUT, geom)
    print("\nDONE")
