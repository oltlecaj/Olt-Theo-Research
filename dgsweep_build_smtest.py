"""
dgsweep_build_smtest.py
=======================
Smart-meter ABLATION pair for a chosen PMU set, 3 DG.

    python dgsweep_build_smtest.py [4|6|8]        (default 8)

Two datasets, IDENTICAL in every respect -- same events, same noise draw, same
PMU features, same distance estimates and labels -- except the smart-meter
channel:

  noSM/    : SM columns dropped ENTIRELY (no meter input at all)
  050pct/  : SM columns present with 50% dropout

so any accuracy difference is attributable to the smart meters alone. Both
come from ONE prep() call, so the branches cannot drift apart.

Running this for several PMU counts gives the SM-value-vs-PMU-density curve:
meters should matter more when the feeder is less observed by synchrophasors.

FEATURE  resid_{a}_{b}_km   (the "Im(d)" residual)
--------------------------------------------------
d_complex = Za / z_avg,  z_avg = Zt / L_section   [km]
Re(.) is the distance along the line (already reported as d_{a}_{b}_km, via
the reactance profile). Im(.) is the component that does NOT look like a
length of this line -- a consistency residual, ~0 for a clean series section,
growing with noise, tapped-load infeed, or a mismatched section. NOT a
distance; a confidence signal. Fault resistance does not contribute (it
cancels in the two-ended method).

Pure feature rebuild from the DGsweep raws -- no re-simulation.

Layout:
  PMU_dataset_v2/SMtest_{N}PMU/3DG/{Faulty,Clean}/{noSM,050pct}/results.csv
"""
import os, sys, csv, json
import numpy as np
import pandas as pd
import advanced_pmu_fault_simulation as fs
import build_pmu_2_4_8_11_nodg as B
from add_path_distance import topology, make_lateral_run

# ---- PMU sets. On-trunk PMUs split distance sections; off-trunk add features.
# The sparse sets (1/2/3) nest inside the 4-PMU set -- 3 = drop PMU4,
# 2 = drop PMU8, 1 = the substation-end PMU only -- so the sweep is a clean
# progressive ablation rather than a change of placement strategy.
# With 1 PMU there is no pair, hence no two-ended distance (classification
# tasks still work).
PMU_SETS = {
    1: (["PMU2"], []),
    2: (["PMU2","PMU11"],
        [("PMU2","PMU11")]),
    3: (["PMU2","PMU8","PMU11"],
        [("PMU2","PMU8"), ("PMU8","PMU11")]),
    4: (["PMU2","PMU4","PMU8","PMU11"],
        [("PMU2","PMU4"), ("PMU4","PMU8"), ("PMU8","PMU11")]),
    6: (["PMU2","PMU4","PMU5","PMU8","PMU11","PMU18"],
        [("PMU2","PMU4"), ("PMU4","PMU5"), ("PMU5","PMU8"), ("PMU8","PMU11")]),
    8: (["PMU2","PMU4","PMU5","PMU8","PMU9","PMU11","PMU17","PMU18"],
        [("PMU2","PMU4"), ("PMU4","PMU5"), ("PMU5","PMU8"), ("PMU8","PMU9"), ("PMU9","PMU11")]),
}

N_PMU = int(sys.argv[1]) if len(sys.argv) > 1 else 8
FEAT_TARGET, B.PAIRS = PMU_SETS[N_PMU]
# build_geometry() walks the PMU2->PMU11 trunk to get the chain km map, so it
# needs both endpoints present even when they are not feature PMUs. Features
# are restricted back to FEAT_TARGET immediately after.
B.TARGET = list(dict.fromkeys(FEAT_TARGET + ["PMU2", "PMU11"]))

N_DG    = 3
ROOT    = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
BASE    = os.path.join(ROOT, f"SMtest_{N_PMU}PMU")
DGRAW   = os.path.join(ROOT, "DGsweep")
FUSECSV = r"C:\EPRI_Ckt7_DER_Project\fuse_sizing_nodg.csv"
MAPJSON = os.path.join(ROOT, "Faulty", "lateral_downstream_sm.json")
CANON = ["fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
         "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
         "chain_attach_km","fault_on_chain","converged"]
MELT_X = 2.0
NOISE_SEED = {"Faulty": 10000, "Clean": 2025000}
DROP_PCT = 50

RATINGS = {r["line"].upper(): float(r["link"]) for r in csv.DictReader(open(FUSECSV))}
with open(MAPJSON) as f:
    DOWNSTREAM = json.load(f)

print(f"=== {N_PMU} PMUs: {', '.join(B.TARGET)} ===")
print("building geometry...")
PATHS, KM_AT, PARENT, BUS1 = B.build_geometry()
_m, _parent, _kmat, _chain = topology()
RUN_FN = make_lateral_run(_m, _parent, _kmat, _chain)
# section bounds straight from the chain km of each pair's endpoints
BOUNDS = {(a, b): (KM_AT[BUS1[a]], KM_AT[BUS1[b]]) for a, b in B.PAIRS}
print("chain sections: " + ("  ".join(
    f"{a}->{b} [{lo:.3f},{hi:.3f}]" for (a, b), (lo, hi) in BOUNDS.items()) + " km"
    if BOUNDS else "(none -- single PMU, no two-ended distance)"))
B.TARGET = FEAT_TARGET          # features use ONLY the chosen PMU set


def prep(branch):
    """One shared computation -> both SM variants slice the same base."""
    d = os.path.join(DGRAW, f"{N_DG}DG", branch)
    raw = pd.read_csv(os.path.join(d, "raw", "results.csv"), low_memory=False)
    if "sample_id" in raw.columns:
        raw = raw.rename(columns={"sample_id": "fault_id"})
    for c in CANON:
        if c not in raw.columns:
            raw[c] = np.nan
    sm_ids = [c[4:] for c in raw.columns if c.startswith("pre_SM")]
    all_labels = [l for l, _ in fs.PMU_LINES]

    noisy, _ = fs.apply_noise_to_raw(raw, all_labels, sm_ids, NOISE_SEED[branch])
    feats = B.compute_features(noisy, B.TARGET)

    dist  = pd.DataFrame(np.nan, index=raw.index, columns=[f"d_{a}_{b}_km" for a, b in B.PAIRS])
    resid = pd.DataFrame(np.nan, index=raw.index, columns=[f"resid_{a}_{b}_km" for a, b in B.PAIRS])
    truth = np.full(len(raw), np.nan)
    lat   = np.full(len(raw), np.nan)
    if branch == "Faulty":
        akm = pd.to_numeric(raw["chain_attach_km"], errors="coerce").to_numpy()
        for pi, (a, b) in enumerate(B.PAIRS):
            lo, hi = BOUNDS[(a, b)]
            sel = (~np.isnan(akm)) & ((akm >= lo) if pi == 0 else (akm > lo)) & (akm <= hi)
            if not sel.any():
                continue
            km, R, X = B.cum_profile(PATHS[(a, b)]); Zt = R[-1] + 1j*X[-1]
            sub = noisy.loc[sel]
            Va, Ia = B.seq1(sub, a, "V"), B.seq1(sub, a, "I")
            Vb, Ib = B.seq1(sub, b, "V"), B.seq1(sub, b, "I")
            den = Ia + Ib; bad = np.abs(den) < 1e-6
            Za = np.where(bad, np.nan, (Va - Vb + Zt*Ib) / np.where(bad, 1.0, den))
            dist.loc[sel, f"d_{a}_{b}_km"] = B.x_to_km(np.imag(Za), km, X)
            z_avg = Zt / km[-1] if km[-1] > 0 else np.nan
            resid.loc[sel, f"resid_{a}_{b}_km"] = np.imag(Za / z_avg)
            truth[sel] = akm[sel] - lo
        fl = raw["fault_line"].values; ff = pd.to_numeric(raw["fault_frac"], errors="coerce").values
        latv = np.array([RUN_FN(l, f) for l, f in zip(fl, ff)])
        lat = np.where(np.isnan(truth), np.nan, latv)
    true_path = truth + lat

    sm_base = np.zeros((len(raw), len(sm_ids)), dtype=float)
    if branch == "Faulty":
        idx = {s: j for j, s in enumerate(sm_ids)}
        lc = pd.read_csv(os.path.join(d, "lateral_currents.csv")).set_index("fault_id").reindex(raw["fault_id"].values)
        for ln, rate in RATINGS.items():
            blown = pd.to_numeric(lc[ln], errors="coerce").to_numpy() > MELT_X*rate
            cols = [idx[s] for s in DOWNSTREAM.get(ln, []) if s in idx]
            if cols:
                sm_base[np.ix_(blown, cols)] = 1.0

    bad = ~raw["converged"].astype(bool).values
    feats.iloc[bad, :] = np.nan; dist.iloc[bad, :] = np.nan; resid.iloc[bad, :] = np.nan
    truth[bad] = np.nan; lat[bad] = np.nan; true_path[bad] = np.nan; sm_base[bad, :] = np.nan
    return dict(meta=raw[CANON].reset_index(drop=True), feats=feats.reset_index(drop=True),
                dist=dist.reset_index(drop=True), resid=resid.reset_index(drop=True),
                truth=truth, lat=lat, true_path=true_path, sm_base=sm_base, sm_ids=sm_ids)


def write(branch, variant, p):
    labels = pd.DataFrame({"true_dist_km": p["truth"], "lateral_run_km": p["lat"],
                           "true_path_km": p["true_path"]})
    parts = [p["meta"], p["feats"], p["dist"], p["resid"], labels]
    if variant == "050pct":
        rng = np.random.default_rng(DROP_PCT*1000 + (1 if branch == "Faulty" else 2))
        sm = p["sm_base"].copy()
        sm[rng.random(sm.shape) < DROP_PCT/100.0] = np.nan
        parts.append(pd.DataFrame(sm, columns=[f"{s}_outage" for s in p["sm_ids"]]))
    # "noSM": append nothing -- SM columns absent entirely
    full = pd.concat([x.reset_index(drop=True) for x in parts], axis=1)
    out = os.path.join(BASE, f"{N_DG}DG", branch, variant)
    os.makedirs(out, exist_ok=True)
    full.to_csv(os.path.join(out, "results.csv"), index=False)
    n_sm = sum(1 for c in full.columns if c.endswith("_outage"))
    print(f"  {branch:6} {variant:7}: {len(full)} rows x {len(full.columns)} cols  ({n_sm} SM cols)", flush=True)


if __name__ == "__main__":
    for branch in ("Faulty", "Clean"):
        p = prep(branch)
        for variant in ("noSM", "050pct"):
            write(branch, variant, p)
    print("DONE")
