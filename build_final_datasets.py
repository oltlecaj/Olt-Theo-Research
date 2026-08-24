"""
build_final_datasets.py
=======================
FINAL dataset build: 4 / 6 / 8 PMUs x 0 / 1 / 2 / 3 DG, on the corrected setup.

What "corrected setup" means vs the earlier DGsweep_* datasets:
  * 2-level lateral protection: 48 fuses (20 laterals + 28 sub-laterals), all
    sized 2.5 x lateral peak load, rounded up to standard EEI-NEMA T-links,
    with the upstream link raised where parent/child selectivity was tighter
    than 2:1.
  * TIME-BASED fuse operation from the TCC curve: a fuse operates only if it
    melts before the fault is cleared. The old "I > 2 x rating" rule ignored
    time and produced ~74% phantom operations (DG backfeed at ~5x rating needs
    ~2 s to melt, but the fault clears in 0.5 s).
  * IEEE 1547 DG trip: DG-path fuses only get 0.16 s of backfeed.
  * Smart meters grouped into SM ZONES (fuse protection groups) instead of 867
    raw columns. Every meter behind a fuse goes dark together, so the group
    carries one bit; 867 columns was the same information duplicated, and it
    demonstrably diluted the model.

Two "zone" concepts, kept distinct in the output:
  fault zone -> column `zone`     (19 trunk sections; the prediction target)
  SM zone    -> columns `smz_*`   (49 protection groups; a feature grouping)

Per SM zone we emit nrep / ndark / frac. The plain outage bit is derivable as
(ndark > 0), so this encoding is a superset of the consolidated one.

Layout: PMU_dataset_v2/Final/{npmu}PMU/{ndg}DG/{dpct}pct/results.csv
"""
import os, sys, csv, json
import numpy as np
import pandas as pd
import advanced_pmu_fault_simulation as fs
import build_pmu_2_4_8_11_nodg as B
from add_path_distance import topology, make_lateral_run

PMU_SETS = {
    4: (["PMU2","PMU4","PMU8","PMU11"],
        [("PMU2","PMU4"), ("PMU4","PMU8"), ("PMU8","PMU11")]),
    6: (["PMU2","PMU4","PMU5","PMU8","PMU11","PMU18"],
        [("PMU2","PMU4"), ("PMU4","PMU5"), ("PMU5","PMU8"), ("PMU8","PMU11")]),
    8: (["PMU2","PMU4","PMU5","PMU8","PMU9","PMU11","PMU17","PMU18"],
        [("PMU2","PMU4"), ("PMU4","PMU5"), ("PMU5","PMU8"), ("PMU8","PMU9"), ("PMU9","PMU11")]),
}
ROOT    = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
SRCROOT = os.path.join(ROOT, "Fuse2Level")
OUTROOT = os.path.join(ROOT, "Final")
FUSECSV = r"C:\EPRI_Ckt7_DER_Project\fuse_sizing_2level.csv"
CANON = ["fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
         "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
         "chain_attach_km","fault_on_chain","converged"]
DROPS = [10, 20, 50, 80]
NOISE_SEED = 10000

TCC_C = np.array([2, 2.1, 3, 4, 6, 22, 50])
TCC_T = np.array([300, 100, 10.1, 4, 1.4, 0.1, 0.02])
T_CLEAR, T_1547 = 0.5, 0.16
DG_FUSES = {"175038", "255473"}

RATINGS = {r["line"].upper(): float(r["link"]) for r in csv.DictReader(open(FUSECSV))}
ZONES   = json.load(open(r"C:\EPRI_Ckt7_DER_Project\sm_zones_2level.json"))
PARENT  = json.load(open(r"C:\EPRI_Ckt7_DER_Project\sm_zone_parent.json"))


def melt_time(cur, rating):
    c = np.asarray(cur, float)/rating
    o = np.full(c.shape, np.inf)
    m = np.isfinite(c) & (c >= TCC_C[0])
    o[m] = np.exp(np.interp(np.log(c[m]), np.log(TCC_C), np.log(TCC_T)))
    return o

def ancestors(f):
    out, x = [], f
    while x:
        out.append(x); x = PARENT.get(x)
    return out


def prep(npmu, ndg, geom_cache):
    B.TARGET, B.PAIRS = PMU_SETS[npmu]
    PATHS, KM_AT, _, BUS1 = geom_cache
    BOUNDS = {(a, b): (KM_AT[BUS1[a]], KM_AT[BUS1[b]]) for a, b in B.PAIRS}

    src = os.path.join(SRCROOT, f"{ndg}DG", "Faulty")
    raw = pd.read_csv(os.path.join(src, "raw", "results.csv"), low_memory=False)
    if "sample_id" in raw.columns:
        raw = raw.rename(columns={"sample_id": "fault_id"})
    for c in CANON:
        if c not in raw.columns:
            raw[c] = np.nan
    sm_ids = [c[4:] for c in raw.columns if c.startswith("pre_SM")]
    noisy, _ = fs.apply_noise_to_raw(raw, [l for l, _ in fs.PMU_LINES], sm_ids, NOISE_SEED)
    feats = B.compute_features(noisy, B.TARGET)

    dist  = pd.DataFrame(np.nan, index=raw.index, columns=[f"d_{a}_{b}_km" for a, b in B.PAIRS])
    resid = pd.DataFrame(np.nan, index=raw.index, columns=[f"resid_{a}_{b}_km" for a, b in B.PAIRS])
    truth = np.full(len(raw), np.nan)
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

    lc = pd.read_csv(os.path.join(src, "lateral_currents.csv")).set_index("fault_id").reindex(raw["fault_id"].values)
    blown = {}
    for ln, rate in RATINGS.items():
        if ln in lc.columns:
            lim = min(T_CLEAR, T_1547) if ln in DG_FUSES else T_CLEAR
            blown[ln] = melt_time(pd.to_numeric(lc[ln], errors="coerce").to_numpy(), rate) < lim
        else:
            blown[ln] = np.zeros(len(raw), bool)

    idx = {s: j for j, s in enumerate(sm_ids)}
    dark = np.zeros((len(raw), len(sm_ids)), bool)
    zcols = {}
    for z, members in ZONES.items():
        cols = [idx[s] for s in members if s in idx]
        if not cols:
            continue
        zcols[z] = cols
        if z == "UNFUSED":
            continue
        chain = [f for f in ancestors(z) if f in blown]
        if chain:
            kill = np.logical_or.reduce([blown[f] for f in chain])
            dark[np.ix_(kill, cols)] = True

    bad = ~raw["converged"].astype(bool).values
    feats.iloc[bad, :] = np.nan; dist.iloc[bad, :] = np.nan; resid.iloc[bad, :] = np.nan
    truth[bad] = np.nan; lat[bad] = np.nan
    return dict(meta=raw[CANON].reset_index(drop=True), feats=feats.reset_index(drop=True),
                dist=dist.reset_index(drop=True), resid=resid.reset_index(drop=True),
                truth=truth, lat=lat, dark=dark, zcols=zcols, bad=bad, n=len(raw))


def write(p, npmu, ndg, dpct):
    rng = np.random.default_rng(dpct*1000 + 1)
    rep = rng.random(p["dark"].shape) >= dpct/100.0
    cols = {}
    for z, idx in sorted(p["zcols"].items()):
        r = rep[:, idx]; d = p["dark"][:, idx] & r
        nrep = r.sum(1).astype(float); ndark = d.sum(1).astype(float)
        cols[f"smz_{z}_nrep"] = nrep
        cols[f"smz_{z}_ndark"] = ndark
        with np.errstate(invalid="ignore"):
            cols[f"smz_{z}_frac"] = np.where(nrep > 0, ndark/np.maximum(nrep, 1), np.nan)
    sm = pd.DataFrame(cols); sm.iloc[p["bad"], :] = np.nan
    labels = pd.DataFrame({"true_dist_km": p["truth"], "lateral_run_km": p["lat"],
                           "true_path_km": p["truth"] + p["lat"]})
    full = pd.concat([x.reset_index(drop=True) for x in
                      (p["meta"], p["feats"], p["dist"], p["resid"], labels, sm)], axis=1)
    out = os.path.join(OUTROOT, f"{npmu}PMU", f"{ndg}DG", f"{dpct:03d}pct")
    os.makedirs(out, exist_ok=True)
    full.to_csv(os.path.join(out, "results.csv"), index=False)
    return len(full.columns)


if __name__ == "__main__":
    print("building geometry...")
    # Geometry must cover EVERY pair used by any PMU set, not just the 8-PMU
    # one: the 4-PMU set spans PMU4->PMU8 directly, a pair the 8-PMU set splits
    # at PMU5. Build the union once and reuse it for all sets.
    B.TARGET = sorted({p for lbls, _ in PMU_SETS.values() for p in lbls},
                      key=lambda s: int(s[3:]))
    B.PAIRS = sorted({pr for _, prs in PMU_SETS.values() for pr in prs})
    geom = B.build_geometry()
    _m, _p, _k, _c = topology()
    RUN_FN = make_lateral_run(_m, _p, _k, _c)
    for npmu in (4, 6, 8):
        for ndg in (0, 1, 2, 3):
            src = os.path.join(SRCROOT, f"{ndg}DG", "Faulty", "raw", "results.csv")
            if not os.path.exists(src):
                print(f"  {npmu}PMU {ndg}DG: SKIP (no raw yet)"); continue
            p = prep(npmu, ndg, geom)
            nc = 0
            for d in DROPS:
                nc = write(p, npmu, ndg, d)
            print(f"  {npmu}PMU {ndg}DG: {p['n']} rows x {nc} cols  -> {len(DROPS)} dropout levels", flush=True)
    print("DONE")
