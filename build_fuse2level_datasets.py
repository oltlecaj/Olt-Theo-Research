"""
build_fuse2level_datasets.py
============================
Two datasets on the 2-level fuse scheme (48 fuses), 8 PMUs, 3 DG, 50% meter
dropout. Identical in every column except how the smart meters are encoded.

  A_zonecounts/  per SM ZONE: n_reporting, n_dark, frac_dark
                 (keeps how much of the group survived dropout)
  B_consolidated/ per SM ZONE: ONE outage bit
                 1 = the zone reported an outage, 0 = reported and is powered,
                 blank = no meter in that zone survived dropout (unobserved)

Terminology -- two different things called "zone":
  FAULT zone (1..19) : trunk line section; a PREDICTION TARGET, never a feature.
  SM zone            : a fuse protection group (meters whose nearest upstream
                       fuse is that fuse); a FEATURE grouping. Disjoint.

Meter darkness respects fuse NESTING: a meter goes dark if its own zone's fuse
operated OR any ANCESTOR fuse did (a parent lateral fuse de-energises every
sub-lateral below it).

Everything else matches the earlier SMtest builds: same PMU feature set, same
two-ended distance + Im(d) residual, same labels.

Layout:
  PMU_dataset_v2/Fuse2Level/3DG/{A_zonecounts,B_consolidated}/results.csv
"""
import os, csv, json
import numpy as np
import pandas as pd
import advanced_pmu_fault_simulation as fs
import build_pmu_2_4_8_11_nodg as B
from add_path_distance import topology, make_lateral_run

B.TARGET = ["PMU2", "PMU4", "PMU5", "PMU8", "PMU9", "PMU11", "PMU17", "PMU18"]
B.PAIRS  = [("PMU2", "PMU4"), ("PMU4", "PMU5"), ("PMU5", "PMU8"),
            ("PMU8", "PMU9"), ("PMU9", "PMU11")]

ROOT    = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
SRC     = os.path.join(ROOT, "Fuse2Level", "3DG", "Faulty")
OUTBASE = os.path.join(ROOT, "Fuse2Level", "3DG")
FUSECSV = r"C:\EPRI_Ckt7_DER_Project\fuse_sizing_2level.csv"
ZONEJSON= r"C:\EPRI_Ckt7_DER_Project\sm_zones_2level.json"
PARJSON = r"C:\EPRI_Ckt7_DER_Project\sm_zone_parent.json"
CANON = ["fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
         "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
         "chain_attach_km","fault_on_chain","converged"]
DROP_PCT = 50
NOISE_SEED = 10000

# ---- TIME-BASED fuse operation (replaces the crude "I > 2 x rating") --------
# A fuse melts only if its TCC melt time at the observed current is shorter
# than how long that current actually flows. Ignoring time made DG backfeed
# (~5x rating -> ~2 s to melt) look like a fuse operation, when the fault is
# long cleared by then; genuine fault current (20-40x rating) melts in 0.03-
# 0.11 s and does operate.
TCC_C = np.array([2, 2.1, 3, 4, 6, 22, 50])          # multiples of rating
TCC_T = np.array([300, 100, 10.1, 4, 1.4, 0.1, 0.02])  # melt time, seconds
T_CLEAR = 0.5     # substation/feeder relay clears the fault (s)
T_1547  = 0.16    # IEEE 1547 DG trip on abnormal voltage (s) -- Cat I, V<0.5pu
DG_FUSES = {"175038", "255473"}   # fuses in a DG's outflow path (see dg_path)

def melt_time(cur, rating):
    """Seconds for this link to melt at `cur`; inf below minimum melting current."""
    c = np.asarray(cur, dtype=float) / rating
    out = np.full(c.shape, np.inf)
    m = np.isfinite(c) & (c >= TCC_C[0])
    out[m] = np.exp(np.interp(np.log(c[m]), np.log(TCC_C), np.log(TCC_T)))
    return out

def operates(cur, rating, line):
    """Fuse operates iff it melts before the current stops flowing."""
    # DG backfeed only persists until the DG trips per IEEE 1547
    limit = min(T_CLEAR, T_1547) if line in DG_FUSES else T_CLEAR
    return melt_time(cur, rating) < limit

RATINGS = {r["line"].upper(): float(r["link"]) for r in csv.DictReader(open(FUSECSV))}
ZONES   = json.load(open(ZONEJSON))          # fuse_line -> [meter ids]  (+ "UNFUSED")
PARENT  = json.load(open(PARJSON))           # fuse_line -> parent fuse_line or null

def ancestors(f):
    """f plus every fuse upstream of it (a parent operating kills the child too)."""
    out, x = [], f
    while x:
        out.append(x); x = PARENT.get(x)
    return out

print("building geometry...")
PATHS, KM_AT, PARENT_T, BUS1 = B.build_geometry()
_m, _p, _k, _c = topology()
RUN_FN = make_lateral_run(_m, _p, _k, _c)
BOUNDS = {(a, b): (KM_AT[BUS1[a]], KM_AT[BUS1[b]]) for a, b in B.PAIRS}


def prep():
    raw = pd.read_csv(os.path.join(SRC, "raw", "results.csv"), low_memory=False)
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
    truth = np.full(len(raw), np.nan); lat = np.full(len(raw), np.nan)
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

    # ---- which fuses operated, per event ----
    lc = pd.read_csv(os.path.join(SRC, "lateral_currents.csv")).set_index("fault_id").reindex(raw["fault_id"].values)
    blown = {}
    for ln, rate in RATINGS.items():
        if ln in lc.columns:
            blown[ln] = operates(pd.to_numeric(lc[ln], errors="coerce").to_numpy(), rate, ln)
        else:
            blown[ln] = np.zeros(len(raw), dtype=bool)

    # ---- per-meter dark state, honouring fuse nesting ----
    sm_index = {s: j for j, s in enumerate(sm_ids)}
    dark = np.zeros((len(raw), len(sm_ids)), dtype=bool)
    zone_cols = {}
    for zname, members in ZONES.items():
        cols = [sm_index[s] for s in members if s in sm_index]
        if not cols:
            continue
        zone_cols[zname] = cols
        if zname == "UNFUSED":
            continue                       # no lateral fuse can de-energise these
        chain = [f for f in ancestors(zname) if f in blown]
        if not chain:
            continue
        kill = np.logical_or.reduce([blown[f] for f in chain])
        dark[np.ix_(kill, cols)] = True

    bad = ~raw["converged"].astype(bool).values
    feats.iloc[bad, :] = np.nan; dist.iloc[bad, :] = np.nan; resid.iloc[bad, :] = np.nan
    truth[bad] = np.nan; lat[bad] = np.nan
    return dict(meta=raw[CANON].reset_index(drop=True), feats=feats.reset_index(drop=True),
                dist=dist.reset_index(drop=True), resid=resid.reset_index(drop=True),
                truth=truth, lat=lat, dark=dark, zone_cols=zone_cols, bad=bad,
                n=len(raw), blown=blown)


def write(p, variant):
    rng = np.random.default_rng(DROP_PCT*1000 + 1)
    reporting = rng.random(p["dark"].shape) >= DROP_PCT/100.0     # True = meter reports
    cols = {}
    for zname, idx in sorted(p["zone_cols"].items()):
        rep = reporting[:, idx]; drk = p["dark"][:, idx] & rep
        n_rep = rep.sum(1).astype(float); n_dark = drk.sum(1).astype(float)
        if variant == "A":
            cols[f"smz_{zname}_nrep"] = n_rep
            cols[f"smz_{zname}_ndark"] = n_dark
            with np.errstate(invalid="ignore"):
                cols[f"smz_{zname}_frac"] = np.where(n_rep > 0, n_dark/np.maximum(n_rep, 1), np.nan)
        else:   # B: one bit per SM zone; blank when nothing in the zone reported
            bit = np.where(n_rep > 0, (n_dark > 0).astype(float), np.nan)
            cols[f"smz_{zname}_outage"] = bit
    sm = pd.DataFrame(cols)
    sm.iloc[p["bad"], :] = np.nan
    labels = pd.DataFrame({"true_dist_km": p["truth"], "lateral_run_km": p["lat"],
                           "true_path_km": p["truth"] + p["lat"]})
    full = pd.concat([x.reset_index(drop=True) for x in
                      (p["meta"], p["feats"], p["dist"], p["resid"], labels, sm)], axis=1)
    name = "A_zonecounts" if variant == "A" else "B_consolidated"
    out = os.path.join(OUTBASE, name)
    os.makedirs(out, exist_ok=True)
    full.to_csv(os.path.join(out, "results.csv"), index=False)
    print(f"  {name:16}: {len(full)} rows x {len(full.columns)} cols  "
          f"({sm.shape[1]} SM-zone cols)")
    return full


if __name__ == "__main__":
    p = prep()
    nb = sum(1 for f, v in p["blown"].items() if v.any())
    any_blown = np.logical_or.reduce(list(p["blown"].values()))
    print(f"\nfuses that operate at least once: {nb} / {len(p['blown'])}")
    print(f"events with >=1 fuse operating  : {any_blown.sum()} / {p['n']} ({any_blown.mean()*100:.1f}%)")
    print(f"meters dark (median when any)   : {int(np.median(p['dark'].sum(1)[any_blown]))}")
    print()
    write(p, "A")
    write(p, "B")
    print("\nDONE")
