"""
build_electrical_dataset.py
===========================
Builds the 7-PMU ELECTRICALLY SEPARATED feature datasets (E1..E7, equal |Z1| spacing,
electrical_deployment.csv), one per DER level, with NO smart meters (removed from the
study 2026-12-02). Also writes meter-free copies of the existing baseline and topology
7-PMU datasets so all three deployments share one feature schema.

Derived from Topology_PMU_Deployment/build_topology_comparison.py. Changes are limited to:
  * deployment inputs: labels E1..E7 (E1 at the substation), pairs from electrical_deployment.csv
  * the PMU set is a TREE (upside-down T), not one chain, so "chain" geometry is generalised:
      monitored tree = union of the analytic-pair paths;  a fault attaches to the monitored
      tree exactly as dgsweep_fault_raw.chain_attach does (on a monitored line -> its own
      position; else climb upstream to the first monitored bus). Position = conductor km
      from E1's measurement bus (= the substation bus), so chain_attach_km = attach km.
      A fault belongs to every pair whose path contains its attach point (start bus
      excluded, except for the root pair). Only the segment E4 -> junction 181918 (line
      174983) is shared, by (E4,E5) and (E4,E7); both analytic columns are filled there and
      the per-section truth (attach km - km of E4) is the same for both.
  * smart meters removed: no smz_* / sm_fired columns, no dropout dimension
Unchanged: events, raw simulation, 31 features per PMU (B.compute_features), analytic
d_/resid_ formula, noise model and CT rule, fuses/TCC (only fed the meters; not used now),
zone_equal (16 equal-length zones), meta/label columns, sub_dist_km.

Noise: E channels are noised by their own call of fs.apply_noise_to_raw
(NOISE_SEED_E = 10200, declared before any results were seen); the baseline stream
(seed 10000) and topology stream (10100) are untouched.

Checks (abort on failure):
  1. baseline columns + lateral currents of the new raw == raw_both_{d}DG.csv (topology run)
     and == shipped Fuse2Level raw (string-identical)
  2. E2 raw columns == T4 raw columns, E4 == T1 (same mount line + terminal in both runs)
  3. meter-free baseline/topology copies are identical across all 5 dropout files
     (the dropout only ever touched meter columns)

Out: PMU_dataset_v2/Electrical_Comparison/datasets/{dep}/results_{dep}_7PMU_{d}DG.csv

--loaded: builds the LOADED-feeder version (electrical_loaded_deployment.csv; E7 at 181894 on
line 174957 instead of the unloaded stub) as deployment "electrical_loaded". Extra check:
E1..E6 raw channels identical to the first electrical run (same lines, same terminals).
The meter-free baseline/topology copies are only written by the default run.
"""
import os, sys, csv
sys.path.insert(0, r"C:\EPRI_Ckt7_DER_Project")
sys.path.insert(0, r"C:\EPRI_Ckt7_DER_Project\Topology_PMU_Deployment")
import numpy as np
import pandas as pd
import advanced_pmu_fault_simulation as fs
import build_complete_eq16 as E          # imports build_pmu_2_4_8_11_nodg -> patches CT ratings
import build_pmu_2_4_8_11_nodg as B
from add_path_distance import topology as apd_topology, make_lateral_run
from build_topology_comparison import load_geometry, bfs_path, upstream_end, sub_dist

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
CMP = os.path.join(ROOT, "Electrical_Comparison")
RAWDIR = os.path.join(CMP, "raw")
OUTDIR = os.path.join(CMP, "datasets")
TOPO_RAW = os.path.join(ROOT, "Topology_Comparison", "raw", "raw_both_{d}DG.csv")
TOPO_LAT = os.path.join(ROOT, "Topology_Comparison", "raw", "lateral_currents_{d}DG.csv")
SHIPPED_RAW = os.path.join(ROOT, "Fuse2Level", "{d}DG", "Faulty", "raw", "results.csv")
OLD_DS = os.path.join(ROOT, "Topology_Comparison", "datasets", "{dep}", "results_{dep}_7PMU_{d}DG_{dp}pct.csv")

NOISE_SEED_E = 10200                 # electrical channels, separate stream
DGS, DROPS = E.DGS, E.DROPS

LOADED = "--loaded" in sys.argv
DEP = "electrical_loaded" if LOADED else "electrical"
EL = list(csv.DictReader(open(os.path.join(HERE, f"{DEP}_deployment.csv"))))
EL.sort(key=lambda r: int(r["chain_pos"]))
E_LABELS = [r["label"] for r in EL]
E_PAIRS = [(r["parent"], r["label"]) for r in EL if r["parent"]]
fs.CT_RATINGS.update({r["label"]: float(r["ct"]) for r in EL})
SPEC = dict(labels=E_LABELS, pairs=E_PAIRS, root=E_LABELS[0])


def meas_bus(G, lbl):
    """Upstream terminal bus of the mount line (where dgsweep_fault_raw measures)."""
    r = next(r for r in EL if r["label"] == lbl); m = G["meta"][r["mount_line"].upper()]
    up = m["b1"] if r["bus1_is_upstream"] == "True" else m["b2"]
    assert G["parent"][r["bus"].upper()][0] == up, f"{lbl}: measured bus is not upstream"
    return up


def tree_geometry(G, spec):
    """Tree analogue of build_topology_comparison.chain_geometry."""
    MB = {l: meas_bus(G, l) for l in spec["labels"]}
    root = MB[spec["root"]]
    assert root == G["sub"], "E1 must measure at the substation bus"
    km_at, info, members, paths = {root: 0.0}, {}, {}, {}
    for a, b in spec["pairs"]:
        segs = bfs_path(G, MB[a], MB[b]); k = G["subkm"][MB[a]]
        mb, ml = set(), set()
        for u, nm, v in segs:
            assert G["parent"][v] == (u, nm), f"pair {a}-{b} path is not downstream-directed"
            info[nm] = (u, k, G["meta"][nm]["L"]); ml.add(nm)
            k += G["meta"][nm]["L"]/1000.0; km_at[v] = k; mb.add(v)
        if MB[a] == root:
            mb.add(root)
        members[(a, b)] = (mb, ml)
        paths[(a, b)] = [(G["meta"][nm]["L"], G["meta"][nm]["r1"], G["meta"][nm]["x1"]) for _, nm, _ in segs]
    for v, k in km_at.items():
        assert abs(k - G["subkm"][v]) < 1e-9
    pos = {l: km_at[MB[l]] for l in spec["labels"]}

    def attach(nm, frac):
        """-> (attach km, on-tree flag, attach key: ('L', line) or ('B', bus))."""
        nm = str(nm).upper(); d = G["meta"][nm]
        if nm in info:
            bus_a, km_a, L = info[nm]
            along = frac if d["b1"] == bus_a else (1.0 - frac)
            return km_a + along*L/1000.0, 1, ("L", nm)
        up, _ = upstream_end(G, nm); x = up
        while x is not None and x not in km_at:
            pr = G["parent"].get(x); x = pr[0] if pr else None
        return (np.nan, 0, None) if x is None else (km_at[x], 0, ("B", x))

    def sections(key):
        if key is None:
            return []
        kind, v = key
        return [p for p, (mb, ml) in members.items() if (v in ml if kind == "L" else v in mb)]

    am, ap, _, _ = apd_topology()
    run_fn = make_lateral_run(am, ap, km_at, set(info))
    return dict(MB=MB, km_at=km_at, paths=paths, pos=pos, attach=attach, sections=sections, run=run_fn)


def prep_tree(raw, noisy, spec, TG, lz, att):
    """build_topology_comparison.prep (PMU part) with tree section assignment, no meters."""
    labels, pairs = spec["labels"], spec["pairs"]
    feats = B.compute_features(noisy, labels)
    raw = raw.copy()
    akm = np.array([a for a, _, _ in att]); keys = [k for _, _, k in att]
    raw["chain_attach_km"] = akm
    raw["fault_on_chain"] = np.array([o for _, o, _ in att])
    secs = [TG["sections"](k) for k in keys]
    dist = pd.DataFrame(np.nan, index=raw.index, columns=[f"d_{a}_{b}_km" for a, b in pairs])
    resid = pd.DataFrame(np.nan, index=raw.index, columns=[f"resid_{a}_{b}_km" for a, b in pairs])
    truth = np.full(len(raw), np.nan)
    for (a, b) in pairs:
        sel = np.array([(a, b) in s for s in secs])
        if not sel.any():
            continue
        km, R, X = B.cum_profile(TG["paths"][(a, b)]); Zt = R[-1] + 1j*X[-1]
        sub = noisy.loc[sel]
        Va, Ia = B.seq1(sub, a, "V"), B.seq1(sub, a, "I")
        Vb, Ib = B.seq1(sub, b, "V"), B.seq1(sub, b, "I")
        den = Ia + Ib; bad = np.abs(den) < 1e-6
        Za = np.where(bad, np.nan, (Va - Vb + Zt*Ib)/np.where(bad, 1.0, den))
        dist.loc[sel, f"d_{a}_{b}_km"] = B.x_to_km(np.imag(Za), km, X)
        z_avg = Zt/km[-1] if km[-1] > 0 else np.nan
        resid.loc[sel, f"resid_{a}_{b}_km"] = np.imag(Za/z_avg)
        t = akm[sel] - TG["pos"][a]
        prev = truth[sel]
        assert np.all(np.isnan(prev) | np.isclose(prev, t)), "shared segment gives different truth"
        truth[sel] = t
    fl = raw["fault_line"].values
    ff = pd.to_numeric(raw["fault_frac"], errors="coerce").values
    latv = np.array([TG["run"](l, f) for l, f in zip(fl, ff)])
    lat = np.where(np.isnan(truth), np.nan, latv)
    sec_lbl = np.array(["|".join(f"{a}-{b}" for a, b in s) if s else "" for s in secs], dtype=object)

    bad = ~raw["converged"].astype(bool).values
    feats.iloc[bad, :] = np.nan; dist.iloc[bad, :] = np.nan; resid.iloc[bad, :] = np.nan
    truth[bad] = np.nan; lat[bad] = np.nan
    meta = raw[E.CANON].reset_index(drop=True)
    meta["zone_equal"] = meta["fault_line"].astype(str).str.upper().map(lz)
    return dict(meta=meta, feats=feats.reset_index(drop=True), dist=dist.reset_index(drop=True),
                resid=resid.reset_index(drop=True), truth=truth, lat=lat, bad=bad, sec=sec_lbl)


def assemble_nosm(p, subd):
    lab = pd.DataFrame({"true_dist_km": p["truth"], "lateral_run_km": p["lat"],
                        "true_path_km": p["truth"] + p["lat"],
                        "sub_dist_km": np.where(p["bad"], np.nan, subd)})
    full = pd.concat([p["meta"], p["feats"], p["dist"], p["resid"], lab], axis=1)
    return full[full["zone_equal"].notna()].reset_index(drop=True)


def drop_sm(df):
    return df[[c for c in df.columns if not c.startswith("smz_") and c != "sm_fired"]]


def die(msg):
    sys.exit(f"ABORT: {msg}")


if __name__ == "__main__":
    lz = E.equal_zone_map()
    G = load_geometry()
    TG = tree_geometry(G, SPEC)
    print("electrical labels:", E_LABELS)
    print("   meas bus:", TG["MB"])
    print("   km from substation (meas bus):", {l: round(v, 3) for l, v in TG["pos"].items()})
    print("   pairs:", E_PAIRS)
    for dep in (DEP, "baseline", "topology"):
        os.makedirs(os.path.join(OUTDIR, dep), exist_ok=True)

    for d in DGS:
        rawp = os.path.join(RAWDIR, f"raw_{DEP}_{d}DG.csv")
        latp = os.path.join(RAWDIR, f"lateral_currents_{DEP}_{d}DG.csv")
        raw = pd.read_csv(rawp, low_memory=False)
        if len(raw) != 2000:
            die(f"{d}DG: {len(raw)} events, expected 2000")
        # ---- check 1: baseline columns / lateral currents identical to topology run + shipped ----
        new_s = pd.read_csv(rawp, dtype=str)
        for name, ref in (("topology run", TOPO_RAW), ("shipped Fuse2Level", SHIPPED_RAW)):
            old = pd.read_csv(ref.format(d=d), dtype=str)
            base_cols = [c for c in old.columns if not any(c.startswith(f"{p}_T") for p in ("pre", "flt"))]
            if not new_s[base_cols].equals(old[base_cols]):
                die(f"{d}DG: baseline columns differ from {name} raw")
            if name == "topology run":
                # ---- check 2: E2 == T4, E4 == T1 (same mount line, same terminal) ----
                for e_l, t_l in (("E2", "T4"), ("E4", "T1")):
                    ec = [c for c in new_s.columns if c.startswith((f"pre_{e_l}_", f"flt_{e_l}_"))]
                    tc = [c.replace(f"_{e_l}_", f"_{t_l}_") for c in ec]
                    if not (len(ec) == 12*2 and new_s[ec].values.tolist() == old[tc].values.tolist()):
                        die(f"{d}DG: {e_l} raw columns differ from {t_l}")
        if LOADED:
            v1 = pd.read_csv(os.path.join(RAWDIR, f"raw_electrical_{d}DG.csv"), dtype=str)
            ec = [c for c in v1.columns if any(c.startswith(f"{p}_E{k}_") for k in range(1, 7) for p in ("pre", "flt"))]
            if len(ec) != 6*24 or not new_s[ec].equals(v1[ec]):
                die(f"{d}DG: E1..E6 raw channels differ from the first electrical run")
            print(f"{d}DG  CHECK 2b ok: E1..E6 raw channels identical to the first electrical run")
            del v1
        lat_new = pd.read_csv(latp, dtype=str)
        for ref in (TOPO_LAT, SHIPPED_RAW.replace(os.path.join("raw", "results.csv"), "lateral_currents.csv")):
            if not lat_new.equals(pd.read_csv(ref.format(d=d), dtype=str)):
                die(f"{d}DG: lateral currents differ from {ref.format(d=d)}")
        del new_s, old, lat_new
        print(f"\n{d}DG  CHECK 1 ok: 2000 events; baseline columns + lateral currents identical to "
              f"topology run and shipped Fuse2Level raw")
        print(f"{d}DG  CHECK 2 ok: E2 == T4 and E4 == T1 raw channels")

        noisy, _ = fs.apply_noise_to_raw(raw, E_LABELS, [], NOISE_SEED_E)
        ff = pd.to_numeric(raw["fault_frac"], errors="coerce").to_numpy()
        subd = np.array([sub_dist(G, l, f) for l, f in zip(raw["fault_line"], ff)])
        att = [TG["attach"](l, f) for l, f in zip(raw["fault_line"], ff)]
        p = prep_tree(raw, noisy, SPEC, TG, lz, att)
        full = assemble_nosm(p, subd)
        fn = os.path.join(OUTDIR, DEP, f"results_{DEP}_7PMU_{d}DG.csv")
        full.to_csv(fn, index=False)
        sec = pd.Series(p["sec"][p["meta"]["zone_equal"].notna().to_numpy()])
        n_sec = int(np.isfinite(full["true_dist_km"]).sum())
        n_an = int(full[[c for c in full.columns if c.startswith("d_")]].notna().any(axis=1).sum())
        print(f"{d}DG  {DEP} {len(full)} rows x {full.shape[1]} cols | per-section target n={n_sec}"
              f" | analytic n={n_an} | converged {int(full['converged'].astype(bool).sum())}")
        print("      events per section:", sec.value_counts().to_dict())

        # ---- meter-free copies of the existing baseline / topology datasets ----
        for dep in (() if LOADED else ("baseline", "topology")):
            ref = drop_sm(pd.read_csv(OLD_DS.format(dep=dep, d=d, dp=DROPS[0]), dtype=str))
            for dp in DROPS[1:]:
                if not drop_sm(pd.read_csv(OLD_DS.format(dep=dep, d=d, dp=dp), dtype=str)).equals(ref):
                    die(f"{dep} {d}DG: non-meter columns differ between dropout files")
            ref.to_csv(os.path.join(OUTDIR, dep, f"results_{dep}_7PMU_{d}DG.csv"), index=False)
            print(f"{d}DG  {dep:<10} meter-free copy {ref.shape[0]} rows x {ref.shape[1]} cols "
                  f"(CHECK 3 ok: identical across {len(DROPS)} dropout files)")
    print(f"\nDONE -> {OUTDIR}")
