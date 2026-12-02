"""Sort every column in the Final data set into its bin. Fails loudly on anything unclassified."""
import re, glob, os
import pandas as pd

ROOT = "/Users/theolodge/Documents/Research/Olt-Theo-Research/Realistic_Simulation/PMU_dataset_v2/Final data set"

# union of columns across every PMU config (8PMU is the superset, but check all)
allcols, percfg = set(), {}
for n in [1, 2, 3, 4, 6, 8]:
    c = list(pd.read_csv(f"{ROOT}/{n}PMU/3DG/050pct/results.csv", nrows=0).columns)
    percfg[n] = c
    allcols |= set(c)
print(f"union of columns across all 6 configs: {len(allcols)}")
print(f"per-config widths: " + ", ".join(f"{n}PMU={len(percfg[n])}" for n in percfg))
print()

RULES = [
    # (bin, reason, predicate)
    ("1-FEATURE / pmu",     "micro-PMU measurement, C37.118-reportable",
     lambda c: re.match(r"^PMU\d+_", c)),
    ("1-FEATURE / meter",   "smart-meter protection-group aggregate (Stage 6 experiment)",
     lambda c: c.startswith("smz_") or c == "sm_fired"),
    ("2-TARGET",            "prediction target or direct ground truth",
     lambda c: c in {"zone", "zone_equal", "true_dist_km", "true_path_km",
                     "lateral_run_km", "fault_line", "fault_frac", "fault_type"}),
    ("3-SIM BOOKKEEPING",   "simulator input or artefact; no field referent",
     lambda c: c in {"r_ground", "r_phase", "impedance_type", "converged",
                     "chain_attach_km", "fault_on_chain", "fault_id"}
               or c.startswith("load_") or c.startswith("cap_")),
    ("4-BASELINE (reserved)", "analytic estimate: PMU-derived but reserved as comparator",
     lambda c: re.match(r"^(d|resid)_PMU\d+_PMU\d+_km$", c)),
]

bins, reasons, unclassified = {}, {}, []
for c in sorted(allcols):
    for b, why, pred in RULES:
        if pred(c):
            bins.setdefault(b, []).append(c)
            reasons[b] = why
            break
    else:
        unclassified.append(c)

for b in sorted(bins):
    cols = bins[b]
    print(f"### {b}  —  {len(cols)} columns")
    print(f"    {reasons[b]}")
    if len(cols) <= 30:
        for c in cols:
            print(f"      {c}")
    else:
        pat = sorted({re.sub(r"\d+", "#", c) for c in cols})
        print(f"      ({len(cols)} cols, {len(pat)} distinct patterns)")
        for p in pat:
            n = sum(1 for c in cols if re.sub(r"\d+", "#", c) == p)
            print(f"      {p:26s} x{n}")
    print()

print("=" * 62)
if unclassified:
    print(f"!! UNCLASSIFIED — {len(unclassified)} columns need a decision:")
    for c in unclassified:
        print(f"   {c}")
else:
    print("OK — every column classified, none left over.")

# what actually reaches the model under each option
print()
for n in [1, 4, 8]:
    cols = percfg[n]
    pmu = [c for c in cols if re.match(r"^PMU\d+_", c)]
    ids = sorted({int(re.match(r"^PMU(\d+)_", c).group(1)) for c in pmu})
    twelve = [f"PMU{i}_{q}" for i in ids
              for q in ["V0", "V1", "V2", "I0", "I1", "I2",
                        "dV0_mag", "dV1_mag", "dV2_mag", "dI0_mag", "dI1_mag", "dI2_mag"]]
    phase = [f"PMU{i}_{q}" for i in ids for q in ["Ia", "Ib", "Ic", "Va", "Vb", "Vc"]]
    meter = [c for c in cols if c.startswith("smz_") or c == "sm_fired"]
    missing = [c for c in twelve + phase if c not in cols]
    print(f"{n}PMU  total={len(cols):3d} | (a) 12-feat={len(twelve):3d} | "
          f"(b) +per-phase={len(twelve)+len(phase):3d} | (c) all-PMU={len(pmu):3d} | "
          f"meters={len(meter)} | missing={len(missing)}")
