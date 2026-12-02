"""Establish exactly what is shared across the three dataset axes, and what a split can leak."""
import re, hashlib, itertools
import numpy as np, pandas as pd

R = "/Users/theolodge/Documents/Research/Olt-Theo-Research/Realistic_Simulation/PMU_dataset_v2/Final data set"
P = re.compile(r"^PMU\d+_")

def load(n, dg, pct):
    return pd.read_csv(f"{R}/{n}PMU/{dg}DG/{pct:03d}pct/results.csv", low_memory=False)

def sig(df, cols):
    """stable hash of a column block"""
    v = df[cols].to_numpy(dtype=float)
    return hashlib.md5(np.ascontiguousarray(v)).hexdigest()[:12]

print("=" * 70)
print("AXIS 1 — vary DROPOUT, hold (n_pmu=4, dg=3)")
print("=" * 70)
base = load(4, 3, 10)
pmu = [c for c in base.columns if P.match(c)]
smz = [c for c in base.columns if c.startswith("smz_")]
for pct in [10, 20, 50, 80, 100]:
    d = load(4, 3, pct)
    print(f"  {pct:3d}pct  PMU-block {sig(d,pmu)}   meter-block {sig(d,smz)}   "
          f"sm_fired={int(d.sm_fired.sum()):4d}  zone_equal={sig(d,['zone_equal'])}")

print()
print("=" * 70)
print("AXIS 2 — vary PMU COUNT, hold (dg=3, pct=50). Compare the SHARED PMU2 block.")
print("=" * 70)
p2 = [c for c in load(1, 3, 50).columns if c.startswith("PMU2_")]
for n in [1, 2, 3, 4, 6, 8]:
    d = load(n, 3, 50)
    print(f"  {n}PMU   PMU2-block {sig(d,p2)}   zone_equal={sig(d,['zone_equal'])}   "
          f"true_dist={sig(d,['true_dist_km'])}")

print()
print("=" * 70)
print("AXIS 3 — vary DG, hold (n_pmu=4, pct=50). This is the ONLY axis that changes physics.")
print("=" * 70)
for dg in [0, 1, 2, 3]:
    d = load(4, 3 if False else dg, 50)
    print(f"  {dg}DG    PMU-block {sig(d,pmu)}   zone_equal={sig(d,['zone_equal'])}   "
          f"load_L1={sig(d,['load_L1'])}   sm_fired={int(d.sm_fired.sum()):4d}  "
          f"fault_line={sig(d,['fault_frac'])}")

print()
print("=" * 70)
print("HOW MANY GENUINELY DISTINCT MEASUREMENT ROWS EXIST?")
print("=" * 70)
seen = {}
for n in [1, 2, 3, 4, 6, 8]:
    for dg in [0, 1, 2, 3]:
        for pct in [10, 20, 50, 80, 100]:
            d = load(n, dg, pct)
            cols = [c for c in d.columns if c.startswith("PMU2_")]  # common to every config
            seen.setdefault(sig(d, cols), []).append((n, dg, pct))
print(f"  120 files x 2000 rows            = {120*2000:,} rows on disk")
print(f"  distinct PMU2 measurement blocks = {len(seen)}")
for k, v in sorted(seen.items(), key=lambda t: t[1][0]):
    print(f"    block {k}: appears in {len(v):2d} files -> dg={v[0][1]}")
print(f"  => {len(seen)} x 2000 = {len(seen)*2000:,} unique measurement rows")

print()
print("=" * 70)
print("SPATIAL REUSE — how often does a test fault sit on a line seen in training?")
print("=" * 70)
d = load(4, 3, 50)
print(f"  fault events            : {len(d)}")
print(f"  distinct fault_line     : {d.fault_line.nunique()}")
print(f"  events per line  mean   : {len(d)/d.fault_line.nunique():.1f}")
vc = d.fault_line.value_counts()
print(f"  events per line  median : {vc.median():.0f}   max: {vc.max()}   min: {vc.min()}")
print(f"  lines with only 1 event : {(vc==1).sum()}")
# exact (line, frac) duplicates?
dup = d.duplicated(subset=["fault_line", "fault_frac"]).sum()
print(f"  exact (line,frac) repeats: {dup}")
# how close do distinct faults get on the same line?
close = 0
for ln, g in d.groupby("fault_line"):
    f = np.sort(g.fault_frac.dropna().values)
    if len(f) > 1:
        close += int((np.diff(f) < 0.02).sum())
print(f"  same-line pairs <2% apart: {close}")

print()
print("=" * 70)
print("TEST-SET SIZE at 80/20 — is 400 rows enough for 16 classes?")
print("=" * 70)
ze = d.zone_equal.value_counts().sort_index()
print(f"  test rows at 20%        : {int(0.2*len(d))}")
print(f"  expected per zone (mean): {0.2*len(d)/16:.1f}")
print(f"  smallest zone -> test n : {int(0.2*ze.min())}  (zone {ze.idxmin()}, {ze.min()} total)")
print(f"  largest  zone -> test n : {int(0.2*ze.max())}  (zone {ze.idxmax()}, {ze.max()} total)")
ft = d.fault_type.value_counts()
print(f"  smallest fault_type     : {ft.min()} total -> {int(0.2*ft.min())} test ({ft.idxmin()})")
