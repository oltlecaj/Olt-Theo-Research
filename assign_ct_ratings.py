"""
assign_ct_ratings.py
====================
Determines the correct CT primary rating for each PMU line on EPRI Ckt7.

Methodology (per user spec):
  1. Run OpenDSS at peak load (loadmult=1.0) with all 20 DGs active
  2. At each PMU line, read max phase current -> I_peak
  3. Target = I_peak / 0.7
  4. Round UP to next standard CT primary rating -> I_rated
  5. Print full table + Python dict for copy-paste into simulation script
"""

import opendssdirect as dss
import numpy as np
import re

# =============================================================================
# Configuration (mirrors upmu_fault_simulation.py)
# =============================================================================

MASTER    = r"C:\EPRI_Ckt7_DER_Project\02_Base_Allocated\Master_ckt7_sim.dss"
LOADS_DSS = r"C:\EPRI_Ckt7_DER_Project\02_Base_Allocated\Loads_ckt7.dss"

DG_SEED  = 2025
DG_COUNT = 20

DG_KVA = 2000; DG_KW = 1600
DG_KV_HV = 12.47; DG_KV_LV = 0.48
DG_XHL = 11.13; DG_XDP = 0.1962; DG_XDPP = 0.1033; DG_XRDP = 11.90
MV_KV = 12470 / 1.7321 / 1000
DEMAND_FACTOR = 0.80

PMU_LINES = [
    ("PMU1",  "215299"), ("PMU2",  "298366"), ("PMU3",  "157115"),
    ("PMU4",  "157152"), ("PMU5",  "157168"), ("PMU6",  "175038"),
    ("PMU7",  "255473"), ("PMU8",  "175060"), ("PMU9",  "175064"),
    ("PMU10", "175085"), ("PMU11", "175087"), ("PMU12", "182907"),
    ("PMU13", "182915"), ("PMU14", "157127"), ("PMU15", "318388"),
    ("PMU16", "175042"), ("PMU17", "262345"), ("PMU18", "174952"),
    ("PMU19", "175054"), ("PMU20", "255389"),
]

STANDARD_CT_RATINGS = [50, 100, 200, 400, 600, 800, 1200, 1500, 2000, 3000]


def select_ct_rating(i_peak):
    target = i_peak / 0.7
    for rating in STANDARD_CT_RATINGS:
        if rating >= target:
            return rating
    return STANDARD_CT_RATINGS[-1]


def get_3phase_mv_buses():
    buses = []
    for bus in dss.Circuit.AllBusNames():
        dss.Circuit.SetActiveBus(bus)
        if abs(dss.Bus.kVBase() - MV_KV) < 0.5 and dss.Bus.NumNodes() >= 3:
            buses.append(bus.upper())
    return sorted(buses)


def add_dg(bus):
    bus = bus.upper()
    dss.Command(
        f"New Transformer.XFM_{bus} phases=3 windings=2 "
        f"buses=[{bus}.1.2.3, DG_{bus}.1.2.3] "
        f"kVs=[{DG_KV_HV}, {DG_KV_LV}] kVAs=[{DG_KVA}, {DG_KVA}] "
        f"XHL={DG_XHL}"
    )
    dss.Command(
        f"New Generator.DG_{bus} bus1=DG_{bus}.1.2.3 "
        f"kV={DG_KV_LV} kW={DG_KW} kVA={DG_KVA} pf=1.0 "
        f"Xdp={DG_XDP} Xdpp={DG_XDPP} H=2 D=0 XRdp={DG_XRDP} "
        f"conn=wye"
    )


def initialize_load_kw():
    count = 0
    with open(LOADS_DSS) as f:
        for line in f:
            line = line.strip()
            if not line.startswith("New Load."):
                continue
            m_name  = re.search(r"New Load\.(\S+)", line)
            m_pf    = re.search(r"\bpf=([\d.]+)", line)
            m_xfkva = re.search(r"xfkVA=([\d.]+)", line)
            if not (m_name and m_xfkva):
                continue
            name    = m_name.group(1)
            pf      = float(m_pf.group(1)) if m_pf else 0.9
            xfkva   = float(m_xfkva.group(1))
            kw_peak = xfkva * pf * DEMAND_FACTOR
            dss.Command(f"Edit Load.{name} kW={kw_peak:.4f} status=variable")
            count += 1
    return count


# =============================================================================
# Main
# =============================================================================

print("=" * 70)
print("EPRI Ckt7 -- CT Rating Assignment for 20 PMU Lines")
print("=" * 70)

# [1] Compile
print("\n[1] Compiling circuit...")
dss.Command(f'Redirect "{MASTER}"')
dss.Command("Set VoltageBases=[115, 12.47, 0.48]")
dss.Command("CalcVoltageBases")
dss.Command("Solve")
print(f"    Converged: {dss.Solution.Converged()}")

# [2] Place DGs
print(f"\n[2] Placing {DG_COUNT} DGs (DG_SEED={DG_SEED})...")
mv_buses = get_3phase_mv_buses()
rng_dg   = np.random.default_rng(DG_SEED)
dg_buses = list(rng_dg.choice(mv_buses, size=DG_COUNT, replace=False))
for bus in dg_buses:
    add_dg(bus)
dss.Command("Solve")
print(f"    Converged: {dss.Solution.Converged()}")

# [3] Set peak load
print("\n[3] Setting peak load (loadmult=1.0)...")
initialize_load_kw()
dss.Command("set loadmult=1.0")
dss.Command("set controlmode=static")
dss.Command("set maxcontroliter=100")
dss.Command("Solve")
print(f"    Converged: {dss.Solution.Converged()}")

# [4] Read currents and assign CTs
print("\n[4] Reading peak currents at each PMU line...\n")

header = f"{'PMU':<8} {'Line':<10} {'Ia':>8} {'Ib':>8} {'Ic':>8} {'I_peak':>8} {'Target':>8} {'CT':>8} {'Peak%':>7}"
print(header)
print("-" * len(header))

ct_ratings = {}
results    = []

for pmu_label, line_name in PMU_LINES:
    dss.Circuit.SetActiveElement(f"Line.{line_name}")
    cmag    = dss.CktElement.CurrentsMagAng()
    n_phase = dss.CktElement.NumPhases()

    ia = cmag[0] if n_phase >= 1 else 0.0
    ib = cmag[2] if n_phase >= 2 else 0.0
    ic = cmag[4] if n_phase >= 3 else 0.0

    i_peak  = max(ia, ib, ic)
    target  = i_peak / 0.7
    ct_rat  = select_ct_rating(i_peak)
    pct     = 100.0 * i_peak / ct_rat

    ct_ratings[pmu_label] = ct_rat
    results.append((pmu_label, line_name, ia, ib, ic, i_peak, target, ct_rat, pct))

    print(f"{pmu_label:<8} {line_name:<10} {ia:>8.1f} {ib:>8.1f} {ic:>8.1f} "
          f"{i_peak:>8.1f} {target:>8.1f} {ct_rat:>6}:5  {pct:>6.1f}%")

# [5] Print Python dict for copy-paste
print("\n" + "=" * 70)
print("CT_RATINGS dict (copy into simulation script):")
print("=" * 70)
print("CT_RATINGS = {")
for pmu_label, line_name, ia, ib, ic, i_peak, target, ct_rat, pct in results:
    print(f'    "{pmu_label}": {ct_rat},   # line {line_name}, I_peak={i_peak:.1f}A, {pct:.0f}% of rating')
print("}")

print("\n" + "=" * 70)
print(f"Unique CT ratings used: {sorted(set(r[7] for r in results))}")
print("=" * 70)
