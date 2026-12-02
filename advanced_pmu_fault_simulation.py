"""
advanced_pmu_fault_simulation.py
================================
EPRI Ckt7 - Advanced PMU Fault Dataset (2,000 events, 19 PMUs)

Changes vs upmu_fault_simulation.py:
  1. Two-layer load model (replaces the 4 discrete time-of-day levels):
       L1   ~ Uniform(0.2, 1.1)  global multiplier, one draw per event
       L2_i ~ Uniform(0.8, 1.2)  per-customer multiplier, independent
       Load_i kW = kw_peak_i * L1 * L2_i   (loadmult stays at 1.0)
  2. Probabilistic capacitor switching (replaces controlmode=static caps):
       P_on = 0.2 + 0.6 * L1 ; each bank ON if U < P_on
       CapControl elements are disabled; states are forced directly.
  3. Pre-fault + during-fault solve per event -> delta features:
       - scalar deltas for phase magnitudes: d = |X_fault| - |X_pre|
       - sequence deltas computed in the COMPLEX domain from phasor
         differences, output in polar form (mag + angle in degrees)
  4. CT log-linear accuracy class:
       bound = 0.3% * (1 - log10(max(p, 0.1))),  p = I / I_rated
       applied per phase per reading with per-line CT ratings
  5. PMU TVE 0.3% (was 0.1%)
  6. 19 PMUs - PMU20 dropped (line 255389 dead at peak load)
  7. DG placement/model matches assign_ct_ratings.py (numpy RNG,
     grounded wye-wye interconnection transformer) so the CT ratings
     derived at peak load remain valid. Both v2 scripts share this.

Outputs under Realistic_Simulation/PMU_dataset_v2/Faulty/:
  raw/results.csv       clean pre+during phasors - lets features be
                        recomputed later without re-running OpenDSS
  clean/results.csv     19-PMU feature set, no noise
  19_PMUs/ .. 01_PMUs/  noise + 10% SM dropout ablation datasets

Per-PMU features (30):
  Ia Ib Ic dIa dIb dIc I0 I1 I2
  dI0_mag dI0_ang dI1_mag dI1_ang dI2_mag dI2_ang
  Va Vb Vc dVa dVb dVc V0 V1 V2
  dV0_mag dV0_ang dV1_mag dV1_ang dV2_mag dV2_ang
Per-SM features (2): {id}_V {id}_dV
Individual phase angles are used internally only (preserved in raw/).
"""

import opendssdirect as dss
import pandas as pd
import numpy as np
import random
import csv
import os
import re
from collections import defaultdict, deque, Counter

# =============================================================================
# Configuration
# =============================================================================

DG_SEED    = 2025
FAULT_SEED = 2025
DG_COUNT   = 20      # 10% of 203 three-phase MV buses

MASTER    = r"C:\EPRI_Ckt7_DER_Project\02_Base_Allocated\Master_ckt7_sim.dss"
LOADS_DSS = r"C:\EPRI_Ckt7_DER_Project\02_Base_Allocated\Loads_ckt7.dss"
SM_CSV    = r"C:\EPRI_Ckt7_DER_Project\smart_meter_locations.csv"
OUT_DIR   = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2\Faulty"

R_WET_GRASS = 144.0
R_DRY_GRASS = 288.0
R_PHASE_ARC = 2.0

# Two-layer load model
L1_MIN, L1_MAX = 0.2, 1.1
L2_MIN, L2_MAX = 0.8, 1.2

# Capacitor switching probability: P_on = CAP_P_BASE + CAP_P_SLOPE * L1
CAP_P_BASE  = 0.2
CAP_P_SLOPE = 0.6

# IEEE C57.13-2016 CT (log-linear) / VT Class 0.3 + IEEE C37.118.1-2011 TVE 0.3%
# CT magnitude bound = 0.3% * (1 - log10(max(p, 0.1))),  p = I_actual / I_rated
# CT angle bound scales the same way from a 15 arcmin base.
TVE_COMP     = 0.003 / np.sqrt(2)                        # TVE 0.3% split equally
VT_SIGMA_MAG = 0.003 / 3                                 # constant 0.3% class
CTVT_ANG_1SIG = (15.0 / 3.0) * (np.pi / 180.0 / 60.0)    # 15 arcmin max -> 1-sigma rad

SIGMA_V_MAG     = float(np.sqrt(VT_SIGMA_MAG**2 + TVE_COMP**2))
SIGMA_V_ANG     = float(np.sqrt(CTVT_ANG_1SIG**2 + TVE_COMP**2))
SIGMA_V_ANG_DEG = float(np.degrees(SIGMA_V_ANG))

# CT primary ratings per PMU line (I_peak / 0.7, rounded up to standard ratio)
CT_RATINGS = {
    "PMU1":  1500, "PMU2":  1500, "PMU3":  1500,
    "PMU4":   800, "PMU5":   600, "PMU6":   200,
    "PMU7":   100, "PMU8":   400, "PMU9":   400,
    "PMU10":  200, "PMU11":  200, "PMU12":   50,
    "PMU13":   50, "PMU14":   50, "PMU15":  200,
    "PMU16":  100, "PMU17":  100, "PMU18":  100,
    "PMU19":  200,
}

# Optional CT saturation model. None -> disabled (default; the shipped datasets
# are built with this off). Set to a dict to enable, e.g.
#     CT_SAT = {"K": 3.0, "E": 0.10, "ANG": 20.0}
#   K   threshold in multiples of rated current. 3x = a C400 CT (20x symmetrical)
#       derated by (1 + X/R) at a distribution X/R ~ 6, per IEEE C37.110.
#   E   ratio error once saturated; magnitude reads LOW by this fraction.
#       0.10 = the ANSI C-class error at the accuracy limit.
#   ANG degrees of phase advance once saturated; a saturated CT reads EARLY.
# Both are applied as a BIAS (a shift of the reading), not as extra scatter,
# because saturation is a systematic error, not a random one.
CT_SAT = None

SM_SIGMA     = 0.005 / 3    # ANSI C12.20 Class 0.5
DROPOUT_RATE = 0.10

DEMAND_FACTOR   = 0.80
CAPACITOR_NAMES = ["CP-NR-613", "CP-85W-900"]
MV_KV = 12470 / 1.7321 / 1000   # line-to-neutral kV for 12.47 kV system

N_PMUS = 19

PMU_LINES = [
    ("PMU1",  "215299"), ("PMU2",  "298366"), ("PMU3",  "157115"),
    ("PMU4",  "157152"), ("PMU5",  "157168"), ("PMU6",  "175038"),
    ("PMU7",  "255473"), ("PMU8",  "175060"), ("PMU9",  "175064"),
    ("PMU10", "175085"), ("PMU11", "175087"), ("PMU12", "182907"),
    ("PMU13", "182915"), ("PMU14", "157127"), ("PMU15", "318388"),
    ("PMU16", "175042"), ("PMU17", "262345"), ("PMU18", "174952"),
    ("PMU19", "175054"),
]

_A_OP = np.exp(1j * 2 * np.pi / 3)   # 120-degree rotation operator

# Cat 3520 synchronous generator parameters
DG_KVA   = 2000;  DG_KW    = 1600
DG_KV_HV = 12.47; DG_KV_LV = 0.48
DG_XHL   = 11.13; DG_XDP   = 0.1962; DG_XDPP = 0.1033; DG_XRDP = 11.90

META_COLS = [
    "fault_id", "fault_type", "fault_bus", "zone",
    "impedance_type", "r_ground", "r_phase",
    "load_L1",
    "cap_CP_NR_613", "cap_CP_85W_900",
    "converged",
]

_RAW_PHASOR_KEYS = [
    "Ia", "Ia_ang", "Ib", "Ib_ang", "Ic", "Ic_ang",
    "Va", "Va_ang", "Vb", "Vb_ang", "Vc", "Vc_ang",
]

_FEAT_SUFFIXES = [
    "Ia", "Ib", "Ic", "dIa", "dIb", "dIc",
    "I0", "I1", "I2",
    "dI0_mag", "dI0_ang", "dI1_mag", "dI1_ang", "dI2_mag", "dI2_ang",
    "Va", "Vb", "Vc", "dVa", "dVb", "dVc",
    "V0", "V1", "V2",
    "dV0_mag", "dV0_ang", "dV1_mag", "dV1_ang", "dV2_mag", "dV2_ang",
]


def _raw_cols(pmu_labels, sm_ids):
    cols = []
    for lbl in pmu_labels:
        for k in _RAW_PHASOR_KEYS:
            cols.append(f"pre_{lbl}_{k}")
        for k in _RAW_PHASOR_KEYS:
            cols.append(f"flt_{lbl}_{k}")
    for sid in sm_ids:
        cols.append(f"pre_{sid}")
        cols.append(f"flt_{sid}")
    return cols


def _feat_cols(pmu_labels, sm_ids):
    cols = []
    for lbl in pmu_labels:
        cols.extend(f"{lbl}_{s}" for s in _FEAT_SUFFIXES)
    for sid in sm_ids:
        cols.append(f"{sid}_V")
        cols.append(f"{sid}_dV")
    return cols


# =============================================================================
# Topology helpers
# =============================================================================

def get_3phase_mv_buses():
    buses = []
    for bus in dss.Circuit.AllBusNames():
        dss.Circuit.SetActiveBus(bus)
        if abs(dss.Bus.kVBase() - MV_KV) < 0.5 and dss.Bus.NumNodes() >= 3:
            buses.append(bus.upper())
    return sorted(buses)


def build_mv_adjacency(mv_bus_set):
    adj            = defaultdict(list)
    line_endpoints = {}
    dss.Lines.First()
    while True:
        name = dss.Lines.Name().upper()
        b1   = dss.Lines.Bus1().split(".")[0].upper()
        b2   = dss.Lines.Bus2().split(".")[0].upper()
        line_endpoints[name] = (b1, b2)
        if b1 in mv_bus_set and b2 in mv_bus_set:
            adj[b1].append((b2, name))
            adj[b2].append((b1, name))
        if not dss.Lines.Next():
            break
    return adj, line_endpoints


def build_bus_zone_map(adj, mv_bus_set):
    pmu_line_set    = {ln.upper() for _, ln in PMU_LINES}
    pmu_line_to_idx = {ln.upper(): i for i, (_, ln) in enumerate(PMU_LINES)}

    dss.Meters.First()
    elem = dss.Meters.MeteredElement()
    term = dss.Meters.MeteredTerminal()
    dss.Circuit.SetActiveElement(elem)
    substation = dss.CktElement.BusNames()[term - 1].split(".")[0].upper()
    if substation not in mv_bus_set:
        substation = sorted(mv_bus_set)[0]

    bus_zone      = {substation: 1}
    visited_buses = {substation}
    visited_lines = set()
    queue         = deque([(substation, 1)])

    while queue:
        bus, zone = queue.popleft()
        for neighbor, line_name in adj.get(bus, []):
            if line_name in visited_lines:
                continue
            visited_lines.add(line_name)
            next_zone = pmu_line_to_idx[line_name] + 1 if line_name in pmu_line_set else zone
            if neighbor not in visited_buses:
                visited_buses.add(neighbor)
                bus_zone[neighbor] = next_zone
                queue.append((neighbor, next_zone))

    return bus_zone


# =============================================================================
# Load, capacitor, and DG helpers
# =============================================================================

def capture_base_loads():
    """Return [(name, base_kw)] for EVERY load using the OpenDSS-allocated kW
    set by AllocateLoads. NOTE: this is the whole SUBSTATION (~76 MW, 906
    loads) -- the real Ckt7 FEEDER is only ~5 MW (the Line.333 subtree, 867
    loads); the other 71 MW is equivalent loads on the substation bus
    representing the rest of the station. Use partition_loads() to separate
    them and scale only the feeder with the two-layer model."""
    loads = []
    i = dss.Loads.First()
    while i > 0:
        loads.append((dss.Loads.Name(), dss.Loads.kW()))
        i = dss.Loads.Next()
    return loads


def feeder_subtree_buses():
    """Buses of the metered Ckt7 feeder (the EnergyMeter'd line's subtree),
    excluding the substation bus and its lumped equivalent loads. Returns
    (feeder_bus_set, substation_bus)."""
    adj = defaultdict(list)
    i = dss.Lines.First()
    while i > 0:
        nm = dss.Lines.Name().upper()
        b1 = dss.Lines.Bus1().split(".")[0].upper()
        b2 = dss.Lines.Bus2().split(".")[0].upper()
        dss.Circuit.SetActiveElement(f"Line.{nm}")
        if dss.CktElement.Enabled():
            adj[b1].append(b2); adj[b2].append(b1)
        i = dss.Lines.Next()
    i = dss.Transformers.First()
    while i > 0:
        nm = dss.Transformers.Name().upper()
        dss.Circuit.SetActiveElement(f"Transformer.{nm}")
        bs = [b.split(".")[0].upper() for b in dss.CktElement.BusNames()]
        for a in range(len(bs)):
            for b in range(a + 1, len(bs)):
                adj[bs[a]].append(bs[b]); adj[bs[b]].append(bs[a])
        i = dss.Transformers.Next()
    dss.Meters.First()
    elem = dss.Meters.MeteredElement(); termn = dss.Meters.MeteredTerminal()
    dss.Circuit.SetActiveElement(elem)
    bn = [b.split(".")[0].upper() for b in dss.CktElement.BusNames()]
    subbus = bn[termn - 1]
    far = [b for b in bn if b != subbus][0]
    seen = {far}; q = deque([far])
    while q:
        x = q.popleft()
        for nb in adj[x]:
            if nb == subbus or nb in seen:
                continue
            seen.add(nb); q.append(nb)
    return seen, subbus


def partition_loads(load_list):
    """Split capture_base_loads() into (feeder, substation_lump) by metered-
    feeder-subtree membership. Scale `feeder` with the two-layer L1xL2 model;
    hold `lump` (the ~71 MW station equivalent) FIXED so it does not couple
    the study feeder's load level to the source voltage."""
    feeder_buses, _ = feeder_subtree_buses()
    feeder, lump = [], []
    for name, kw in load_list:
        dss.Circuit.SetActiveElement(f"Load.{name}")
        b = dss.CktElement.BusNames()[0].split(".")[0].upper()
        (feeder if b in feeder_buses else lump).append((name, kw))
    return feeder, lump


def set_event_loads(load_list, l1, l2_arr):
    for (name, kw_peak), l2 in zip(load_list, l2_arr):
        dss.Command(f"Edit Load.{name} kW={kw_peak * l1 * l2:.4f}")


def disable_capcontrols():
    names = []
    if dss.CapControls.Count() > 0:
        i = dss.CapControls.First()
        while i > 0:
            names.append(dss.CapControls.Name())
            i = dss.CapControls.Next()
    for nm in names:
        dss.Command(f"Edit CapControl.{nm} enabled=false")
    return len(names)


def set_cap_states(rng, l1):
    """Draw and force each capacitor bank state. Returns {name: bool}."""
    p_on   = CAP_P_BASE + CAP_P_SLOPE * l1
    states = {}
    for cap in CAPACITOR_NAMES:
        on = bool(rng.uniform() < p_on)
        states[cap] = on
        dss.Command(f"Edit Capacitor.{cap} states=[{1 if on else 0}]")
    return states


def add_dg(bus):
    """DG model matching assign_ct_ratings.py / upmu_normal_operations.py."""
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


# =============================================================================
# Fault list construction (verbatim from upmu_fault_simulation.py)
# =============================================================================

def build_fault_list(mv_buses, bus_zone, seed=FAULT_SEED):
    rng    = random.Random(seed)
    faults = []

    def add_slg(phase_label, n_wet, n_dry):
        impedances = [R_WET_GRASS] * n_wet + [R_DRY_GRASS] * n_dry
        rng.shuffle(impedances)
        for r in impedances:
            bus = rng.choice(mv_buses)
            faults.append({
                "fault_type":     f"SLG_{phase_label}",
                "fault_bus":      bus,
                "zone":           bus_zone.get(bus, 0),
                "impedance_type": "wet_grass" if r == R_WET_GRASS else "dry_grass",
                "r_ground":       r,
                "r_phase":        "",
            })

    def add_ll(phase_pair, count):
        for _ in range(count):
            bus = rng.choice(mv_buses)
            faults.append({
                "fault_type":     f"LL_{phase_pair}",
                "fault_bus":      bus,
                "zone":           bus_zone.get(bus, 0),
                "impedance_type": "arc",
                "r_ground":       "",
                "r_phase":        R_PHASE_ARC,
            })

    def add_llg(phase_pair, n_wet, n_dry):
        impedances = [R_WET_GRASS] * n_wet + [R_DRY_GRASS] * n_dry
        rng.shuffle(impedances)
        for r in impedances:
            bus = rng.choice(mv_buses)
            faults.append({
                "fault_type":     f"LLG_{phase_pair}G",
                "fault_bus":      bus,
                "zone":           bus_zone.get(bus, 0),
                "impedance_type": "wet_grass" if r == R_WET_GRASS else "dry_grass",
                "r_ground":       r,
                "r_phase":        R_PHASE_ARC,
            })

    def add_3ph(count):
        for _ in range(count):
            bus = rng.choice(mv_buses)
            faults.append({
                "fault_type":     "3PH",
                "fault_bus":      bus,
                "zone":           bus_zone.get(bus, 0),
                "impedance_type": "arc",
                "r_ground":       "",
                "r_phase":        R_PHASE_ARC,
            })

    add_slg("A",  n_wet=233, n_dry=233)
    add_slg("B",  n_wet=234, n_dry=233)
    add_slg("C",  n_wet=234, n_dry=233)
    add_ll("AB",  100)
    add_ll("BC",  100)
    add_ll("CA",  100)
    add_llg("AB", n_wet=33,  n_dry=33)
    add_llg("BC", n_wet=34,  n_dry=33)
    add_llg("AC", n_wet=34,  n_dry=33)
    add_3ph(100)

    rng.shuffle(faults)
    for i, f in enumerate(faults):
        f["fault_id"] = f"F{i + 1:04d}"

    return faults


# =============================================================================
# Fault element helpers
# =============================================================================

def init_fault_slots(anchor_bus):
    b = anchor_bus
    for slot in ["FLT_S1", "FLT_S2", "FLT_S3"]:
        dss.Command(
            f"New Fault.{slot} Bus1={b}.1 Bus2={b}.0 phases=1 r=1 enabled=false"
        )


def apply_fault(fault):
    bus   = fault["fault_bus"]
    ftype = fault["fault_type"]
    rg    = fault["r_ground"]
    rp    = fault["r_phase"]

    if ftype == "SLG_A":
        dss.Command(f"Edit Fault.FLT_S1 Bus1={bus}.1 Bus2={bus}.0 r={rg} enabled=true")
    elif ftype == "SLG_B":
        dss.Command(f"Edit Fault.FLT_S1 Bus1={bus}.2 Bus2={bus}.0 r={rg} enabled=true")
    elif ftype == "SLG_C":
        dss.Command(f"Edit Fault.FLT_S1 Bus1={bus}.3 Bus2={bus}.0 r={rg} enabled=true")
    elif ftype == "LL_AB":
        dss.Command(f"Edit Fault.FLT_S1 Bus1={bus}.1 Bus2={bus}.2 r={rp} enabled=true")
    elif ftype == "LL_BC":
        dss.Command(f"Edit Fault.FLT_S1 Bus1={bus}.2 Bus2={bus}.3 r={rp} enabled=true")
    elif ftype == "LL_CA":
        dss.Command(f"Edit Fault.FLT_S1 Bus1={bus}.3 Bus2={bus}.1 r={rp} enabled=true")
    elif ftype == "LLG_ABG":
        dss.Command(f"Edit Fault.FLT_S1 Bus1={bus}.1 Bus2={bus}.0 r={rg} enabled=true")
        dss.Command(f"Edit Fault.FLT_S2 Bus1={bus}.2 Bus2={bus}.0 r={rg} enabled=true")
        dss.Command(f"Edit Fault.FLT_S3 Bus1={bus}.1 Bus2={bus}.2 r={rp} enabled=true")
    elif ftype == "LLG_BCG":
        dss.Command(f"Edit Fault.FLT_S1 Bus1={bus}.2 Bus2={bus}.0 r={rg} enabled=true")
        dss.Command(f"Edit Fault.FLT_S2 Bus1={bus}.3 Bus2={bus}.0 r={rg} enabled=true")
        dss.Command(f"Edit Fault.FLT_S3 Bus1={bus}.2 Bus2={bus}.3 r={rp} enabled=true")
    elif ftype == "LLG_ACG":
        dss.Command(f"Edit Fault.FLT_S1 Bus1={bus}.1 Bus2={bus}.0 r={rg} enabled=true")
        dss.Command(f"Edit Fault.FLT_S2 Bus1={bus}.3 Bus2={bus}.0 r={rg} enabled=true")
        dss.Command(f"Edit Fault.FLT_S3 Bus1={bus}.1 Bus2={bus}.3 r={rp} enabled=true")
    elif ftype == "3PH":
        dss.Command(f"Edit Fault.FLT_S1 Bus1={bus}.1 Bus2={bus}.2 r={rp} enabled=true")
        dss.Command(f"Edit Fault.FLT_S2 Bus1={bus}.2 Bus2={bus}.3 r={rp} enabled=true")
        dss.Command(f"Edit Fault.FLT_S3 Bus1={bus}.3 Bus2={bus}.1 r={rp} enabled=true")


def clear_faults():
    dss.Command("Edit Fault.FLT_S1 enabled=false")
    dss.Command("Edit Fault.FLT_S2 enabled=false")
    dss.Command("Edit Fault.FLT_S3 enabled=false")


# =============================================================================
# Measurement reading
# =============================================================================

def load_smart_meters():
    sm_list = []
    with open(SM_CSV) as f:
        for row in csv.DictReader(f):
            sm_id = row["SmartMeter_ID"]
            bus1  = row["Bus1"]
            if "." in bus1:
                parts = bus1.split(".")
                bus, phase = parts[0], int(parts[1])
            else:
                bus, phase = bus1, 0
            sm_list.append((sm_id, bus.upper(), phase))
    return sm_list


def read_state(sm_list):
    """Read raw PMU phasors (mag + angle) and SM pu voltages for one solve."""
    d = {}
    for pmu_label, line_name in PMU_LINES:
        dss.Circuit.SetActiveElement(f"Line.{line_name}")
        cmag = dss.CktElement.CurrentsMagAng()
        n_ph = dss.CktElement.NumPhases()
        bus1 = dss.CktElement.BusNames()[0].split(".")[0]

        ia, ia_ang = (cmag[0], cmag[1]) if n_ph >= 1 else (0.0, 0.0)
        ib, ib_ang = (cmag[2], cmag[3]) if n_ph >= 2 else (0.0, 0.0)
        ic, ic_ang = (cmag[4], cmag[5]) if n_ph >= 3 else (0.0, 0.0)

        dss.Circuit.SetActiveBus(bus1)
        pv      = dss.Bus.puVmagAngle()
        n_nodes = len(pv) // 2

        va, va_ang = (pv[0], pv[1]) if n_nodes >= 1 else (0.0, 0.0)
        vb, vb_ang = (pv[2], pv[3]) if n_nodes >= 2 else (0.0, 0.0)
        vc, vc_ang = (pv[4], pv[5]) if n_nodes >= 3 else (0.0, 0.0)

        d[f"{pmu_label}_Ia"] = ia;  d[f"{pmu_label}_Ia_ang"] = ia_ang
        d[f"{pmu_label}_Ib"] = ib;  d[f"{pmu_label}_Ib_ang"] = ib_ang
        d[f"{pmu_label}_Ic"] = ic;  d[f"{pmu_label}_Ic_ang"] = ic_ang
        d[f"{pmu_label}_Va"] = va;  d[f"{pmu_label}_Va_ang"] = va_ang
        d[f"{pmu_label}_Vb"] = vb;  d[f"{pmu_label}_Vb_ang"] = vb_ang
        d[f"{pmu_label}_Vc"] = vc;  d[f"{pmu_label}_Vc_ang"] = vc_ang

    for sm_id, bus, phase_node in sm_list:
        try:
            dss.Circuit.SetActiveBus(bus)
            pu_vmag = dss.Bus.puVmagAngle()
            mags    = [pu_vmag[2 * i] for i in range(len(pu_vmag) // 2)]
            if phase_node > 0 and phase_node <= len(mags):
                d[sm_id] = mags[phase_node - 1]
            else:
                d[sm_id] = min(mags) if mags else 0.0
        except Exception:
            d[sm_id] = 0.0

    return d


# =============================================================================
# Noise and feature computation
# =============================================================================

def _noise_arr(vals, sigma, rng):
    """Add Gaussian noise; skip NaN values and zero-sigma (dead) readings."""
    sigma = np.asarray(sigma, dtype=float)
    if sigma.ndim == 0:
        sigma = np.full(vals.shape, float(sigma))
    bad  = np.isnan(vals) | np.isnan(sigma) | (sigma == 0)
    safe = np.where(bad, 1.0, sigma)
    n    = rng.normal(0.0, safe)
    return vals + np.where(bad, 0.0, n)


def _num(df, col):
    return pd.to_numeric(df[col], errors="coerce").values.astype(float)


def apply_noise_to_raw(raw, pmu_labels, sm_ids, seed):
    """
    Apply instrument noise to every raw phasor reading (pre-fault and
    during-fault independently):
      - current magnitude: log-linear CT bound RSS'd with TVE, p per reading
      - current angle:     15 arcmin base scaled by the same (1 - log10(p)),
                           RSS'd with TVE
      - voltage mag/angle: constant VT Class 0.3 RSS'd with TVE
      - SM voltages:       ANSI C12.20 Class 0.5 proportional
    """
    rng = np.random.default_rng(seed)
    out = raw.copy()

    for lbl in pmu_labels:
        rated = CT_RATINGS[lbl]
        for prefix in ("pre", "flt"):
            for ph in ("Ia", "Ib", "Ic"):
                mcol = f"{prefix}_{lbl}_{ph}"
                acol = f"{prefix}_{lbl}_{ph}_ang"
                m = _num(out, mcol)
                g = _num(out, acol)
                p     = np.clip(np.abs(m) / rated, 0.1, 1.0)
                scale = 1.0 - np.log10(p)                    # 1.0 -> 2.0
                s_mag = np.sqrt((0.003 * scale / 3.0)**2 + TVE_COMP**2) * np.abs(m)
                s_ang = np.degrees(np.sqrt((CTVT_ANG_1SIG * scale)**2 + TVE_COMP**2))
                if CT_SAT is not None:
                    # Effective threshold varies per reading: how much DC offset a
                    # fault carries depends on the inception angle, which is random.
                    pu    = np.abs(m) / rated
                    K_eff = CT_SAT["K"] * rng.uniform(0.6, 1.8, size=np.shape(pu))
                    sat   = np.isfinite(pu) & (pu > K_eff)
                    m     = np.where(sat, m * (1.0 - CT_SAT["E"]), m)   # reads low
                    g     = np.where(sat, g + CT_SAT["ANG"], g)         # reads early
                    s_mag = np.where(sat, CT_SAT["E"] / 3.0 * np.abs(m), s_mag)
                    s_ang = np.where(sat, CT_SAT["ANG"] / 3.0, s_ang)
                out[mcol] = _noise_arr(m, s_mag, rng)
                out[acol] = _noise_arr(g, np.where(np.isnan(g), np.nan, s_ang), rng)

            for ph in ("Va", "Vb", "Vc"):
                mcol = f"{prefix}_{lbl}_{ph}"
                acol = f"{prefix}_{lbl}_{ph}_ang"
                m = _num(out, mcol)
                g = _num(out, acol)
                out[mcol] = _noise_arr(m, SIGMA_V_MAG * np.abs(m), rng)
                out[acol] = _noise_arr(g, np.where(np.isnan(g), np.nan, SIGMA_V_ANG_DEG), rng)

    for prefix in ("pre", "flt"):
        cols = [f"{prefix}_{sid}" for sid in sm_ids]
        vals = out[cols].apply(pd.to_numeric, errors="coerce").values.astype(float)
        out[cols] = _noise_arr(vals, SM_SIGMA * np.abs(vals), rng)

    return out, rng


def compute_features(raw, pmu_labels, sm_ids):
    """
    Build the feature set from raw pre/during phasors (clean or noisy):
      - during-fault phase magnitudes + scalar deltas
      - during-fault sequence magnitudes (from complex phasors)
      - sequence deltas from complex phasor differences, output polar
      - SM voltage + scalar delta
    """
    a    = _A_OP
    out  = pd.DataFrame(index=raw.index)

    for lbl in pmu_labels:
        def phasor(prefix, name):
            m = _num(raw, f"{prefix}_{lbl}_{name}")
            g = _num(raw, f"{prefix}_{lbl}_{name}_ang")
            return m, m * np.exp(1j * np.radians(g))

        ia_f, Ia_f = phasor("flt", "Ia"); ia_p, Ia_p = phasor("pre", "Ia")
        ib_f, Ib_f = phasor("flt", "Ib"); ib_p, Ib_p = phasor("pre", "Ib")
        ic_f, Ic_f = phasor("flt", "Ic"); ic_p, Ic_p = phasor("pre", "Ic")
        va_f, Va_f = phasor("flt", "Va"); va_p, Va_p = phasor("pre", "Va")
        vb_f, Vb_f = phasor("flt", "Vb"); vb_p, Vb_p = phasor("pre", "Vb")
        vc_f, Vc_f = phasor("flt", "Vc"); vc_p, Vc_p = phasor("pre", "Vc")

        out[f"{lbl}_Ia"]  = ia_f
        out[f"{lbl}_Ib"]  = ib_f
        out[f"{lbl}_Ic"]  = ic_f
        out[f"{lbl}_dIa"] = ia_f - ia_p
        out[f"{lbl}_dIb"] = ib_f - ib_p
        out[f"{lbl}_dIc"] = ic_f - ic_p

        out[f"{lbl}_I0"] = np.abs((Ia_f + Ib_f + Ic_f) / 3)
        out[f"{lbl}_I1"] = np.abs((Ia_f + a * Ib_f + a**2 * Ic_f) / 3)
        out[f"{lbl}_I2"] = np.abs((Ia_f + a**2 * Ib_f + a * Ic_f) / 3)

        dIa, dIb, dIc = Ia_f - Ia_p, Ib_f - Ib_p, Ic_f - Ic_p
        dI0 = (dIa + dIb + dIc) / 3
        dI1 = (dIa + a * dIb + a**2 * dIc) / 3
        dI2 = (dIa + a**2 * dIb + a * dIc) / 3
        out[f"{lbl}_dI0_mag"] = np.abs(dI0); out[f"{lbl}_dI0_ang"] = np.degrees(np.angle(dI0))
        out[f"{lbl}_dI1_mag"] = np.abs(dI1); out[f"{lbl}_dI1_ang"] = np.degrees(np.angle(dI1))
        out[f"{lbl}_dI2_mag"] = np.abs(dI2); out[f"{lbl}_dI2_ang"] = np.degrees(np.angle(dI2))

        out[f"{lbl}_Va"]  = va_f
        out[f"{lbl}_Vb"]  = vb_f
        out[f"{lbl}_Vc"]  = vc_f
        out[f"{lbl}_dVa"] = va_f - va_p
        out[f"{lbl}_dVb"] = vb_f - vb_p
        out[f"{lbl}_dVc"] = vc_f - vc_p

        out[f"{lbl}_V0"] = np.abs((Va_f + Vb_f + Vc_f) / 3)
        out[f"{lbl}_V1"] = np.abs((Va_f + a * Vb_f + a**2 * Vc_f) / 3)
        out[f"{lbl}_V2"] = np.abs((Va_f + a**2 * Vb_f + a * Vc_f) / 3)

        dVa, dVb, dVc = Va_f - Va_p, Vb_f - Vb_p, Vc_f - Vc_p
        dV0 = (dVa + dVb + dVc) / 3
        dV1 = (dVa + a * dVb + a**2 * dVc) / 3
        dV2 = (dVa + a**2 * dVb + a * dVc) / 3
        out[f"{lbl}_dV0_mag"] = np.abs(dV0); out[f"{lbl}_dV0_ang"] = np.degrees(np.angle(dV0))
        out[f"{lbl}_dV1_mag"] = np.abs(dV1); out[f"{lbl}_dV1_ang"] = np.degrees(np.angle(dV1))
        out[f"{lbl}_dV2_mag"] = np.abs(dV2); out[f"{lbl}_dV2_ang"] = np.degrees(np.angle(dV2))

    for sid in sm_ids:
        v_f = _num(raw, f"flt_{sid}")
        v_p = _num(raw, f"pre_{sid}")
        out[f"{sid}_V"]  = v_f
        out[f"{sid}_dV"] = v_f - v_p

    return out


def apply_sm_dropout(feats, sm_ids, dropout_rate, rng):
    """NaN both V and dV of dropped (event, meter) pairs."""
    mask    = rng.random((len(feats), len(sm_ids))) < dropout_rate
    v_cols  = [f"{s}_V"  for s in sm_ids]
    dv_cols = [f"{s}_dV" for s in sm_ids]
    v  = feats[v_cols].values.astype(float);  v[mask]  = np.nan
    dv = feats[dv_cols].values.astype(float); dv[mask] = np.nan
    feats[v_cols]  = v
    feats[dv_cols] = dv
    return feats


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 65)
    print("EPRI Ckt7 - Advanced PMU Fault Dataset - 2,000 Events")
    print(f"  DG seed: {DG_SEED}   Fault seed: {FAULT_SEED}   DG count: {DG_COUNT}")
    print(f"  PMUs: {N_PMUS}   CT log-linear 0.3->0.6% + VT 0.3% + TVE 0.3%")
    print(f"  Load: L1~U({L1_MIN},{L1_MAX}) x L2~U({L2_MIN},{L2_MAX}) per customer")
    print(f"  Caps: P_on = {CAP_P_BASE} + {CAP_P_SLOPE}*L1 (controls disabled)")
    print("=" * 65)

    os.makedirs(OUT_DIR, exist_ok=True)

    # -- 1. Compile base circuit --
    print("\n[1] Compiling base circuit...")
    dss.Basic.Start(0)
    dss.Command(f'Redirect "{MASTER}"')
    dss.Command("Set VoltageBases=[115, 12.47, 0.48]")
    dss.Command("CalcVoltageBases")
    dss.Command("Solve")
    print(f"    Circuit : {dss.Circuit.Name()}")
    print(f"    Converged: {dss.Solution.Converged()}")

    # -- 2. Build topology --
    print("\n[2] Building MV topology and zone map...")
    mv_buses    = get_3phase_mv_buses()
    mv_bus_set  = set(mv_buses)
    adj, _      = build_mv_adjacency(mv_bus_set)
    bus_zone    = build_bus_zone_map(adj, mv_bus_set)
    print(f"    Three-phase MV buses : {len(mv_buses)}")
    zone_counts = Counter(bus_zone.values())
    print(f"    Zones covered        : {sorted(zone_counts.keys())}")

    # -- 3. Build fault list --
    print("\n[3] Building 2,000-fault event list...")
    faults = build_fault_list(mv_buses, bus_zone)
    dist   = Counter(f["fault_type"] for f in faults)
    print(f"    Total: {len(faults)} faults")
    for ft in sorted(dist):
        print(f"      {ft:<14}: {dist[ft]:4d}")

    # -- 4. Place DGs (numpy RNG - matches assign_ct_ratings.py) --
    print(f"\n[4] Placing {DG_COUNT} Cat 3520 DGs (10% penetration)...")
    rng_dg   = np.random.default_rng(DG_SEED)
    dg_buses = list(rng_dg.choice(mv_buses, size=DG_COUNT, replace=False))
    for bus in dg_buses:
        add_dg(bus)
    dss.Command("Solve")
    print(f"    DGs placed. Converged: {dss.Solution.Converged()}")

    # -- 5. Capture allocated base loads, disable cap controls --
    print("\n[5] Capturing allocated base loads and capacitor control...")
    load_list = capture_base_loads()
    base_total = sum(kw for _, kw in load_list) / 1000.0
    dss.Command("set loadmult=1.0")
    n_cc = disable_capcontrols()
    print(f"    {len(load_list)} loads captured (allocated peak {base_total:.1f} MW)")
    print(f"    {n_cc} CapControl elements disabled")

    # -- 6. Smart meters --
    print("\n[6] Loading smart meter locations...")
    sm_list = load_smart_meters()
    sm_ids  = [sm[0] for sm in sm_list]
    print(f"    {len(sm_list)} smart meters loaded")

    # -- 7. Fault slots --
    print("\n[7] Initialising reusable fault slots...")
    init_fault_slots(mv_buses[0])
    dss.Command("set controlmode=static")
    dss.Command("set maxcontroliter=100")
    dss.Command("Solve")
    print(f"    Base with DGs converged: {dss.Solution.Converged()}")

    pmu_labels = [lbl for lbl, _ in PMU_LINES]
    raw_cols   = _raw_cols(pmu_labels, sm_ids)
    fieldnames = META_COLS + raw_cols
    rng_scn    = np.random.default_rng(FAULT_SEED + 1)

    raw_dir  = os.path.join(OUT_DIR, "raw")
    raw_path = os.path.join(raw_dir, "results.csv")
    os.makedirs(raw_dir, exist_ok=True)

    # -- 8. Simulation loop: pre-fault + during-fault solve per event --
    print(f"\n[8] Running {len(faults)} events (2 solves each)...")
    rows        = []
    n_converged = 0
    n_diverged  = 0

    with open(raw_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for i, fault in enumerate(faults):
            l1     = float(rng_scn.uniform(L1_MIN, L1_MAX))
            l2_arr = rng_scn.uniform(L2_MIN, L2_MAX, size=len(load_list))
            set_event_loads(load_list, l1, l2_arr)
            cap_states = set_cap_states(rng_scn, l1)

            dss.Command("set controlmode=static")
            dss.Command("set maxcontroliter=100")
            dss.Command("Solve")
            pre_ok = dss.Solution.Converged()
            pre    = read_state(sm_list) if pre_ok else None

            dss.Command("set controlmode=off")
            apply_fault(fault)
            dss.Command("Solve")
            flt_ok = dss.Solution.Converged()
            flt    = read_state(sm_list) if flt_ok else None
            clear_faults()

            converged = pre_ok and flt_ok
            row = {
                "fault_id":       fault["fault_id"],
                "fault_type":     fault["fault_type"],
                "fault_bus":      fault["fault_bus"],
                "zone":           fault["zone"],
                "impedance_type": fault["impedance_type"],
                "r_ground":       fault["r_ground"],
                "r_phase":        fault["r_phase"],
                "load_L1":        round(l1, 6),
                "cap_CP_NR_613":  cap_states.get("CP-NR-613",  False),
                "cap_CP_85W_900": cap_states.get("CP-85W-900", False),
                "converged":      converged,
            }

            if converged:
                for k, v in pre.items():
                    row[f"pre_{k}"] = v
                for k, v in flt.items():
                    row[f"flt_{k}"] = v
                n_converged += 1
            else:
                row.update({c: "" for c in raw_cols})
                n_diverged += 1

            writer.writerow(row)
            f.flush()
            rows.append(row)

            if (i + 1) % 100 == 0 or (i + 1) == len(faults):
                print(f"    {i + 1:4d}/{len(faults)}  "
                      f"({100*(i+1)/len(faults):.0f}%)  "
                      f"converged={n_converged}  diverged={n_diverged}",
                      flush=True)

    print(f"\n    Raw phasor data saved -> {raw_path}")
    print(f"    Converged: {n_converged}  |  Diverged: {n_diverged}")

    raw_df  = pd.DataFrame(rows)
    meta_df = raw_df[META_COLS]

    # -- 9. Clean feature dataset (no noise) --
    print("\n[9] Computing clean feature dataset...")
    feat_cols   = _feat_cols(pmu_labels, sm_ids)
    clean_feats = compute_features(raw_df, pmu_labels, sm_ids)
    clean_out   = pd.concat([meta_df, clean_feats], axis=1)[META_COLS + feat_cols]

    clean_dir = os.path.join(OUT_DIR, "clean")
    os.makedirs(clean_dir, exist_ok=True)
    clean_path = os.path.join(clean_dir, "results.csv")
    clean_out.to_csv(clean_path, index=False)
    print(f"    Clean features saved -> {clean_path}")

    # -- 10. Degraded + ablation datasets --
    print("\n[10] Generating degraded and ablation datasets...")
    seed = int(round(DROPOUT_RATE * 100)) * 1000   # 10000
    noisy_raw, rng_noise = apply_noise_to_raw(raw_df, pmu_labels, sm_ids, seed)
    deg_feats = compute_features(noisy_raw, pmu_labels, sm_ids)
    deg_feats = apply_sm_dropout(deg_feats, sm_ids, DROPOUT_RATE, rng_noise)
    deg_full  = pd.concat([meta_df, deg_feats], axis=1)
    print(f"    Noise + dropout applied (seed={seed})")

    sm_feat_cols = [c for sid in sm_ids for c in (f"{sid}_V", f"{sid}_dV")]
    for n_active in range(N_PMUS, 0, -1):
        active_labels = pmu_labels[:n_active]
        active_cols   = []
        for lbl in active_labels:
            active_cols.extend(f"{lbl}_{s}" for s in _FEAT_SUFFIXES)
        out_cols = META_COLS + active_cols + sm_feat_cols
        folder   = os.path.join(OUT_DIR, f"{n_active:02d}_PMUs")
        os.makedirs(folder, exist_ok=True)
        deg_full[out_cols].to_csv(os.path.join(folder, "results.csv"), index=False)
        print(f"    {n_active:02d}_PMUs ({n_active*len(_FEAT_SUFFIXES)} PMU features) -> {folder}",
              flush=True)

    # -- 11. Summary --
    total_cols_max = len(META_COLS) + N_PMUS * len(_FEAT_SUFFIXES) + len(sm_feat_cols)
    print("\n" + "=" * 65)
    print("DONE")
    print(f"  Raw phasors      : {raw_path}")
    print(f"  Clean features   : {clean_path}")
    print(f"  Degraded datasets: {N_PMUS:02d}_PMUs/ down to 01_PMUs/")
    print(f"  Max columns      : {total_cols_max}  "
          f"({len(META_COLS)} meta + {N_PMUS*len(_FEAT_SUFFIXES)} PMU + {len(sm_feat_cols)} SM)")
    print("=" * 65)


if __name__ == "__main__":
    main()
