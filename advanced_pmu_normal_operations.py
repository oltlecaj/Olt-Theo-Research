"""
advanced_pmu_normal_operations.py
=================================
EPRI Ckt7 - Advanced PMU Normal Operations Dataset (500 samples, 19 PMUs)

No-fault companion to advanced_pmu_fault_simulation.py. Same two-layer
load model, same probabilistic capacitor switching, same CT log-linear
accuracy + VT 0.3% + TVE 0.3% noise, same 19 PMUs and feature columns,
so the Faulty and Clean branches concatenate for training.

Delta semantics under normal operation: the "pre" and "during" readings
observe the SAME steady state, but each gets an independent noise draw.
Deltas in the degraded datasets are therefore pure measurement-noise
fluctuation - exactly what the model should learn to ignore. In the
clean (no-noise) output all deltas are exactly zero.

No smart meter dropout: supply is uninterrupted under normal operation.

Outputs under Realistic_Simulation/PMU_dataset_v2/Clean/:
  raw/results.csv       clean phasors (pre == flt)
  clean/results.csv     19-PMU feature set, no noise (deltas = 0)
  19_PMUs/ .. 01_PMUs/  noise-only ablation datasets
"""

import opendssdirect as dss
import pandas as pd
import numpy as np
import csv
import os
import re

# =============================================================================
# Configuration  (mirrors advanced_pmu_fault_simulation.py)
# =============================================================================

DG_SEED   = 2025
DG_COUNT  = 20
N_SAMPLES = 500

MASTER    = r"C:\EPRI_Ckt7_DER_Project\02_Base_Allocated\Master_ckt7_sim.dss"
LOADS_DSS = r"C:\EPRI_Ckt7_DER_Project\02_Base_Allocated\Loads_ckt7.dss"
SM_CSV    = r"C:\EPRI_Ckt7_DER_Project\smart_meter_locations.csv"
OUT_DIR   = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2\Clean"

# Two-layer load model
L1_MIN, L1_MAX = 0.2, 1.1
L2_MIN, L2_MAX = 0.8, 1.2

# Capacitor switching probability: P_on = CAP_P_BASE + CAP_P_SLOPE * L1
CAP_P_BASE  = 0.2
CAP_P_SLOPE = 0.6

# IEEE C57.13-2016 CT (log-linear) / VT Class 0.3 + IEEE C37.118.1-2011 TVE 0.3%
TVE_COMP      = 0.003 / np.sqrt(2)
VT_SIGMA_MAG  = 0.003 / 3
CTVT_ANG_1SIG = (15.0 / 3.0) * (np.pi / 180.0 / 60.0)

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

SM_SIGMA = 0.005 / 3   # ANSI C12.20 Class 0.5

DEMAND_FACTOR   = 0.80
CAPACITOR_NAMES = ["CP-NR-613", "CP-85W-900"]
MV_KV = 12470 / 1.7321 / 1000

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

_A_OP = np.exp(1j * 2 * np.pi / 3)

DG_KVA   = 2000;  DG_KW    = 1600
DG_KV_HV = 12.47; DG_KV_LV = 0.48
DG_XHL   = 11.13; DG_XDP   = 0.1962; DG_XDPP = 0.1033; DG_XRDP = 11.90

META_COLS = [
    "sample_id", "fault_type", "fault_bus", "zone",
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
# Circuit helpers
# =============================================================================

def get_3phase_mv_buses():
    buses = []
    for bus in dss.Circuit.AllBusNames():
        dss.Circuit.SetActiveBus(bus)
        if abs(dss.Bus.kVBase() - MV_KV) < 0.5 and dss.Bus.NumNodes() >= 3:
            buses.append(bus.upper())
    return sorted(buses)


def add_dg(bus):
    """DG model matching assign_ct_ratings.py / advanced fault script."""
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


def capture_base_loads():
    """Return [(name, base_kw)] for EVERY load, using the OpenDSS-allocated
    kW set by AllocateLoads in the master file. This is the true metered
    feeder load (~76 MW across all 906 loads), not an xfkVA estimate that
    only covered the ~5 MW of service loads. L1 (0.2-1.1) then scales this
    real base so the feeder actually swings from light to peak load."""
    loads = []
    i = dss.Loads.First()
    while i > 0:
        loads.append((dss.Loads.Name(), dss.Loads.kW()))
        i = dss.Loads.Next()
    return loads


def set_sample_loads(load_list, l1, l2_arr):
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
    p_on   = CAP_P_BASE + CAP_P_SLOPE * l1
    states = {}
    for cap in CAPACITOR_NAMES:
        on = bool(rng.uniform() < p_on)
        states[cap] = on
        dss.Command(f"Edit Capacitor.{cap} states=[{1 if on else 0}]")
    return states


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
# Noise and feature computation (identical to advanced fault script)
# =============================================================================

def _noise_arr(vals, sigma, rng):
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
                scale = 1.0 - np.log10(p)
                s_mag = np.sqrt((0.003 * scale / 3.0)**2 + TVE_COMP**2) * np.abs(m)
                s_ang = np.degrees(np.sqrt((CTVT_ANG_1SIG * scale)**2 + TVE_COMP**2))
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
    a   = _A_OP
    out = pd.DataFrame(index=raw.index)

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


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 65)
    print("EPRI Ckt7 - Advanced PMU Normal Operations - 500 Samples")
    print(f"  DG seed: {DG_SEED}   DG count: {DG_COUNT}")
    print(f"  PMUs: {N_PMUS}   CT log-linear 0.3->0.6% + VT 0.3% + TVE 0.3%")
    print(f"  Load: L1~U({L1_MIN},{L1_MAX}) x L2~U({L2_MIN},{L2_MAX}) per customer")
    print(f"  Caps: P_on = {CAP_P_BASE} + {CAP_P_SLOPE}*L1 (controls disabled)")
    print(f"  SM dropout: None (supply uninterrupted)")
    print("=" * 65)

    os.makedirs(OUT_DIR, exist_ok=True)

    # [1] Compile
    print("\n[1] Compiling base circuit...")
    dss.Basic.Start(0)
    dss.Command(f'Redirect "{MASTER}"')
    dss.Command("Set VoltageBases=[115, 12.47, 0.48]")
    dss.Command("CalcVoltageBases")
    dss.Command("Solve")
    print(f"    Circuit : {dss.Circuit.Name()}")
    print(f"    Converged: {dss.Solution.Converged()}")

    # [2] Place DGs (numpy RNG - matches assign_ct_ratings.py)
    print(f"\n[2] Placing {DG_COUNT} Cat 3520 DGs (10% penetration)...")
    mv_buses = get_3phase_mv_buses()
    rng_dg   = np.random.default_rng(DG_SEED)
    dg_buses = list(rng_dg.choice(mv_buses, size=DG_COUNT, replace=False))
    for bus in dg_buses:
        add_dg(bus)
    dss.Command("Solve")
    print(f"    DGs placed. Converged: {dss.Solution.Converged()}")

    # [3] Capture allocated base loads and capacitor control
    print("\n[3] Capturing allocated base loads and capacitor control...")
    load_list = capture_base_loads()
    base_total = sum(kw for _, kw in load_list) / 1000.0
    dss.Command("set loadmult=1.0")
    n_cc = disable_capcontrols()
    print(f"    {len(load_list)} loads captured (allocated peak {base_total:.1f} MW)")
    print(f"    {n_cc} CapControl elements disabled")

    # [4] Smart meters
    print("\n[4] Loading smart meter locations...")
    sm_list = load_smart_meters()
    sm_ids  = [sm[0] for sm in sm_list]
    print(f"    {len(sm_list)} smart meters loaded")

    pmu_labels = [lbl for lbl, _ in PMU_LINES]
    raw_cols   = _raw_cols(pmu_labels, sm_ids)
    fieldnames = META_COLS + raw_cols
    rng_scn    = np.random.default_rng(DG_SEED + 1)

    raw_dir  = os.path.join(OUT_DIR, "raw")
    raw_path = os.path.join(raw_dir, "results.csv")
    os.makedirs(raw_dir, exist_ok=True)

    # [5] Run samples
    print(f"\n[5] Running {N_SAMPLES} normal-operation samples...")
    rows        = []
    n_converged = 0

    with open(raw_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for i in range(N_SAMPLES):
            l1     = float(rng_scn.uniform(L1_MIN, L1_MAX))
            l2_arr = rng_scn.uniform(L2_MIN, L2_MAX, size=len(load_list))
            set_sample_loads(load_list, l1, l2_arr)
            cap_states = set_cap_states(rng_scn, l1)

            dss.Command("set controlmode=static")
            dss.Command("set maxcontroliter=100")
            dss.Command("Solve")
            converged = dss.Solution.Converged()
            state     = read_state(sm_list) if converged else None

            row = {
                "sample_id":      f"N{i + 1:04d}",
                "fault_type":     "no_fault",
                "fault_bus":      "",
                "zone":           0,
                "impedance_type": "",
                "r_ground":       "",
                "r_phase":        "",
                "load_L1":        round(l1, 6),
                "cap_CP_NR_613":  cap_states.get("CP-NR-613",  False),
                "cap_CP_85W_900": cap_states.get("CP-85W-900", False),
                "converged":      converged,
            }

            if converged:
                # pre and flt observe the same steady state; noise applied
                # later draws independently for the two copies
                for k, v in state.items():
                    row[f"pre_{k}"] = v
                    row[f"flt_{k}"] = v
                n_converged += 1
            else:
                row.update({c: "" for c in raw_cols})

            writer.writerow(row)
            f.flush()
            rows.append(row)

            if (i + 1) % 50 == 0 or (i + 1) == N_SAMPLES:
                print(f"    {i + 1:3d}/{N_SAMPLES}  L1={l1:.3f}  "
                      f"caps={cap_states.get('CP-NR-613', False)}/"
                      f"{cap_states.get('CP-85W-900', False)}  "
                      f"converged={converged}",
                      flush=True)

    print(f"\n    Raw phasor data saved -> {raw_path}")
    print(f"    Converged: {n_converged}/{N_SAMPLES}")

    raw_df  = pd.DataFrame(rows)
    meta_df = raw_df[META_COLS]

    # [6] Clean feature dataset (deltas exactly zero)
    print("\n[6] Computing clean feature dataset...")
    feat_cols   = _feat_cols(pmu_labels, sm_ids)
    clean_feats = compute_features(raw_df, pmu_labels, sm_ids)
    clean_out   = pd.concat([meta_df, clean_feats], axis=1)[META_COLS + feat_cols]

    clean_dir = os.path.join(OUT_DIR, "clean")
    os.makedirs(clean_dir, exist_ok=True)
    clean_path = os.path.join(clean_dir, "results.csv")
    clean_out.to_csv(clean_path, index=False)
    print(f"    Clean features saved -> {clean_path}")

    # [7] Degraded (noise only, no dropout) + ablation datasets
    print("\n[7] Generating noise-only ablation datasets...")
    seed = int(round(DG_SEED)) * 1000   # 2025000
    noisy_raw, _ = apply_noise_to_raw(raw_df, pmu_labels, sm_ids, seed)
    deg_feats = compute_features(noisy_raw, pmu_labels, sm_ids)
    deg_full  = pd.concat([meta_df, deg_feats], axis=1)
    print(f"    Noise applied (seed={seed}), no dropout")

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

    # [8] Summary
    total_cols_max = len(META_COLS) + N_PMUS * len(_FEAT_SUFFIXES) + len(sm_feat_cols)
    print("\n" + "=" * 65)
    print("DONE")
    print(f"  Raw phasors      : {raw_path}")
    print(f"  Clean features   : {clean_path}")
    print(f"  Degraded datasets: {N_PMUS:02d}_PMUs/ down to 01_PMUs/")
    print(f"  Samples          : {N_SAMPLES}")
    print(f"  Max columns      : {total_cols_max}  "
          f"({len(META_COLS)} meta + {N_PMUS*len(_FEAT_SUFFIXES)} PMU + {len(sm_feat_cols)} SM)")
    print("=" * 65)


if __name__ == "__main__":
    main()
