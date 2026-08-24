"""
nodg_fault_raw.py
=================
No-DG fault run: identical 2000 events / seeds / load draws as
advanced_pmu_fault_simulation.py but WITHOUT any DG placement.
Writes raw phasors + fused-lateral during-fault currents in one pass.

Outputs (PMU_dataset_v2/NoDG/Faulty/):
  raw/results.csv       pre+during phasors, 19 PMUs + 867 SMs
  lateral_currents.csv  during-fault amps through each fused lateral
"""
import os
import csv
import numpy as np
import opendssdirect as dss
import advanced_pmu_fault_simulation as fs

OUT = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2\NoDG\Faulty"
os.makedirs(os.path.join(OUT, "raw"), exist_ok=True)

with open(r"C:\EPRI_Ckt7_DER_Project\fuse_sizing_nodg.csv") as f:
    FUSED = [r["line"].upper() for r in csv.DictReader(f)]

print("=" * 60)
print("EPRI Ckt7 - NO-DG fault raw generation (2000 events)")
print("=" * 60)

dss.Basic.Start(0)
dss.Command(f'Redirect "{fs.MASTER}"')
dss.Command("Set VoltageBases=[115, 12.47, 0.48]")
dss.Command("CalcVoltageBases")
dss.Command("Solve")
print(f"[1] Compiled. Converged: {dss.Solution.Converged()}")

mv_buses   = fs.get_3phase_mv_buses()
mv_bus_set = set(mv_buses)
adj, _     = fs.build_mv_adjacency(mv_bus_set)
bus_zone   = fs.build_bus_zone_map(adj, mv_bus_set)
faults     = fs.build_fault_list(mv_buses, bus_zone)
print(f"[2] {len(mv_buses)} MV buses, {len(faults)} faults (same list as DG runs)")

# NO DG placement.
load_list = fs.capture_base_loads()
dss.Command("set loadmult=1.0")
fs.disable_capcontrols()
fs.init_fault_slots(mv_buses[0])
dss.Command("set controlmode=static")
dss.Command("set maxcontroliter=100")
dss.Command("Solve")
print(f"[3] {len(load_list)} loads captured. Base converged: {dss.Solution.Converged()}")

lat_ph = {}
for ln in FUSED:
    dss.Circuit.SetActiveElement(f"Line.{ln}")
    lat_ph[ln] = dss.CktElement.NumPhases()

pmu_labels = [lbl for lbl, _ in fs.PMU_LINES]
sm_list    = fs.load_smart_meters()
sm_ids     = [s[0] for s in sm_list]
raw_cols   = fs._raw_cols(pmu_labels, sm_ids)
fieldnames = fs.META_COLS + raw_cols
rng_scn    = np.random.default_rng(fs.FAULT_SEED + 1)

raw_path = os.path.join(OUT, "raw", "results.csv")
lat_path = os.path.join(OUT, "lateral_currents.csv")
n_conv = 0

with open(raw_path, "w", newline="") as fr, open(lat_path, "w", newline="") as fl:
    wr = csv.DictWriter(fr, fieldnames=fieldnames)
    wr.writeheader()
    wl = csv.writer(fl)
    wl.writerow(["fault_id", "converged"] + FUSED)

    for i, fault in enumerate(faults):
        l1     = float(rng_scn.uniform(fs.L1_MIN, fs.L1_MAX))
        l2_arr = rng_scn.uniform(fs.L2_MIN, fs.L2_MAX, size=len(load_list))
        fs.set_event_loads(load_list, l1, l2_arr)
        cap_states = fs.set_cap_states(rng_scn, l1)

        dss.Command("set controlmode=static")
        dss.Command("set maxcontroliter=100")
        dss.Command("Solve")
        pre_ok = dss.Solution.Converged()
        pre    = fs.read_state(sm_list) if pre_ok else None

        dss.Command("set controlmode=off")
        fs.apply_fault(fault)
        dss.Command("Solve")
        flt_ok = dss.Solution.Converged()
        flt    = fs.read_state(sm_list) if flt_ok else None

        amps = []
        for ln in FUSED:
            if flt_ok:
                dss.Circuit.SetActiveElement(f"Line.{ln}")
                cm = dss.CktElement.CurrentsMagAng()
                amps.append(f"{max(cm[0:2*lat_ph[ln]:2]):.2f}")
            else:
                amps.append("")
        fs.clear_faults()

        ok = pre_ok and flt_ok
        row = {
            "fault_id": fault["fault_id"], "fault_type": fault["fault_type"],
            "fault_bus": fault["fault_bus"], "zone": fault["zone"],
            "impedance_type": fault["impedance_type"],
            "r_ground": fault["r_ground"], "r_phase": fault["r_phase"],
            "load_L1": round(l1, 6),
            "cap_CP_NR_613":  cap_states.get("CP-NR-613",  False),
            "cap_CP_85W_900": cap_states.get("CP-85W-900", False),
            "converged": ok,
        }
        if ok:
            for k, v in pre.items():
                row[f"pre_{k}"] = v
            for k, v in flt.items():
                row[f"flt_{k}"] = v
            n_conv += 1
        else:
            row.update({c: "" for c in raw_cols})

        wr.writerow(row); fr.flush()
        wl.writerow([fault["fault_id"], ok] + amps); fl.flush()

        if (i + 1) % 100 == 0 or (i + 1) == len(faults):
            print(f"    {i+1:4d}/{len(faults)}  converged={n_conv}", flush=True)

print(f"\nDONE  raw -> {raw_path}\n      lateral currents -> {lat_path}")
