"""
nodg_normal_raw.py
==================
No-DG normal operations raw: 500 samples, no DG, feeder loads scaled by the
two-layer model with the ~71 MW substation lump held fixed.
Output: PMU_dataset_v2/NoDG_lines/Clean/raw/results.csv  (pre == flt)
"""
import os
import csv
import numpy as np
import opendssdirect as dss
import advanced_pmu_fault_simulation as fs

OUT = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2\NoDG_lines\Clean"
os.makedirs(os.path.join(OUT, "raw"), exist_ok=True)
N_SAMPLES = 500

META = ["sample_id", "fault_type", "fault_bus", "zone", "impedance_type",
        "r_ground", "r_phase", "load_L1", "cap_CP_NR_613", "cap_CP_85W_900",
        "converged"]

print("EPRI Ckt7 - NO-DG normal operations raw (500 samples)")
dss.Basic.Start(0)
dss.Command(f'Redirect "{fs.MASTER}"')
dss.Command("Set VoltageBases=[115, 12.47, 0.48]")
dss.Command("CalcVoltageBases")
dss.Command("Solve")

load_list = fs.capture_base_loads()
feeder_loads, lump_loads = fs.partition_loads(load_list)
fs.set_event_loads(lump_loads, 1.0, np.ones(len(lump_loads)))   # lump held fixed
dss.Command("set loadmult=1.0")
fs.disable_capcontrols()
dss.Command("set controlmode=static")
dss.Command("set maxcontroliter=100")
dss.Command("Solve")
print(f"Setup done. feeder {len(feeder_loads)} = {sum(k for _,k in feeder_loads)/1000:.2f} MW "
      f"(scaled);  lump {len(lump_loads)} = {sum(k for _,k in lump_loads)/1000:.2f} MW (fixed). "
      f"Converged: {dss.Solution.Converged()}")

pmu_labels = [lbl for lbl, _ in fs.PMU_LINES]
sm_list    = fs.load_smart_meters()
sm_ids     = [s[0] for s in sm_list]
raw_cols   = fs._raw_cols(pmu_labels, sm_ids)
rng_scn    = np.random.default_rng(fs.DG_SEED + 1)

path = os.path.join(OUT, "raw", "results.csv")
n_conv = 0
with open(path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=META + raw_cols)
    w.writeheader()
    for i in range(N_SAMPLES):
        l1     = float(rng_scn.uniform(fs.L1_MIN, fs.L1_MAX))
        l2_arr = rng_scn.uniform(fs.L2_MIN, fs.L2_MAX, size=len(feeder_loads))
        fs.set_event_loads(feeder_loads, l1, l2_arr)           # feeder only; lump fixed
        cap_states = fs.set_cap_states(rng_scn, l1)

        dss.Command("set controlmode=static")
        dss.Command("set maxcontroliter=100")
        dss.Command("Solve")
        ok    = dss.Solution.Converged()
        state = fs.read_state(sm_list) if ok else None

        row = {"sample_id": f"N{i+1:04d}", "fault_type": "no_fault",
               "fault_bus": "", "zone": 0, "impedance_type": "",
               "r_ground": "", "r_phase": "", "load_L1": round(l1, 6),
               "cap_CP_NR_613":  cap_states.get("CP-NR-613",  False),
               "cap_CP_85W_900": cap_states.get("CP-85W-900", False),
               "converged": ok}
        if ok:
            for k, v in state.items():
                row[f"pre_{k}"] = v
                row[f"flt_{k}"] = v
            n_conv += 1
        else:
            row.update({c: "" for c in raw_cols})
        w.writerow(row); f.flush()
        if (i + 1) % 50 == 0 or (i + 1) == N_SAMPLES:
            print(f"    {i+1:3d}/{N_SAMPLES}  converged={n_conv}", flush=True)

print(f"\nDONE -> {path}")
