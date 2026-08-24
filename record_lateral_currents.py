"""
record_lateral_currents.py
==========================
Replays the EXACT 2000 fault events of advanced_pmu_fault_simulation.py
(same seeds -> same L1/L2/cap draws, same faults, same solves) and records
the during-fault current through each of the 20 fused laterals. Also saves
the lateral -> downstream smart meter mapping.

Outputs (PMU_dataset_v2/Faulty/):
  lateral_currents.csv        fault_id, converged, one amps column per lateral
  lateral_downstream_sm.json  {lateral_line: [smart_meter_ids...]}
"""
import os
import csv
import json
import numpy as np
from collections import defaultdict, deque
import opendssdirect as dss
import advanced_pmu_fault_simulation as fs

OUTDIR  = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2\Faulty"
FUSECSV = r"C:\EPRI_Ckt7_DER_Project\fuse_sizing.csv"
SM_CSV  = fs.SM_CSV

with open(FUSECSV) as f:
    FUSED = [r["line"].upper() for r in csv.DictReader(f)]
print(f"{len(FUSED)} fused laterals loaded")

# ---------------- compile + native solve (for trunk/mapping, matches inventory) --
dss.Basic.Start(0)
dss.Command(f'Redirect "{fs.MASTER}"')
dss.Command("Set VoltageBases=[115, 12.47, 0.48]")
dss.Command("CalcVoltageBases")
dss.Command("set loadmult=1.0")
dss.Command("set controlmode=static"); dss.Command("set maxcontroliter=100")
dss.Command("Solve")

adj = defaultdict(list)
lines = {}
i = dss.Lines.First()
while i > 0:
    nm = dss.Lines.Name().upper()
    b1 = dss.Lines.Bus1().split(".")[0].upper()
    b2 = dss.Lines.Bus2().split(".")[0].upper()
    ph = dss.Lines.Phases()
    dss.Circuit.SetActiveElement(f"Line.{nm}")
    en = dss.CktElement.Enabled()
    im = max(dss.CktElement.CurrentsMagAng()[0:2*ph:2]) if en and ph else 0.0
    lines[nm] = dict(b1=b1, b2=b2, ph=ph, en=en, i=im)
    if en:
        adj[b1].append((b2, "L", nm)); adj[b2].append((b1, "L", nm))
    i = dss.Lines.Next()
i = dss.Transformers.First()
while i > 0:
    nm = dss.Transformers.Name().upper()
    dss.Circuit.SetActiveElement(f"Transformer.{nm}")
    bs = [b.split(".")[0].upper() for b in dss.CktElement.BusNames()]
    for a in range(len(bs)):
        for b in range(a + 1, len(bs)):
            adj[bs[a]].append((bs[b], "T", nm)); adj[bs[b]].append((bs[a], "T", nm))
    i = dss.Transformers.Next()

sm_at = defaultdict(list)
with open(SM_CSV) as f:
    for r in csv.DictReader(f):
        sm_at[r["Bus1"].split(".")[0].upper()].append(r["SmartMeter_ID"])

dss.Meters.First()
elem = dss.Meters.MeteredElement(); term = dss.Meters.MeteredTerminal()
dss.Circuit.SetActiveElement(elem)
substation = dss.CktElement.BusNames()[term - 1].split(".")[0].upper()
trunk = [substation]; visited = {substation}; trunk_lines = set(); cur = substation
while True:
    cands = [(lines[nm]["i"], nb, nm) for nb, k, nm in adj[cur]
             if k == "L" and nm not in trunk_lines and nb not in visited
             and lines[nm]["i"] > 5.0]
    if not cands:
        break
    cands.sort(reverse=True)
    _, nb, nm = cands[0]
    trunk_lines.add(nm); visited.add(nb); trunk.append(nb); cur = nb
trunk_set = set(trunk)

mapping = {}
for ln in FUSED:
    L = lines[ln]
    head = L["b2"] if L["b1"] in trunk_set else L["b1"]
    seen = {head}; q = deque([head])
    while q:
        x = q.popleft()
        for yb, yk, ynm in adj[x]:
            if yb in trunk_set or yb in seen:
                continue
            seen.add(yb); q.append(yb)
    mapping[ln] = sorted(sm for b in seen for sm in sm_at.get(b, []))
with open(os.path.join(OUTDIR, "lateral_downstream_sm.json"), "w") as f:
    json.dump(mapping, f, indent=1)
n_mapped = sum(len(v) for v in mapping.values())
print(f"Downstream mapping saved: {n_mapped} smart meters across {len(FUSED)} laterals")

# ---------------- replicate the simulation exactly --------------------------------
mv_buses   = fs.get_3phase_mv_buses()
mv_bus_set = set(mv_buses)
adj2, _    = fs.build_mv_adjacency(mv_bus_set)
bus_zone   = fs.build_bus_zone_map(adj2, mv_bus_set)
faults     = fs.build_fault_list(mv_buses, bus_zone)

rng_dg   = np.random.default_rng(fs.DG_SEED)
dg_buses = list(rng_dg.choice(mv_buses, size=fs.DG_COUNT, replace=False))
for bus in dg_buses:
    fs.add_dg(bus)
dss.Command("Solve")

load_list = fs.capture_base_loads()
dss.Command("set loadmult=1.0")
fs.disable_capcontrols()
fs.init_fault_slots(mv_buses[0])
dss.Command("set controlmode=static"); dss.Command("set maxcontroliter=100")
dss.Command("Solve")
print(f"Setup complete ({len(load_list)} loads). Replaying {len(faults)} events...")

rng_scn = np.random.default_rng(fs.FAULT_SEED + 1)
path = os.path.join(OUTDIR, "lateral_currents.csv")
with open(path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["fault_id", "converged"] + FUSED)
    for i, fault in enumerate(faults):
        l1     = float(rng_scn.uniform(fs.L1_MIN, fs.L1_MAX))
        l2_arr = rng_scn.uniform(fs.L2_MIN, fs.L2_MAX, size=len(load_list))
        fs.set_event_loads(load_list, l1, l2_arr)
        fs.set_cap_states(rng_scn, l1)

        dss.Command("set controlmode=static")
        dss.Command("set maxcontroliter=100")
        dss.Command("Solve")
        dss.Command("set controlmode=off")
        fs.apply_fault(fault)
        dss.Command("Solve")
        ok = dss.Solution.Converged()

        amps = []
        for ln in FUSED:
            if ok:
                dss.Circuit.SetActiveElement(f"Line.{ln}")
                ph = lines[ln]["ph"]
                cm = dss.CktElement.CurrentsMagAng()
                amps.append(f"{max(cm[0:2*ph:2]):.2f}")
            else:
                amps.append("")
        fs.clear_faults()
        w.writerow([fault["fault_id"], ok] + amps)
        f.flush()
        if (i + 1) % 100 == 0 or (i + 1) == len(faults):
            print(f"  {i+1:4d}/{len(faults)}", flush=True)

print(f"\nSaved -> {path}")
