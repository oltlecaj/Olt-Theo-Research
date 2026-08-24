"""
nodg_prep.py
============
No-DG dataset prep: re-derive CT ratings (I_peak/0.7 -> standard) and fuse
sizes (2.5 x operating peak -> standard link) for the feeder WITHOUT DGs,
sweeping L1 = 0.2..1.1 with the corrected allocated-load model.
Writes ct_ratings_nodg.csv and fuse_sizing_nodg.csv.
"""
import csv
import numpy as np
import opendssdirect as dss
import advanced_pmu_fault_simulation as fs

CTCSV   = r"C:\EPRI_Ckt7_DER_Project\ct_ratings_nodg.csv"
FUSECSV = r"C:\EPRI_Ckt7_DER_Project\fuse_sizing_nodg.csv"
OLDFUSE = r"C:\EPRI_Ckt7_DER_Project\fuse_sizing.csv"

STD_CT   = [50, 100, 200, 400, 600, 800, 1200, 1500, 2000, 3000]
STD_LINK = [6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 65, 80, 100, 140, 200]
L1_GRID  = [0.2, 0.35, 0.5, 0.65, 0.8, 0.95, 1.1]

def up(target, std):
    for s in std:
        if s >= target:
            return s
    return std[-1]

with open(OLDFUSE) as f:
    OLD = list(csv.DictReader(f))
FUSED = [r["line"].upper() for r in OLD]

dss.Basic.Start(0)
dss.Command(f'Redirect "{fs.MASTER}"')
dss.Command("Set VoltageBases=[115, 12.47, 0.48]")
dss.Command("CalcVoltageBases")
dss.Command("Solve")
load_list = fs.capture_base_loads()
fs.disable_capcontrols()
for cap in fs.CAPACITOR_NAMES:
    dss.Command(f"Edit Capacitor.{cap} states=[1]")
ones = np.ones(len(load_list))

pmu_lines = {lbl: ln.upper() for lbl, ln in fs.PMU_LINES}
nph = {}
for ln in list(pmu_lines.values()) + FUSED:
    dss.Circuit.SetActiveElement(f"Line.{ln}")
    nph[ln] = dss.CktElement.NumPhases()

pmu_pk = {l: 0.0 for l in pmu_lines}
lat_pk = {l: 0.0 for l in FUSED}
for l1 in L1_GRID:
    fs.set_event_loads(load_list, l1, ones)
    dss.Command("set controlmode=static")
    dss.Command("set maxcontroliter=100")
    dss.Command("Solve")
    for lbl, ln in pmu_lines.items():
        dss.Circuit.SetActiveElement(f"Line.{ln}")
        cm = dss.CktElement.CurrentsMagAng()
        pmu_pk[lbl] = max(pmu_pk[lbl], max(cm[0:2*nph[ln]:2]))
    for ln in FUSED:
        dss.Circuit.SetActiveElement(f"Line.{ln}")
        cm = dss.CktElement.CurrentsMagAng()
        lat_pk[ln] = max(lat_pk[ln], max(cm[0:2*nph[ln]:2]))

print("No-DG CT ratings (I_peak / 0.7 -> standard):")
with open(CTCSV, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["pmu", "line", "i_peak", "ct"])
    for lbl, ln in pmu_lines.items():
        ct = up(pmu_pk[lbl] / 0.7, STD_CT)
        w.writerow([lbl, ln, f"{pmu_pk[lbl]:.1f}", ct])
        print(f"  {lbl:<6} {ln:<8} I_peak={pmu_pk[lbl]:7.1f} A -> {ct}:5")

print("\nNo-DG fuse sizing (2.5 x operating peak):")
rows = []
for r in OLD:
    ln = r["line"].upper()
    tgt = 2.5 * lat_pk[ln]
    link = up(tgt, STD_LINK)
    r2 = dict(r); r2["amps"] = f"{lat_pk[ln]:.1f}"; r2["target"] = f"{tgt:.1f}"; r2["link"] = str(link)
    rows.append(r2)
    print(f"  {ln:<8} pk={lat_pk[ln]:6.1f} A x2.5={tgt:7.1f} -> {link}T   (with-DG was {r['link']}T)")
with open(FUSECSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print(f"\nSaved {CTCSV}\n      {FUSECSV}")
