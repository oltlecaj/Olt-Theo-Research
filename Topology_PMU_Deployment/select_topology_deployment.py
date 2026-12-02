"""
select_topology_deployment.py
=============================
Turns the ranked branch-bus candidates into the 7-PMU topology deployment.

  1. takes the top N_PMU rows of branch_bus_candidates.csv (rank order -> T1..T7)
  2. sizes each CT with EXACTLY the baseline rule from nodg_prep.py:
       all loads scaled by L1 over [0.2 .. 1.1], all capacitors ON, no DG,
       I_peak = max phase current over the sweep, CT = I_peak/0.7 rounded UP
       to [50,100,200,400,600,800,1200,1500,2000,3000]
     and first VERIFIES that this reproduces ct_ratings_nodg.csv for the
     baseline PMU lines (aborts if it does not).
  3. checks whether the sensors lie on one substation-to-leaf path and derives
     the consecutive sensor pairs for the analytic two-ended features.
  4. records whether terminal 1 (bus1) of each mount line is the upstream end,
     since read_state() measures at terminal 1 / bus1 for every PMU.
Writes topology_deployment.csv next to this script.
"""
import sys, os, csv
sys.path.insert(0, r"C:\EPRI_Ckt7_DER_Project")
from collections import defaultdict, deque
import numpy as np, opendssdirect as dss, advanced_pmu_fault_simulation as fs

HERE = os.path.dirname(os.path.abspath(__file__))
N_PMU = 7
STD_CT = [50, 100, 200, 400, 600, 800, 1200, 1500, 2000, 3000]
L1_GRID = [0.2, 0.35, 0.5, 0.65, 0.8, 0.95, 1.1]
up = lambda t: next((s for s in STD_CT if s >= t), STD_CT[-1])

cand = list(csv.DictReader(open(os.path.join(HERE, "branch_bus_candidates.csv"))))[:N_PMU]

dss.Basic.Start(0); dss.Command(f'Redirect "{fs.MASTER}"')
dss.Command("Set VoltageBases=[115,12.47,0.48]"); dss.Command("CalcVoltageBases"); dss.Command("Solve")

# --- tree (same construction as score_branch_buses.py) ---
adj = defaultdict(list)
i = dss.Lines.First()
while i > 0:
    nm = dss.Lines.Name().upper()
    b1 = dss.Lines.Bus1().split(".")[0].upper(); b2 = dss.Lines.Bus2().split(".")[0].upper()
    dss.Circuit.SetActiveElement(f"Line.{nm}")
    if dss.CktElement.Enabled():
        adj[b1].append((b2, nm)); adj[b2].append((b1, nm))
    i = dss.Lines.Next()
dss.Meters.First(); el = dss.Meters.MeteredElement(); tm = dss.Meters.MeteredTerminal()
dss.Circuit.SetActiveElement(el); SUB = dss.CktElement.BusNames()[tm-1].split(".")[0].upper()
par = {SUB: None}; q = deque([SUB])
while q:
    x = q.popleft()
    for nb, nm in adj[x]:
        if nb not in par: par[nb] = x; q.append(nb)
def ancestors(b):
    out = set(); x = par.get(b)
    while x: out.add(x); x = par.get(x)
    return out

# --- CT sizing, baseline rule ---
load_list = fs.capture_base_loads()
fs.disable_capcontrols()
for cap in fs.CAPACITOR_NAMES:
    dss.Command(f"Edit Capacitor.{cap} states=[1]")
ones = np.ones(len(load_list))
base_lines = {lbl: ln.upper() for lbl, ln in fs.PMU_LINES}
topo_lines = {f"T{k}": r["line"].upper() for k, r in enumerate(cand, 1)}
allL = {**base_lines, **topo_lines}
nph = {}
for ln in allL.values():
    dss.Circuit.SetActiveElement(f"Line.{ln}"); nph[ln] = dss.CktElement.NumPhases()
pk = {k: 0.0 for k in allL}
for l1 in L1_GRID:
    fs.set_event_loads(load_list, l1, ones)
    dss.Command("set controlmode=static"); dss.Command("set maxcontroliter=100"); dss.Command("Solve")
    for k, ln in allL.items():
        dss.Circuit.SetActiveElement(f"Line.{ln}")
        cm = dss.CktElement.CurrentsMagAng()
        pk[k] = max(pk[k], max(cm[0:2*nph[ln]:2]))

ref = {r["pmu"]: (float(r["i_peak"]), int(r["ct"])) for r in csv.DictReader(open(r"C:\EPRI_Ckt7_DER_Project\ct_ratings_nodg.csv"))}
bad = [l for l in base_lines if abs(round(pk[l], 1) - ref[l][0]) > 0.15 or up(pk[l]/0.7) != ref[l][1]]
print(f"baseline CT rule reproduced for {len(base_lines)-len(bad)}/{len(base_lines)} existing PMU lines")
if bad:
    sys.exit(f"ABORT: CT rule does not reproduce ct_ratings_nodg.csv for {bad}")

# --- path / pairs ---
rows = []
for k, r in enumerate(cand, 1):
    b = r["bus"].upper(); ln = r["line"].upper()
    dss.Circuit.SetActiveElement(f"Line.{ln}")
    bus1 = dss.CktElement.BusNames()[0].split(".")[0].upper()
    same = [l for l, x in base_lines.items() if x == ln]
    rows.append(dict(label=f"T{k}", rank=r["rank"], bus=b, mount_line=ln, km=f"{float(r['km']):.3f}",
                     split=f"{r['s0']}/{r['s1']}", score=r["score"],
                     i_peak=f"{pk[f'T{k}']:.1f}", ct=up(pk[f'T{k}']/0.7),
                     bus1_is_upstream=(bus1 == par.get(b)),
                     same_line_as_baseline=(same[0] if same else "")))
order = sorted(rows, key=lambda r: float(r["km"]))
chain = all(order[j]["bus"] in ancestors(order[j+1]["bus"]) for j in range(len(order)-1))
for j, r in enumerate(order, 1): r["chain_pos"] = j
pairs = [(order[j]["label"], order[j+1]["label"]) for j in range(len(order)-1)] if chain else []

out = os.path.join(HERE, "topology_deployment.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); [w.writerow(r) for r in rows]

print(f"\n{'label':<6}{'bus':>8}{'line':>9}{'km':>7}{'split':>9}{'I_peak':>9}{'CT':>6}  bus1 upstream  baseline line")
for r in rows:
    print(f"{r['label']:<6}{r['bus']:>8}{r['mount_line']:>9}{float(r['km']):>7.2f}{r['split']:>9}"
          f"{float(r['i_peak']):>8.1f}A{r['ct']:>6}  {str(r['bus1_is_upstream']):<14} {r['same_line_as_baseline']}")
print(f"\nall {N_PMU} on one substation-to-leaf path: {chain}")
print("chain order (from substation):", " -> ".join(r["label"] for r in order))
print("consecutive pairs for two-ended features:", pairs if pairs else "N/A (not a single chain)")
print("written", out)
