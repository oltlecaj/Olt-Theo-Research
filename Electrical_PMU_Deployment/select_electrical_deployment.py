"""
select_electrical_deployment.py
===============================
Electrically separated 7-PMU deployment on the Ckt7 upside-down T (equal |Z1| spacing).

Rule (confirmed by the user, 2026-12-02):
  stem  (substation CKT7 -> junction 181918): 4 PMUs at 0, 1/3, 2/3, 1 of the stem's
        cumulative |Z1| measured from the substation  (substation PMU, 2 between, junction PMU)
  arm A (junction -> far end 182162): cumulative |Z1| from the junction divided by 2;
        PMUs at 1/2 and 1 (the junction PMU already covers 0)
  arm B (junction -> far end 158676): same procedure with 1 PMU -> at 1 (the far end)

Implementation (fixed before any results, see CONTEXT_NEXT_CHAT.md section 3):
  * |Z1| = magnitude of the cumulative COMPLEX positive-sequence impedance along the path,
    three-phase lines only, source impedance excluded (junction_impedance.py tree).
  * snap = path bus whose cumulative |Z1| is nearest the target (target/snapped/miss reported)
  * mount line = the three-phase line ENTERING the snapped bus; substation PMU on Line.333
  * bus1_is_upstream recorded; dgsweep_fault_raw.py measures at the upstream terminal
  * CT = baseline rule (all loads x L1 in [0.2..1.1], all caps on, no DG, I_peak/0.7 rounded
    up to a standard ratio); first verified to reproduce ct_ratings_nodg.csv for all 19 PMU lines
  * analytic pairs = consecutive along each path: (E1,E2)(E2,E3)(E3,E4)(E4,E5)(E5,E6)(E4,E7)
Writes electrical_deployment.csv next to this script.

--loaded  (user, 2026-12-02): "only consider the loaded feeder".
  1. prune every three-phase branch with NO load beyond it (0 kW reachable downstream through
     lines AND transformers); 17 such dead-end branches on the feeder
  2. arm end = remaining bus with the HIGHEST cumulative |Z1| from the junction (impedance, not km)
  3. same equal-|Z1| steps and snapping as above
  Trunk and arm A are unchanged by this (their ends carry load); arm B's end moves from the
  unloaded stub 158676 to 181894. Writes electrical_loaded_deployment.csv.
"""
import sys, os, csv, io, contextlib
sys.path.insert(0, r"C:\EPRI_Ckt7_DER_Project")
sys.path.insert(0, r"C:\EPRI_Ckt7_DER_Project\Topology_PMU_Deployment")
import numpy as np, opendssdirect as dss, advanced_pmu_fault_simulation as fs
with contextlib.redirect_stdout(io.StringIO()):
    import junction_impedance as JI          # builds the 3-phase tree (par, e, path, arms)

HERE = os.path.dirname(os.path.abspath(__file__))
STD_CT = [50, 100, 200, 400, 600, 800, 1200, 1500, 2000, 3000]
L1_GRID = [0.2, 0.35, 0.5, 0.65, 0.8, 0.95, 1.1]
up = lambda t: next((s for s in STD_CT if s >= t), STD_CT[-1])
TOPO_LINES = {r["mount_line"].upper(): r["label"] for r in
              csv.DictReader(open(r"C:\EPRI_Ckt7_DER_Project\Topology_PMU_Deployment\topology_deployment.csv"))}


def profile(a, b):
    """[(bus, |cum Z1| from a, cum km from a, line entering bus)] along tree path a -> b."""
    out, z, L = [], 0j, 0.0
    for i, x in enumerate(JI.path(a, b)):
        if i:
            _, l, z1, _ = JI.e[x]; z += z1; L += l
        out.append((x, abs(z), L, JI.e[x][0] if x in JI.e else None))
    return out


LOADED = "--loaded" in sys.argv
SUB, JUNC = JI.SUB, JI.J


def kw_below():
    """-> f(b): kW reachable from three-phase bus b without passing back through its parent
    (follows lines AND transformers, so service-transformer loads are counted)."""
    adj = {}
    for cls in ("Lines", "Transformers"):
        m = getattr(dss, cls); i = m.First()
        while i > 0:
            dss.Circuit.SetActiveElement(f"{cls[:-1]}.{m.Name()}")
            if dss.CktElement.Enabled():
                bs = [x.split(".")[0].upper() for x in dss.CktElement.BusNames()]
                for a in bs:
                    adj.setdefault(a, set()).update(x for x in bs if x != a)
            i = m.Next()
    lkw = {}; i = dss.Loads.First()
    while i > 0:
        dss.Circuit.SetActiveElement(f"Load.{dss.Loads.Name()}")
        x = dss.CktElement.BusNames()[0].split(".")[0].upper(); lkw[x] = lkw.get(x, 0.0) + dss.Loads.kW()
        i = dss.Loads.Next()
    def f(b):
        seen = {b, JI.par[b]}; st = [b]; tot = 0.0
        while st:
            x = st.pop(); tot += lkw.get(x, 0.0)
            for n in adj.get(x, ()):
                if n not in seen: seen.add(n); st.append(n)
        return tot
    return f


def zJ(b):
    z = 0j
    for x in JI.path(JUNC, b)[1:]:
        z += JI.e[x][2]
    return abs(z)


stem = profile(SUB, JUNC)
if LOADED:
    kw = kw_below()
    loaded = {b for b in JI.par if b == SUB or kw(b) > 0}
    def arm_end(child):
        return max((b for b in JI.desc(child) if b in loaded), key=zJ)
    endA, endB = arm_end(JI.A["child"]), arm_end(JI.Bm["child"])
    assert kw(JUNC) > 0
else:
    endA, endB = JI.A["far"], JI.Bm["far"]        # first version: farthest in km
armA = profile(JUNC, endA)
armB = profile(JUNC, endB)
print(f"mode: {'LOADED feeder only, arm ends by max |Z1|' if LOADED else 'all buses, arm ends by km'}"
      f" | arm A end {endA} | arm B end {endB}")
km_sub = {b: JI.km_of(b) for b in JI.par}

# (label, section, fraction, profile, parent label)
PLAN = [("E1", "stem", 0.0, stem, ""), ("E2", "stem", 1/3, stem, "E1"),
        ("E3", "stem", 2/3, stem, "E2"), ("E4", "stem", 1.0, stem, "E3"),
        ("E5", "armA", 0.5, armA, "E4"), ("E6", "armA", 1.0, armA, "E5"),
        ("E7", "armB", 1.0, armB, "E4")]
rows = []
for lbl, sec, frac, prof, parent in PLAN:
    if lbl == "E1":
        # feeder-head bridge Line.333 (CKT7 -> 318412, 0.1 m): the line entering 318412,
        # measured at its upstream terminal = the substation bus
        bus, zs, _, line = stem[1]
        assert line == "333", line
        tgt = 0.0
    else:
        tgt = frac*prof[-1][1]
        bus, zs, _, line = min(prof[1:], key=lambda r: abs(r[1]-tgt))
    rows.append(dict(label=lbl, section=sec, step=f"{frac:.4f}", bus=bus, mount_line=line,
                     km=f"{km_sub.get(bus, 0.0):.3f}", z1_target=f"{tgt:.4f}",
                     z1_snapped=f"{zs:.4f}", miss=f"{zs-tgt:+.4f}", parent=parent))

# ---------------------------------------------------------------- CT sizing (baseline rule)
dss.Basic.Start(0); dss.Command(f'Redirect "{fs.MASTER}"')
dss.Command("Set VoltageBases=[115,12.47,0.48]"); dss.Command("CalcVoltageBases"); dss.Command("Solve")
load_list = fs.capture_base_loads()
fs.disable_capcontrols()
for cap in fs.CAPACITOR_NAMES:
    dss.Command(f"Edit Capacitor.{cap} states=[1]")
ones = np.ones(len(load_list))
base_lines = {lbl: ln.upper() for lbl, ln in fs.PMU_LINES}
el_lines = {r["label"]: r["mount_line"].upper() for r in rows}
allL = {**base_lines, **el_lines}
nph, b1 = {}, {}
for k, ln in allL.items():
    dss.Circuit.SetActiveElement(f"Line.{ln}")
    nph[ln] = dss.CktElement.NumPhases(); b1[k] = dss.CktElement.BusNames()[0].split(".")[0].upper()
pk = {k: 0.0 for k in allL}
for l1 in L1_GRID:
    fs.set_event_loads(load_list, l1, ones)
    dss.Command("set controlmode=static"); dss.Command("set maxcontroliter=100"); dss.Command("Solve")
    for k, ln in allL.items():
        dss.Circuit.SetActiveElement(f"Line.{ln}")
        cm = dss.CktElement.CurrentsMagAng()
        pk[k] = max(pk[k], max(cm[0:2*nph[ln]:2]))
ref = {r["pmu"]: (float(r["i_peak"]), int(r["ct"])) for r in
       csv.DictReader(open(r"C:\EPRI_Ckt7_DER_Project\ct_ratings_nodg.csv"))}
bad = [l for l in base_lines if abs(round(pk[l], 1) - ref[l][0]) > 0.15 or up(pk[l]/0.7) != ref[l][1]]
print(f"baseline CT rule reproduced for {len(base_lines)-len(bad)}/{len(base_lines)} existing PMU lines")
if bad:
    sys.exit(f"ABORT: CT rule does not reproduce ct_ratings_nodg.csv for {bad}")

pairs = [(r["parent"], r["label"]) for r in rows if r["parent"]]
for r in rows:
    ln = r["mount_line"].upper(); lbl = r["label"]
    assert nph[ln] == 3, f"{lbl}: mount line {ln} is not three-phase"
    upbus = JI.par[r["bus"]]
    r["i_peak"] = f"{pk[lbl]:.1f}"; r["ct"] = up(pk[lbl]/0.7)
    r["bus1_is_upstream"] = (b1[lbl] == upbus)
    r["same_line_as_baseline"] = next((l for l, x in base_lines.items() if x == ln), "")
    r["same_line_as_topology"] = TOPO_LINES.get(ln, "")
    r["chain_pos"] = int(lbl[1:])
    r["pairs"] = ";".join(f"{a}-{b}" for a, b in pairs if lbl in (a, b))

out = os.path.join(HERE, "electrical_loaded_deployment.csv" if LOADED else "electrical_deployment.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

print(f"\nstem |Z1| {stem[-1][1]:.3f} ohm ({len(stem)} buses) | arm A {armA[-1][1]:.3f} ({len(armA)}) "
      f"| arm B {armB[-1][1]:.3f} ({len(armB)})")
print(f"{'lbl':<4}{'sec':<6}{'step':>6}{'bus':>9}{'line':>9}{'km':>7}{'target':>8}{'snap':>8}{'miss':>8}"
      f"{'I_pk':>8}{'CT':>6}  bus1up  base  topo")
for r in rows:
    print(f"{r['label']:<4}{r['section']:<6}{float(r['step']):>6.3f}{r['bus']:>9}{r['mount_line']:>9}"
          f"{float(r['km']):>7.3f}{float(r['z1_target']):>8.3f}{float(r['z1_snapped']):>8.3f}"
          f"{float(r['miss']):>+8.3f}{float(r['i_peak']):>8.1f}{r['ct']:>6}  {str(r['bus1_is_upstream']):<7}"
          f"{r['same_line_as_baseline']:<6}{r['same_line_as_topology']}")
print("analytic pairs:", pairs)
print("written", out)
