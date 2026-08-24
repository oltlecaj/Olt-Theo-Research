"""
add_fuses_2level.py
===================
Two-level lateral protection for EPRI Ckt7.

Level 1 (laterals tapping off the main trunk)      : rating = 2.5 x peak current
Level 2 (sub-laterals tapping off those laterals)  : rating = 2.0 x peak current
both rounded UP to the next standard EEI-NEMA link.

Laterals are found by a RECURSIVE MAX-CURRENT SPINE, not by "every downstream
line": walk the trunk from the substation always taking the highest-current
branch; every branch that departs that spine is a level-1 lateral. Repeat
inside each lateral to find its own spine; departures are level-2 sub-laterals.
Without this, a tap bus's through-path gets mistaken for a lateral (it would
"serve" the whole feeder downstream of it).

Dead branches (no load, or no current) are skipped -- nothing to protect.

COORDINATION: a child fuse and its parent carry the SAME fault current (they
are in series), so selectivity comes only from the TCC curves / link ratio.
We require parent >= COORD_RATIO x child and bump the parent up the standard
link ladder where needed; pairs that still cannot coordinate are reported.

Outputs:
  02_Base_Allocated/Fuses_ckt7_2level.dss
  02_Base_Allocated/Master_ckt7_fused2.dss
  fuse_sizing_2level.csv         (line, tap, level, ratings, downstream counts)
"""
import csv
from collections import defaultdict, deque
import opendssdirect as dss

MASTER_SIM = r"C:\EPRI_Ckt7_DER_Project\02_Base_Allocated\Master_ckt7_sim.dss"
DSSDIR     = r"C:\EPRI_Ckt7_DER_Project\02_Base_Allocated"
FUSES      = DSSDIR + r"\Fuses_ckt7_2level.dss"
MASTER     = DSSDIR + r"\Master_ckt7_fused2.dss"
OUTCSV     = r"C:\EPRI_Ckt7_DER_Project\fuse_sizing_2level.csv"
SM_CSV     = r"C:\EPRI_Ckt7_DER_Project\smart_meter_locations.csv"

STD_LINKS   = [6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 65, 80, 100, 140, 200]
# One sizing rule at every level (2.5 x peak load), as utilities actually do --
# downstream fuses come out smaller because they serve less load, not because a
# different multiplier is applied. Selectivity is then restored by raising the
# UPSTREAM link where the parent/child ratio is too tight (see COORD_RATIO).
MULT        = {1: 2.5, 2: 2.5}
COORD_RATIO = 2.0        # parent link must be >= this x child link


def pick_link(amps, mult):
    target = mult * amps
    for s in STD_LINKS:
        if s >= target:
            return s, target
    return STD_LINKS[-1], target


dss.Basic.Start(0)
dss.Command(f'Redirect "{MASTER_SIM}"')
dss.Command("Set VoltageBases=[115, 12.47, 0.48]"); dss.Command("CalcVoltageBases")
dss.Command("set loadmult=1.0"); dss.Command("set controlmode=static")
dss.Command("set maxcontroliter=100"); dss.Command("Solve")
print(f"peak solve converged: {dss.Solution.Converged()}")

# ---------------- graph ----------------
adj = defaultdict(list); lines = {}
i = dss.Lines.First()
while i > 0:
    nm = dss.Lines.Name().upper()
    b1 = dss.Lines.Bus1().split(".")[0].upper(); b2 = dss.Lines.Bus2().split(".")[0].upper()
    ph = dss.Lines.Phases(); dss.Circuit.SetActiveElement(f"Line.{nm}")
    en = dss.CktElement.Enabled()
    im = max(dss.CktElement.CurrentsMagAng()[0:2*ph:2]) if en and ph else 0.0
    lines[nm] = dict(b1=b1, b2=b2, ph=ph, i=im)
    if en:
        adj[b1].append((b2, "L", nm)); adj[b2].append((b1, "L", nm))
    i = dss.Lines.Next()
i = dss.Transformers.First()
while i > 0:
    nm = dss.Transformers.Name().upper(); dss.Circuit.SetActiveElement(f"Transformer.{nm}")
    bs = [b.split(".")[0].upper() for b in dss.CktElement.BusNames()]
    for a in range(len(bs)):
        for b in range(a+1, len(bs)):
            adj[bs[a]].append((bs[b], "T", nm)); adj[bs[b]].append((bs[a], "T", nm))
    i = dss.Transformers.Next()

dss.Meters.First(); el = dss.Meters.MeteredElement(); tm = dss.Meters.MeteredTerminal()
dss.Circuit.SetActiveElement(el)
SUBST = dss.CktElement.BusNames()[tm-1].split(".")[0].upper()

parent = {SUBST: None}; q = deque([SUBST])
while q:
    x = q.popleft()
    for nb, k, nm in adj[x]:
        if nb not in parent:
            parent[nb] = (x, nm, k); q.append(nb)

sm_at = defaultdict(int)
for r in csv.DictReader(open(SM_CSV)):
    sm_at[r["Bus1"].split(".")[0].upper()] += 1
nload = defaultdict(int); kw_at = defaultdict(float)
i = dss.Loads.First()
while i > 0:
    nm = dss.Loads.Name(); kw = dss.Loads.kW(); dss.Circuit.SetActiveElement(f"Load.{nm}")
    b = dss.CktElement.BusNames()[0].split(".")[0].upper()
    nload[b] += 1; kw_at[b] += kw
    i = dss.Loads.Next()


def kids(b):
    return [(lines[nm]["i"], nm, nb) for nb, k, nm in adj[b]
            if k == "L" and parent.get(nb) and parent[nb][0] == b]

def subtree(b):
    seen = {b}; qq = deque([b])
    while qq:
        x = qq.popleft()
        for nb, k, nm in adj[x]:
            if nb not in seen and parent.get(nb) and parent[nb][0] == x:
                seen.add(nb); qq.append(nb)
    return seen

def spine(start):
    """Max-current walk from `start`; returns branches departing that spine."""
    cur = start; dep = []
    while True:
        ks = kids(cur)
        if not ks:
            break
        ks.sort(reverse=True)
        dep += [(cur, nm, nb, a) for a, nm, nb in ks[1:]]
        _, nm, nb = ks[0]; cur = nb
    return dep


# ---------------- two-level inventory ----------------
rows = []
for tap, nm, head, amps in spine(SUBST):                 # level 1
    ds = subtree(head)
    rows.append(dict(level=1, tap=tap, line=nm, head=head, ph=lines[nm]["ph"], amps=amps,
                     loads=sum(nload.get(x, 0) for x in ds),
                     kw=sum(kw_at.get(x, 0.0) for x in ds),
                     sms=sum(sm_at.get(x, 0) for x in ds), parent_line=""))
    for t2, nm2, h2, a2 in spine(head):                  # level 2
        ds2 = subtree(h2)
        rows.append(dict(level=2, tap=t2, line=nm2, head=h2, ph=lines[nm2]["ph"], amps=a2,
                         loads=sum(nload.get(x, 0) for x in ds2),
                         kw=sum(kw_at.get(x, 0.0) for x in ds2),
                         sms=sum(sm_at.get(x, 0) for x in ds2), parent_line=nm))

rows = [r for r in rows if r["loads"] > 0 and r["amps"] > 0]
for r in rows:
    r["mult"] = MULT[r["level"]]
    r["link"], r["target"] = pick_link(r["amps"], r["mult"])

# ---------------- coordination: parent >= COORD_RATIO x child ----------------
by_line = {r["line"]: r for r in rows}
issues = []
for r in sorted(rows, key=lambda r: -r["level"]):        # children first
    p = by_line.get(r["parent_line"])
    if not p:
        continue
    need = COORD_RATIO * r["link"]
    if p["link"] < need:
        bumped = next((s for s in STD_LINKS if s >= need), None)
        if bumped is None:
            issues.append((p["line"], r["line"], p["link"], r["link"], "no standard link large enough"))
        else:
            issues.append((p["line"], r["line"], p["link"], r["link"], f"parent bumped {p['link']}->{bumped}"))
            p["link"] = bumped

print(f"\nfuses: {len(rows)}  (level-1 {sum(1 for r in rows if r['level']==1)} @{MULT[1]}x, "
      f"level-2 {sum(1 for r in rows if r['level']==2)} @{MULT[2]}x)")
print(f"coordination adjustments: {len(issues)}")
for pl, cl, po, co, msg in issues:
    print(f"   parent {pl} (was {po}T) vs child {cl} ({co}T): {msg}")

# ---------------- write ----------------
with open(FUSES, "w") as f:
    f.write("! Two-level lateral protection for EPRI Ckt7 (add_fuses_2level.py)\n")
    f.write("! level 1 = lateral off trunk, 2.5 x peak;  level 2 = sub-lateral, 2.0 x peak\n")
    f.write("! parent links bumped where needed so parent >= 2x child (series coordination)\n\n")
    f.write('New TCC_Curve.tlink npts=7 C_array=(2, 2.1, 3, 4, 6, 22, 50) '
            'T_array=(300, 100, 10.1, 4, 1.4, 0.1, 0.02)\n\n')
    for r in sorted(rows, key=lambda r: (r["level"], r["line"])):
        f.write(f"New Fuse.F{r['line']} MonitoredObj=Line.{r['line']} MonitoredTerm=1 "
                f"FuseCurve=tlink RatedCurrent={r['link']}   "
                f"! L{r['level']} tap {r['tap']}, {r['amps']:.1f}A x{r['mult']} = {r['target']:.1f}\n")

with open(MASTER, "w") as f:
    f.write("! EPRI Ckt7 simulation master WITH two-level lateral fuses\n")
    f.write("Redirect Master_ckt7_sim.dss\n")
    f.write("Redirect Fuses_ckt7_2level.dss\n")

with open(OUTCSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["level", "tap", "line", "head", "ph", "amps", "mult",
                                      "target", "link", "loads", "kw", "sms", "parent_line"])
    w.writeheader()
    for r in sorted(rows, key=lambda r: (r["level"], -r["amps"])):
        w.writerow({k: r[k] for k in w.fieldnames})

dss.Basic.Start(0)
dss.Command(f'Redirect "{MASTER}"')
dss.Command("Set VoltageBases=[115, 12.47, 0.48]"); dss.Command("CalcVoltageBases"); dss.Command("Solve")
print(f"\nfused master compiles: converged={dss.Solution.Converged()}  fuses={dss.Fuses.Count()}")
print(f"-> {FUSES}\n-> {MASTER}\n-> {OUTCSV}")
