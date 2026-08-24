"""
trunk_lateral_inventory.py
==========================
Complete inventory of every lateral tapping off the EPRI Ckt7 main trunk.

Trunk = greedy max-current path from the substation at peak load (matches
the thick path in the OpenDSS circuit plot). For each non-trunk line that
departs a trunk bus, BFS downstream (blocked at ALL trunk buses, crossing
service transformers) and count what it feeds.

Output: trunk_laterals.csv + console table.
"""
import opendssdirect as dss
import csv
from collections import defaultdict, deque

MASTER = r"C:\EPRI_Ckt7_DER_Project\02_Base_Allocated\Master_ckt7_sim.dss"
SM_CSV = r"C:\EPRI_Ckt7_DER_Project\smart_meter_locations.csv"
OUTCSV = r"C:\EPRI_Ckt7_DER_Project\trunk_laterals.csv"

dss.Basic.Start(0)
dss.Command(f'Redirect "{MASTER}"')
dss.Command("Set VoltageBases=[115, 12.47, 0.48]")
dss.Command("CalcVoltageBases")
dss.Command("set loadmult=1.0")
dss.Command("set controlmode=static"); dss.Command("set maxcontroliter=100")
dss.Command("Solve")
print(f"Solved at peak, converged: {dss.Solution.Converged()}")

# ---------- graph ----------
adj   = defaultdict(list)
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

loads_at = defaultdict(list)
i = dss.Loads.First()
while i > 0:
    nm = dss.Loads.Name(); kw = dss.Loads.kW()
    dss.Circuit.SetActiveElement(f"Load.{nm}")
    loads_at[dss.CktElement.BusNames()[0].split(".")[0].upper()].append((nm, kw))
    i = dss.Loads.Next()

sm_at = defaultdict(int)
with open(SM_CSV) as f:
    for r in csv.DictReader(f):
        sm_at[r["Bus1"].split(".")[0].upper()] += 1

# ---------- trunk ----------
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
print(f"Substation {substation} -> trunk end {cur}  ({len(trunk)} buses)")

# ---------- laterals ----------
rows = []
claimed = {}      # bus -> lateral tag (overlap detection)
for pos, b in enumerate(trunk):
    for nb, k, nm in adj[b]:
        if k != "L" or nm in trunk_lines or nb in trunk_set:
            continue
        L = lines[nm]
        # BFS downstream, blocked at every trunk bus
        seen = {nb}; q = deque([nb]); xf = set()
        while q:
            x = q.popleft()
            for yb, yk, ynm in adj[x]:
                if yb in trunk_set or yb in seen:
                    continue
                if yk == "T":
                    xf.add(ynm)
                seen.add(yb); q.append(yb)
        overlap = sorted({claimed[x] for x in seen if x in claimed})
        for x in seen:
            claimed.setdefault(x, nm)
        dn = [(n, kw) for x in seen for n, kw in loads_at.get(x, [])]
        rows.append(dict(pos=pos, tap=b, line=nm, head=nb, ph=L["ph"], amps=L["i"],
                         buses=len(seen), xfmrs=len(xf), loads=len(dn),
                         kw=sum(kw for _, kw in dn),
                         sms=sum(sm_at.get(x, 0) for x in seen),
                         note=("shares path w/ " + ",".join(overlap)) if overlap else ""))

# direct-on-trunk service transformers (loads served without a lateral line)
direct = []
for b in trunk:
    for nb, k, nm in adj[b]:
        if k == "T" and nb not in trunk_set:
            seen = {nb}; q = deque([nb])
            while q:
                x = q.popleft()
                for yb, yk, ynm in adj[x]:
                    if yb in trunk_set or yb in seen: continue
                    seen.add(yb); q.append(yb)
            dn = [(n, kw) for x in seen for n, kw in loads_at.get(x, [])]
            if dn:
                direct.append((b, nm, len(dn), sum(kw for _, kw in dn)))
# loads connected straight onto trunk buses
onbus = [(b, n, kw) for b in trunk for n, kw in loads_at.get(b, [])]

# ---------- report ----------
hdr = f"{'#':>3} {'trunk_bus':<10} {'lateral':<8} {'ph':>2} {'amps':>7} {'loads':>5} {'kW':>9} {'SMs':>4} {'xfmr':>4}  note"
print("\n" + hdr); print("-" * len(hdr))
for r in sorted(rows, key=lambda r: r["pos"]):
    print(f"{r['pos']:>3} {r['tap']:<10} {r['line']:<8} {r['ph']:>2} {r['amps']:>7.1f} "
          f"{r['loads']:>5} {r['kw']:>9.1f} {r['sms']:>4} {r['xfmrs']:>4}  {r['note']}")

with open(OUTCSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["pos", "tap", "line", "head", "ph", "amps",
                                      "buses", "xfmrs", "loads", "kw", "sms", "note"])
    w.writeheader()
    for r in sorted(rows, key=lambda r: r["pos"]):
        w.writerow(r)

print(f"\nTotals: {len(rows)} laterals off {len({r['tap'] for r in rows})} trunk buses")
print(f"  3-phase: {sum(1 for r in rows if r['ph']==3)}   "
      f"2-phase: {sum(1 for r in rows if r['ph']==2)}   "
      f"1-phase: {sum(1 for r in rows if r['ph']==1)}")
print(f"  lateral-served load : {sum(r['kw'] for r in rows)/1000:.2f} MW  "
      f"({sum(r['loads'] for r in rows)} loads, {sum(r['sms'] for r in rows)} smart meters)")
print(f"  direct trunk xfmrs  : {len(direct)}  ({sum(d[3] for d in direct)/1000:.2f} MW)")
print(f"  loads on trunk buses: {len(onbus)}  ({sum(kw for _,_,kw in onbus)/1000:.2f} MW)")
print(f"\nCSV -> {OUTCSV}")
