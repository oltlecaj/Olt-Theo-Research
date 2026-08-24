"""
build_sm_zones.py
=================
Define SMART-METER ZONES (protection groups) for the 2-level fuse scheme.

An "SM zone" is NOT a fault zone. Fault zones (1..19) are trunk line sections
and are the prediction target. An SM zone is the set of meters whose NEAREST
UPSTREAM fuse is a given fuse -- i.e. a protection group.

Why group this way: every meter behind a fuse goes dark together when that
fuse operates, so collectively they carry ONE bit, not N bits. Grouping by
fuse is the minimal sufficient statistic; 867 raw columns is the same
information massively duplicated (and it demonstrably dilutes a tree model).

DISJOINT by construction: fuses nest (a sub-lateral meter sits behind both its
own fuse and the parent lateral's). Assigning each meter to its NEAREST
upstream fuse partitions the meters, and the nesting is preserved in the
PATTERN rather than in overlapping membership:

    sub-lateral fuse operates -> only that child group goes dark
    parent lateral operates   -> parent's own group + ALL descendant groups

Meters with no fuse upstream (fed directly off the trunk) go to group
"UNFUSED" -- they can never go dark from a lateral fuse.

Outputs: sm_zones_2level.json  {fuse_line: [meter ids]}, plus "UNFUSED"
         sm_zone_parent.json   {fuse_line: parent_fuse_line or null}
"""
import csv, json
from collections import defaultdict, deque
import opendssdirect as dss

MASTER_SIM = r"C:\EPRI_Ckt7_DER_Project\02_Base_Allocated\Master_ckt7_sim.dss"
FUSECSV = r"C:\EPRI_Ckt7_DER_Project\fuse_sizing_2level.csv"
SM_CSV  = r"C:\EPRI_Ckt7_DER_Project\smart_meter_locations.csv"
OUTJSON = r"C:\EPRI_Ckt7_DER_Project\sm_zones_2level.json"
PARJSON = r"C:\EPRI_Ckt7_DER_Project\sm_zone_parent.json"

dss.Basic.Start(0)
dss.Command(f'Redirect "{MASTER_SIM}"')
dss.Command("Set VoltageBases=[115, 12.47, 0.48]"); dss.Command("CalcVoltageBases"); dss.Command("Solve")

adj = defaultdict(list); lmeta = {}
i = dss.Lines.First()
while i > 0:
    nm = dss.Lines.Name().upper()
    b1 = dss.Lines.Bus1().split(".")[0].upper(); b2 = dss.Lines.Bus2().split(".")[0].upper()
    dss.Circuit.SetActiveElement(f"Line.{nm}")
    if dss.CktElement.Enabled():
        adj[b1].append((b2, nm)); adj[b2].append((b1, nm))
        lmeta[nm] = (b1, b2)
    i = dss.Lines.Next()
i = dss.Transformers.First()
while i > 0:
    nm = dss.Transformers.Name().upper(); dss.Circuit.SetActiveElement(f"Transformer.{nm}")
    bs = [b.split(".")[0].upper() for b in dss.CktElement.BusNames()]
    for a in range(len(bs)):
        for b in range(a+1, len(bs)):
            adj[bs[a]].append((bs[b], f"X{nm}")); adj[bs[b]].append((bs[a], f"X{nm}"))
    i = dss.Transformers.Next()

dss.Meters.First(); el = dss.Meters.MeteredElement(); tm = dss.Meters.MeteredTerminal()
dss.Circuit.SetActiveElement(el)
SUBST = dss.CktElement.BusNames()[tm-1].split(".")[0].upper()

# parent tree from the substation: parent_line[b] = line used to REACH b
parent_bus, parent_line = {SUBST: None}, {SUBST: None}
q = deque([SUBST])
while q:
    x = q.popleft()
    for nb, nm in adj[x]:
        if nb not in parent_bus:
            parent_bus[nb] = x; parent_line[nb] = nm; q.append(nb)

fuses = list(csv.DictReader(open(FUSECSV)))
FUSE_LINES = {r["line"].upper() for r in fuses}
FUSE_INFO = {r["line"].upper(): r for r in fuses}

def nearest_fuse(bus):
    """Walk from `bus` toward the substation; first fuse line crossed wins."""
    x = bus
    while x is not None and parent_line.get(x) is not None:
        ln = parent_line[x]
        if ln in FUSE_LINES:
            return ln
        x = parent_bus[x]
    return None

groups = defaultdict(list)
missing = 0
for r in csv.DictReader(open(SM_CSV)):
    sid = r.get("Name") or list(r.values())[0]
    b = r["Bus1"].split(".")[0].upper()
    if b not in parent_bus:
        missing += 1; continue
    groups[nearest_fuse(b) or "UNFUSED"].append(sid)

# parent fuse of each fuse (for reference / nesting checks)
par = {}
for ln in FUSE_LINES:
    b1, b2 = lmeta[ln]
    head = b2 if parent_bus.get(b2) == b1 else b1
    up = parent_bus.get(head)
    par[ln] = nearest_fuse(up) if up else None

json.dump({k: sorted(v) for k, v in groups.items()}, open(OUTJSON, "w"), indent=1)
json.dump(par, open(PARJSON, "w"), indent=1)

tot = sum(len(v) for v in groups.values())
print(f"fuses (SM zones): {len(FUSE_LINES)}")
print(f"meters assigned : {tot}  (unreachable: {missing})")
print(f"  in UNFUSED    : {len(groups.get('UNFUSED', []))}")
print(f"  groups w/ >=1 : {sum(1 for k,v in groups.items() if k!='UNFUSED' and v)}")
sizes = sorted((len(v), k) for k, v in groups.items() if k != "UNFUSED")
print(f"  group size: min={sizes[0][0]} median={sizes[len(sizes)//2][0]} max={sizes[-1][0]}")
print(f"\ncheck DISJOINT: sum of groups = {tot}, distinct meters = "
      f"{len({s for v in groups.values() for s in v})}")
print("\nlargest 10 SM zones:")
for n, k in sorted(sizes, reverse=True)[:10]:
    lv = FUSE_INFO[k]["level"] if k in FUSE_INFO else "?"
    print(f"   {k:10} L{lv}  {n:4} meters  (parent fuse: {par.get(k)})")
print(f"\n-> {OUTJSON}\n-> {PARJSON}")
