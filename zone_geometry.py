"""
zone_geometry.py
================
How big is each fault zone, physically? Specifically zones 7 and 10, which
score 0% with PMUs, with meters, and with class balancing.

Per zone: number of MV buses, total conductor length, number of loads/meters,
distance from the substation, and how many fault events landed there. Sorted
so the problem zones are visible next to the ones that work.
"""
import csv
from collections import defaultdict, deque
import numpy as np
import pandas as pd
import opendssdirect as dss
import advanced_pmu_fault_simulation as fs

RESULTS = (r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
           r"\Final\8PMU\3DG\050pct\results.csv")
SM_CSV = r"C:\EPRI_Ckt7_DER_Project\smart_meter_locations.csv"

dss.Basic.Start(0)
dss.Command(f'Redirect "{fs.MASTER}"')
dss.Command("Set VoltageBases=[115, 12.47, 0.48]")
dss.Command("CalcVoltageBases"); dss.Command("Solve")

mv = fs.get_3phase_mv_buses(); mvs = set(mv)
adj_mv, _ = fs.build_mv_adjacency(mvs)
bus_zone = fs.build_bus_zone_map(adj_mv, mvs)

# line inventory + adjacency
adj = defaultdict(list); lines = []
i = dss.Lines.First()
while i > 0:
    nm = dss.Lines.Name().upper()
    b1 = dss.Lines.Bus1().split(".")[0].upper(); b2 = dss.Lines.Bus2().split(".")[0].upper()
    L = dss.Lines.Length(); ph = dss.Lines.Phases()
    dss.Circuit.SetActiveElement(f"Line.{nm}")
    if dss.CktElement.Enabled():
        adj[b1].append(b2); adj[b2].append(b1)
        lines.append((nm, b1, b2, L, ph))
    i = dss.Lines.Next()
i = dss.Transformers.First()
while i > 0:
    nm = dss.Transformers.Name().upper(); dss.Circuit.SetActiveElement(f"Transformer.{nm}")
    bs = [b.split(".")[0].upper() for b in dss.CktElement.BusNames()]
    for a in range(len(bs)):
        for b in range(a+1, len(bs)):
            adj[bs[a]].append(bs[b]); adj[bs[b]].append(bs[a])
    i = dss.Transformers.Next()

dss.Meters.First(); el = dss.Meters.MeteredElement(); tm = dss.Meters.MeteredTerminal()
dss.Circuit.SetActiveElement(el)
SUB = dss.CktElement.BusNames()[tm-1].split(".")[0].upper()

# hop/length distance from substation to every bus
dist_km = {SUB: 0.0}
q = deque([SUB])
lmap = defaultdict(list)
for nm, b1, b2, L, ph in lines:
    lmap[b1].append((b2, L)); lmap[b2].append((b1, L))
while q:
    x = q.popleft()
    for nb, L in lmap[x]:
        if nb not in dist_km:
            dist_km[nb] = dist_km[x] + L/1000.0
            q.append(nb)

nload = defaultdict(int)
i = dss.Loads.First()
while i > 0:
    nm = dss.Loads.Name(); dss.Circuit.SetActiveElement(f"Load.{nm}")
    nload[dss.CktElement.BusNames()[0].split(".")[0].upper()] += 1
    i = dss.Loads.Next()

def nearest_zone(start):
    seen = {start}; q2 = deque([start])
    while q2:
        x = q2.popleft()
        if x in bus_zone and bus_zone[x] >= 1:
            return bus_zone[x]
        for nb in adj[x]:
            if nb not in seen:
                seen.add(nb); q2.append(nb)
    return None

sm_zone = defaultdict(int)
for r in csv.DictReader(open(SM_CSV)):
    z = nearest_zone(r["Bus1"].split(".")[0].upper())
    if z:
        sm_zone[z] += 1

# aggregate per zone
zbus = defaultdict(list)
for b, z in bus_zone.items():
    if z >= 1:
        zbus[z].append(b)
zlen = defaultdict(float); zph = defaultdict(list)
for nm, b1, b2, L, ph in lines:
    z = bus_zone.get(b2, bus_zone.get(b1, 0))
    if z and z >= 1:
        zlen[z] += L/1000.0
        zph[z].append(ph)

df = pd.read_csv(RESULTS, low_memory=False)
nev = df["zone"].value_counts().to_dict()
ACC = {6:0.0, 7:0.0, 15:0.0, 16:0.0, 10:4.5, 13:27.8, 17:31.8, 19:32.9, 2:34.1,
       14:36.8, 12:43.2, 11:88.0, 3:98.9, 5:99.6, 1:100.0, 4:100.0, 8:100.0,
       9:100.0, 18:100.0}

rows = []
for z in sorted(zbus):
    ds = [dist_km[b] for b in zbus[z] if b in dist_km]
    rows.append(dict(zone=z, buses=len(zbus[z]), km=zlen[z], loads=sum(nload.get(b,0) for b in zbus[z]),
                     meters=sm_zone.get(z,0), events=nev.get(z,0),
                     dmin=min(ds) if ds else np.nan, dmax=max(ds) if ds else np.nan,
                     acc=ACC.get(z, np.nan)))
rows.sort(key=lambda r: (r["acc"] if not np.isnan(r["acc"]) else 999))

print(f"{'zone':>5}{'PMU acc':>9}{'buses':>7}{'length km':>11}{'loads':>7}"
      f"{'meters':>8}{'events':>8}{'dist from sub (km)':>22}")
print("-"*80)
for r in rows:
    print(f"{r['zone']:>5}{r['acc']:>8.1f}%{r['buses']:>7}{r['km']:>11.3f}{r['loads']:>7}"
          f"{r['meters']:>8}{r['events']:>8}   {r['dmin']:>7.2f} - {r['dmax']:<7.2f}")

good = [r for r in rows if r["acc"] >= 88]
bad = [r for r in rows if r["acc"] <= 5]
print(f"\nzones scoring <=5%  : median length {np.median([r['km'] for r in bad]):.3f} km, "
      f"median buses {np.median([r['buses'] for r in bad]):.0f}, "
      f"median events {np.median([r['events'] for r in bad]):.0f}")
print(f"zones scoring >=88% : median length {np.median([r['km'] for r in good]):.3f} km, "
      f"median buses {np.median([r['buses'] for r in good]):.0f}, "
      f"median events {np.median([r['events'] for r in good]):.0f}")
kmv = np.array([r["km"] for r in rows]); av = np.array([r["acc"] for r in rows])
ev = np.array([r["events"] for r in rows])
print(f"\ncorr(zone length, accuracy) = {np.corrcoef(kmv, av)[0,1]:+.3f}")
print(f"corr(n events,    accuracy) = {np.corrcoef(ev, av)[0,1]:+.3f}")
