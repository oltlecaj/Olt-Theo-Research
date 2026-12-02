"""
pmu_placement_candidates.py
===========================
Characterise the 19 recorded PMU sites (fs.PMU_LINES) and pick the 6-PMU
placement configs for the placement-sensitivity study. Topology only -- no
fault data needed, so this runs without the DGsweep raws.

Per site: on/off the PMU2->PMU11 trunk, km and |Z1| from the substation,
downstream MV bus count and load kW, electrical distance to the nearest DG.
Electrical distance between two buses on a radial tree is the series Z1 of
the path between them, |Z_a + Z_b - 2 Z_lca| (Z measured from the substation).

Configs (PMU2 + PMU11 anchored in all, so every config keeps a substation
meter and the full trunk span for the two-ended distance chain):
  A baseline     PMU2, PMU4, PMU5, PMU8, PMU11, PMU18
  B topology     heads of the largest branches (by downstream MV buses), no nesting
  C electrical   greedy farthest-point on electrical distance
  D DER-aware    electrically nearest site to each DG, then farthest-point fill

Out: pmu_candidates.csv, pmu_electrical_distance.csv, pmu_placement_configs.json,
     der_sites.csv (DG positions on the same coordinates)
"""
import os, json
import numpy as np
import pandas as pd
from collections import defaultdict, deque
import opendssdirect as dss
import advanced_pmu_fault_simulation as fs
import dgsweep

HERE = os.path.dirname(os.path.abspath(__file__))
MASTER = fs.MASTER if os.path.exists(fs.MASTER) else \
    os.path.join(HERE, "02_Base_Allocated", "Master_ckt7_sim.dss")
N_PMU = 6
ANCHORS = ["PMU2", "PMU11"]
BASELINE = ["PMU2", "PMU4", "PMU5", "PMU8", "PMU11", "PMU18"]

dss.Basic.Start(0)
dss.Command(f'Redirect "{MASTER}"')
dss.Command("Set VoltageBases=[115, 12.47, 0.48]"); dss.Command("CalcVoltageBases")
dss.Command("Solve")
mv_set = set(fs.get_3phase_mv_buses())

# ---- graph: lines carry Z1, transformers only connectivity (for load counts) ----
adj, zline, kmline = defaultdict(list), {}, {}
i = dss.Lines.First()
while i > 0:
    nm = dss.Lines.Name().upper()
    b1 = dss.Lines.Bus1().split(".")[0].upper(); b2 = dss.Lines.Bus2().split(".")[0].upper()
    L, r1, x1 = dss.Lines.Length(), dss.Lines.R1(), dss.Lines.X1()
    dss.Circuit.SetActiveElement(f"Line.{nm}")
    if dss.CktElement.Enabled():
        adj[b1].append((b2, nm)); adj[b2].append((b1, nm))
    zline[nm] = L * r1 + 1j * L * x1          # same convention as B.cum_profile
    kmline[nm] = L / 1000.0
    i = dss.Lines.Next()
i = dss.Transformers.First()
while i > 0:
    nm = "XF_" + dss.Transformers.Name().upper()
    bs = [b.split(".")[0].upper() for b in dss.CktElement.BusNames()]
    for b in bs[1:]:
        adj[bs[0]].append((b, nm)); adj[b].append((bs[0], nm))
    zline[nm] = 0j; kmline[nm] = 0.0
    i = dss.Transformers.Next()

dss.Meters.First(); elem = dss.Meters.MeteredElement(); term = dss.Meters.MeteredTerminal()
dss.Circuit.SetActiveElement(elem); SUB = dss.CktElement.BusNames()[term-1].split(".")[0].upper()

parent, Z, KM = {SUB: None}, {SUB: 0j}, {SUB: 0.0}
order, q = [SUB], deque([SUB])
while q:
    x = q.popleft()
    for nb, nm in adj[x]:
        if nb not in parent:
            parent[nb] = (x, nm); Z[nb] = Z[x] + zline[nm]; KM[nb] = KM[x] + kmline[nm]
            q.append(nb); order.append(nb)

# downstream MV bus count and load kW per bus (reverse BFS accumulation)
load_kw = defaultdict(float)
i = dss.Loads.First()
while i > 0:
    dss.Circuit.SetActiveElement(f"Load.{dss.Loads.Name()}")
    load_kw[dss.CktElement.BusNames()[0].split(".")[0].upper()] += dss.Loads.kW()
    i = dss.Loads.Next()
dn_mv = {b: (1 if b in mv_set else 0) for b in order}
dn_kw = {b: load_kw.get(b, 0.0) for b in order}
for b in reversed(order):
    if parent[b] is not None:
        p = parent[b][0]; dn_mv[p] += dn_mv[b]; dn_kw[p] += dn_kw[b]

def ancestors(b):
    out = []
    while b is not None:
        out.append(b); b = parent[b][0] if parent[b] else None
    return out

def edist(a, b):
    anc = set(ancestors(a))
    lca = next(x for x in ancestors(b) if x in anc)
    return abs(Z[a] + Z[b] - 2 * Z[lca])

def downstream_end(nm):
    dss.Circuit.SetActiveElement(f"Line.{nm}")
    b1, b2 = [x.split(".")[0].upper() for x in dss.CktElement.BusNames()[:2]]
    return (b1, b2) if parent.get(b2) and parent[b2][0] == b1 else (b2, b1)

# ---- sites ----
SITE = {}
for lbl, ln in fs.PMU_LINES:
    up, dn = downstream_end(ln)
    SITE[lbl] = dict(line=ln, bus_up=up, bus_dn=dn)
trunk = set(ancestors(SITE["PMU11"]["bus_dn"])) - set(ancestors(SITE["PMU2"]["bus_up"]))
dg_bus = [b.upper() for b in dgsweep.DG_SITES]

rows = []
for lbl, s in SITE.items():
    b = s["bus_dn"]
    on = b in trunk
    # where the site's path joins the trunk (itself if on it)
    x = b
    while x not in trunk and parent[x] is not None:
        x = parent[x][0]
    rows.append(dict(pmu=lbl, line=s["line"], bus=b, on_trunk=on,
                     km_from_sub=round(KM[b], 3), absZ1_from_sub_ohm=round(abs(Z[b]), 3),
                     trunk_join_km=round(KM[x] - KM[SITE["PMU2"]["bus_up"]], 3),
                     downstream_mv_buses=dn_mv[b], downstream_load_kw=round(dn_kw[b], 1),
                     nearest_dg_ohm=round(min(edist(b, g) for g in dg_bus), 3)))
cand = pd.DataFrame(rows).set_index("pmu")
labels = list(cand.index)
D = pd.DataFrame([[edist(SITE[a]["bus_dn"], SITE[b]["bus_dn"]) for b in labels] for a in labels],
                 index=labels, columns=labels).round(3)

def is_nested(a, b):
    """True if one site is upstream of the other on the same path."""
    ba, bb = SITE[a]["bus_dn"], SITE[b]["bus_dn"]
    return ba in ancestors(bb) or bb in ancestors(ba)

# PMU1 sits between the substation and PMU2 (0.012 ohm from the source): it is
# redundant with the PMU2 anchor, so it is not a candidate in any config.
monitored = set(b for b in order if SITE["PMU2"]["bus_dn"] in ancestors(b))
POOL = [l for l in labels if SITE[l]["bus_dn"] in monitored]
MV_MON = sorted(b for b in monitored if b in mv_set)
# electrical distance from every monitored MV bus to every candidate site
DB = pd.DataFrame({l: [edist(b, SITE[l]["bus_dn"]) for b in MV_MON] for l in POOL}, index=MV_MON)
# no-clustering rule: no pair closer than the baseline's closest pair
MIN_SPACING = min(D.loc[a, b] for a in BASELINE for b in BASELINE if a < b)

def spaced(l, chosen):
    return all(D.loc[l, c] >= MIN_SPACING for c in chosen)

def coverage_fill(chosen):
    """Greedy p-median: add the spaced site that most lowers the mean electrical
    distance from monitored MV buses to their nearest PMU."""
    chosen = list(chosen)
    while len(chosen) < N_PMU:
        rest = [l for l in POOL if l not in chosen and spaced(l, chosen)]
        chosen.append(min(rest, key=lambda l: DB[chosen + [l]].min(axis=1).mean()))
    return chosen

def trunk_join(l):
    return next(x for x in ancestors(SITE[l]["bus_dn"]) if x in trunk)

# B: one site per major lateral (lateral = everything hanging off one trunk bus),
# largest laterals first; laterals nested under an anchor are skipped.
lat_size = defaultdict(int)
for b, p in parent.items():
    if p and p[0] in trunk and b not in trunk:
        lat_size[p[0]] += dn_mv[b]
cfg_b = list(ANCHORS)
for j in sorted(lat_size, key=lat_size.get, reverse=True):
    if len(cfg_b) == N_PMU: break
    here = [l for l in POOL if not cand.loc[l, "on_trunk"] and trunk_join(l) == j
            and not any(is_nested(l, a) for a in ANCHORS[1:])   # everything nests under PMU2
            and spaced(l, cfg_b)]
    if here:
        cfg_b.append(max(here, key=lambda l: cand.loc[l, "downstream_mv_buses"]))
cfg_b = coverage_fill(cfg_b)

cfg_c = coverage_fill(ANCHORS)

# D: electrically nearest spaced site to each DG, then coverage fill
cfg_d = list(ANCHORS)
for g in dg_bus:
    ok = [l for l in POOL if l not in cfg_d and spaced(l, cfg_d)]
    if ok:
        cfg_d.append(min(ok, key=lambda l: edist(SITE[l]["bus_dn"], g)))
cfg_d = coverage_fill(cfg_d)

order_key = lambda l: int(l[3:])
configs = {"A_baseline": BASELINE, "B_topology": cfg_b,
           "C_electrical": cfg_c, "D_der_aware": cfg_d}
configs = {k: sorted(v, key=order_key) for k, v in configs.items()}

# DG sites on the same coordinates (trunk_join_km is from PMU2's upstream bus,
# the convention of chain_attach_km in the Final data set)
dg_rows = []
for k, g in enumerate(dg_bus):
    x = g
    while x not in trunk and parent[x] is not None:
        x = parent[x][0]
    dg_rows.append(dict(dg=k + 1, bus=g, on_trunk=g in trunk, km_from_sub=round(KM[g], 3),
                        absZ1_from_sub_ohm=round(abs(Z[g]), 3),
                        trunk_join_km=round(KM[x] - KM[SITE["PMU2"]["bus_up"]], 3),
                        nearest_pmu=min(labels, key=lambda l: edist(SITE[l]["bus_dn"], g))))
pd.DataFrame(dg_rows).to_csv(os.path.join(HERE, "der_sites.csv"), index=False)

cand.to_csv(os.path.join(HERE, "pmu_candidates.csv"))
D.to_csv(os.path.join(HERE, "pmu_electrical_distance.csv"))
with open(os.path.join(HERE, "pmu_placement_configs.json"), "w") as f:
    json.dump(configs, f, indent=2)

pd.set_option("display.width", 200)
print(f"substation bus {SUB}; trunk PMU2->PMU11 = {len(trunk)} buses; DG buses {dg_bus}\n")
print(cand.sort_values("km_from_sub").to_string(), "\n")
for k, v in configs.items():
    sub = D.loc[v, v].to_numpy(); off = sub[np.triu_indices(len(v), 1)]
    n_tr = int(cand.loc[v, "on_trunk"].sum())
    cov = DB[v].min(axis=1)
    dg_cov = max(min(edist(SITE[l]["bus_dn"], g) for l in v) for g in dg_bus)
    print(f"{k:13s} {', '.join(v):40s} trunk={n_tr} -> {n_tr-1} chain sections | "
          f"min pair {off.min():.3f} ohm | bus->PMU mean {cov.mean():.3f} max {cov.max():.3f} ohm | "
          f"worst DG->PMU {dg_cov:.3f} ohm")
print(f"\nmin spacing rule: {MIN_SPACING:.3f} ohm (baseline's closest pair)")
