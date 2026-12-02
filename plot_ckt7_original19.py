"""
plot_ckt7_original19.py
=======================
The ORIGINAL Ckt7 configuration: 19 zones and all 19 candidate PMU locations,
drawn horizontally (rotated 90 degrees clockwise) as a single panel.

In this scheme the zones are DEFINED by the PMUs: breadth-first from the
substation, crossing PMU i places you in zone i. Each PMU therefore owns the
region downstream of it until the next PMU is reached. That is why there are
exactly 19 zones and 19 PMUs.

Compare with plot_ckt7_poster.py, which draws the revised 16 equal-length zones.
"""
import os
from collections import defaultdict, deque
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import opendssdirect as dss
import advanced_pmu_fault_simulation as fs

OUT = r"C:\EPRI_Ckt7_DER_Project\Feeder_Map"
ZC = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#008080",
      "#f032e6", "#9a6324", "#1f9ed4", "#808000", "#c9a227", "#000075",
      "#800000", "#66a61e", "#d1410c", "#6a3d9a", "#e75480", "#2f6f4e",
      "#b06000"]
os.makedirs(OUT, exist_ok=True)
ROT = lambda x, y: (y, -x)

dss.Basic.Start(0)
dss.Command(f'Redirect "{fs.MASTER}"')
dss.Command("Set VoltageBases=[115, 12.47, 0.48]")
dss.Command("CalcVoltageBases"); dss.Command("Solve")

coords = {}
for b in dss.Circuit.AllBusNames():
    dss.Circuit.SetActiveBus(b)
    if dss.Bus.Coorddefined():
        coords[b.upper()] = ROT(dss.Bus.X(), dss.Bus.Y())

adj = defaultdict(list); lines = []
i = dss.Lines.First()
while i > 0:
    nm = dss.Lines.Name().upper()
    b1 = dss.Lines.Bus1().split(".")[0].upper(); b2 = dss.Lines.Bus2().split(".")[0].upper()
    dss.Circuit.SetActiveElement(f"Line.{nm}")
    if dss.CktElement.Enabled():
        adj[b1].append((b2, nm)); adj[b2].append((b1, nm)); lines.append((nm, b1, b2))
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
SUB = dss.CktElement.BusNames()[tm-1].split(".")[0].upper()

# ---- the ORIGINAL zone rule: crossing PMU i puts you in zone i -------------
pmu_set = {ln.upper() for _, ln in fs.PMU_LINES}
pmu_idx = {ln.upper(): k for k, (_, ln) in enumerate(fs.PMU_LINES)}
line_zone = {}; seen_b = {SUB}; seen_l = set(); q = deque([(SUB, 1)])
par = {SUB: None}; subn = defaultdict(int)
while q:
    bus, zone = q.popleft()
    for nb, ln in adj.get(bus, []):
        if ln in seen_l:
            continue
        seen_l.add(ln)
        nz = pmu_idx[ln] + 1 if ln in pmu_set else zone
        line_zone[ln] = nz
        if nb not in seen_b:
            seen_b.add(nb); par[nb] = bus; q.append((nb, nz))
print(f"zones found: {len(set(line_zone.values()))}")

order = list(seen_b)
sub_ct = {b: 1 for b in par}
for b in sorted(par, key=lambda x: -len([1 for y in par if par.get(y) == x])):
    pass
# subtree sizes by reverse-BFS
bfs = [SUB]; qq = deque([SUB]); kids = defaultdict(list)
for b, p in par.items():
    if p is not None:
        kids[p].append(b)
while qq:
    x = qq.popleft()
    for c in kids[x]:
        bfs.append(c); qq.append(c)
for b in reversed(bfs):
    if par.get(b) is not None:
        sub_ct[par[b]] = sub_ct.get(par[b], 1) + sub_ct.get(b, 1)
mx = max(sub_ct.values())


def lw(b1, b2):
    ds = sub_ct.get(b2, 1) if par.get(b2) == b1 else sub_ct.get(b1, 1)
    return 11.0 if ds >= 0.12*mx else (6.8 if ds >= 0.02*mx else 4.2)


PL = dict(fs.PMU_LINES)
pmu_pts = []
for lbl, ln in fs.PMU_LINES:
    dss.Circuit.SetActiveElement(f"Line.{ln}")
    b = dss.CktElement.BusNames()[0].split(".")[0].upper()
    if b in coords:
        pmu_pts.append((coords[b], lbl))

# zone badges, kept clear of PMU markers and of each other
zmid = defaultdict(list)
for nm, b1, b2 in lines:
    z = line_zone.get(nm)
    if z and b1 in coords and b2 in coords:
        zmid[z].append(((coords[b1][0]+coords[b2][0])/2, (coords[b1][1]+coords[b2][1])/2))
A = np.array(list(coords.values()))
R = float(np.hypot(np.ptp(A[:, 0]), np.ptp(A[:, 1])))
occ = [p for p, _ in pmu_pts]
badge = {}
for z in sorted(zmid):
    P = np.array(zmid[z]); cx, cy = P[:, 0].mean(), P[:, 1].mean()
    best, bs = None, -1e18
    for px, py in P:
        dc = np.hypot(px-cx, py-cy)
        do = min([np.hypot(px-ox, py-oy) for ox, oy in occ], default=R)
        s = 2.2*min(do, 0.05*R)/R - dc/R
        if s > bs:
            bs, best = s, (px, py)
    badge[z] = best; occ.append(best)

fig, ax = plt.subplots(figsize=(30, 21))
fig.patch.set_facecolor("white"); ax.set_facecolor("white")
for nm, b1, b2 in lines:
    if b1 not in coords or b2 not in coords:
        continue
    z = line_zone.get(nm, 0)
    col = ZC[(z-1) % len(ZC)] if z else "#b8b8b8"
    (x1, y1), (x2, y2) = coords[b1], coords[b2]
    ax.plot([x1, x2], [y1, y2], color=col, lw=lw(b1, b2), zorder=2, solid_capstyle="round")

for z, (bx, by) in badge.items():
    ax.text(bx, by, str(z), fontsize=25, fontweight="bold", ha="center", va="center",
            color="white", zorder=9,
            bbox=dict(boxstyle="circle,pad=0.34", fc=ZC[(z-1) % len(ZC)], ec="white", lw=3.0))

CAND = [(26, 18), (26, -34), (-26, 18), (-26, -34)]
placed = [p for p, _ in pmu_pts] + list(badge.values()); lab_at = []
for (x, y), lbl in pmu_pts:
    ax.plot(x, y, "^", ms=32, mfc="#0d47a1", mec="white", mew=3.0, zorder=11)
    best, bs = CAND[0], -1e18
    for dx, dy in CAND:
        lx, ly = x + dx/1000.0*R, y + dy/1000.0*R
        s = min(min([np.hypot(lx-ox, ly-oy) for ox, oy in placed], default=R),
                min([np.hypot(lx-ox, ly-oy) for ox, oy in lab_at], default=R))
        if s > bs:
            bs, best = s, (dx, dy)
    lab_at.append((x + best[0]/1000.0*R, y + best[1]/1000.0*R))
    ax.annotate(lbl, (x, y), textcoords="offset points", xytext=best, fontsize=20,
                fontweight="bold", color="#0d47a1", zorder=12,
                ha="left" if best[0] > 0 else "right",
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#0d47a1", lw=1.8))


def nearest(start):
    s = {start}; qq = deque([start])
    while qq:
        x = qq.popleft()
        if x in coords:
            return x
        for nb, _ in adj[x]:
            if nb not in s:
                s.add(nb); qq.append(nb)


sx, sy = coords[nearest(SUB)]
ax.plot(sx, sy, "*", ms=62, mfc="#c62828", mec="black", mew=2.2, zorder=13)
ax.annotate("SUBSTATION\n12.47 kV", (sx, sy), textcoords="offset points", xytext=(30, 18),
            fontsize=23, fontweight="bold", color="#c62828", zorder=13, ha="left",
            bbox=dict(boxstyle="round,pad=0.34", fc="white", ec="#c62828", lw=2.2))
ax.set_aspect("equal"); ax.axis("off")
ax.legend(handles=[
    Line2D([], [], marker="*", ls="", mfc="#c62828", mec="k", ms=30, label="Substation"),
    Line2D([], [], marker="^", ls="", mfc="#0d47a1", mec="w", mew=2, ms=22,
           label="Candidate \u03bcPMU location (19)"),
    Line2D([], [], marker="o", ls="", mfc="#555555", mec="w", mew=2, ms=22,
           label="Numbered circle = zone (19)"),
    Line2D([], [], color="#888888", lw=11.0, label="MV trunk"),
    Line2D([], [], color="#888888", lw=6.8, label="MV sub-trunk"),
    Line2D([], [], color="#888888", lw=4.2, label="MV lateral"),
], loc="lower right", fontsize=21, framealpha=0.97, borderpad=1.4,
    labelspacing=1.0, handletextpad=1.4).set_zorder(20)

fig.suptitle("EPRI Ckt7 \u2014 original zone scheme", fontsize=44, fontweight="bold", y=0.975)
ax.set_title("19 zones defined by the 19 candidate PMU locations \u2014 crossing PMU i "
             "places you in zone i, so each PMU owns the region downstream of it",
             fontsize=26, pad=22, color="#333333")
fig.tight_layout(rect=[0, 0, 1, 0.955])
fig.savefig(os.path.join(OUT, "ckt7_original_19zones.png"), dpi=170,
            bbox_inches="tight", facecolor="white")
fig.savefig(os.path.join(OUT, "ckt7_original_19zones.pdf"), bbox_inches="tight",
            facecolor="white")
print("saved ckt7_original_19zones.{png,pdf}")
