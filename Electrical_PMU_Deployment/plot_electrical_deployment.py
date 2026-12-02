"""
plot_electrical_deployment.py
=============================
Copy of Topology_PMU_Deployment/plot_topology_deployment.py with the electrically
separated deployment (electrical_deployment.csv, E1..E7) and no smart meters
(removed from the study).

  * 16 equal-length fault zones   - line colour + numbered badge
  * 8 PMUs / 3 DG sites / substation
  * 48 fuses, two levels          - squares

Legend sits top-left, where the layout has room. No titles on the figure -
put the caption in the document instead.
"""
import os, csv
from collections import defaultdict, deque
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import opendssdirect as dss
import advanced_pmu_fault_simulation as fs

OUT = os.path.dirname(os.path.abspath(__file__))
FUSECSV = r"C:\EPRI_Ckt7_DER_Project\fuse_sizing_2level.csv"
SM_CSV = r"C:\EPRI_Ckt7_DER_Project\smart_meter_locations.csv"
NZONE, MERGE_BELOW = 20, 0.30
# old internal id -> new label for the paper/poster
RELABEL = {"PMU2": "PMU16", "PMU4": "PMU13", "PMU5": "PMU11", "PMU8": "PMU8",
           "PMU9": "PMU5",  "PMU11": "PMU3", "PMU17": "PMU17"}
PMU8 = list(RELABEL)
DG_SITES = ["181991", "181935", "181980"]
ZC = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#008080",
      "#f032e6", "#9a6324", "#1f9ed4", "#808000", "#c9a227", "#000075",
      "#800000", "#66a61e", "#d1410c", "#6a3d9a"]
os.makedirs(OUT, exist_ok=True)
FIGNAME = "electrical_loaded_deployment_7pmu" if "--loaded" in sys.argv else "electrical_deployment_7pmu"

dss.Basic.Start(0)
dss.Command(f'Redirect "{fs.MASTER}"')
dss.Command("Set VoltageBases=[115, 12.47, 0.48]")
dss.Command("CalcVoltageBases"); dss.Command("Solve")

coords = {}
for b in dss.Circuit.AllBusNames():
    dss.Circuit.SetActiveBus(b)
    if dss.Bus.Coorddefined():
        coords[b.upper()] = (dss.Bus.X(), dss.Bus.Y())

mvs = set(fs.get_3phase_mv_buses()); adj = defaultdict(list); lines = []
i = dss.Lines.First()
while i > 0:
    nm = dss.Lines.Name().upper()
    b1 = dss.Lines.Bus1().split(".")[0].upper(); b2 = dss.Lines.Bus2().split(".")[0].upper()
    L = dss.Lines.Length()/1000.0
    dss.Circuit.SetActiveElement(f"Line.{nm}")
    if dss.CktElement.Enabled():
        adj[b1].append((b2, nm, L)); adj[b2].append((b1, nm, L)); lines.append((nm, b1, b2, L))
    i = dss.Lines.Next()
i = dss.Transformers.First()
while i > 0:
    nm = dss.Transformers.Name().upper(); dss.Circuit.SetActiveElement(f"Transformer.{nm}")
    bs = [b.split(".")[0].upper() for b in dss.CktElement.BusNames()]
    for a in range(len(bs)):
        for b in range(a+1, len(bs)):
            adj[bs[a]].append((bs[b], f"X{nm}", 0.0)); adj[bs[b]].append((bs[a], f"X{nm}", 0.0))
    i = dss.Transformers.Next()
dss.Meters.First(); el = dss.Meters.MeteredElement(); tm = dss.Meters.MeteredTerminal()
dss.Circuit.SetActiveElement(el)
SUB = dss.CktElement.BusNames()[tm-1].split(".")[0].upper()

par = {SUB: None}; pl = {}; order = [SUB]; q = deque([SUB])
while q:
    x = q.popleft()
    for nb, nm, L in adj[x]:
        if nb not in par:
            par[nb] = x; pl[nb] = (nm, L); order.append(nb); q.append(nb)
kids = defaultdict(list)
for b, p in par.items():
    if p is not None:
        kids[p].append(b)
mvl = lambda nm, a, b: (a in mvs or b in mvs)
tot = sum(L for b, (nm, L) in pl.items() if mvl(nm, par[b], b)); tgt = tot/NZONE
acc = defaultdict(float); zol = {}; z = [0]


def close(root, zid):
    st = [root]
    while st:
        x = st.pop()
        if x in pl and x not in zol:
            zol[x] = zid
        for c in kids[x]:
            if c not in zol:
                st.append(c)


for b in reversed(order):
    nl = pl.get(b); own = nl[1] if nl and mvl(nl[0], par[b], b) else 0.0
    acc[b] += own
    if acc[b] >= tgt and par[b] is not None:
        z[0] += 1; close(b, z[0]); acc[b] = 0.0
    if par[b] is not None:
        acc[par[b]] += acc[b]
z[0] += 1
for b in order:
    if b in pl and b not in zol:
        zol[b] = z[0]


def lens(zm):
    o = defaultdict(float)
    for b, zz in zm.items():
        nm, L = pl[b]
        if mvl(nm, par[b], b):
            o[zz] += L
    return o


while True:
    zl = lens(zol); small = [k for k, v in zl.items() if v < MERGE_BELOW]
    if not small:
        break
    zz = min(small, key=lambda k: zl[k]); mem = [b for b, v in zol.items() if v == zz]
    nb = defaultdict(int)
    for b in mem:
        for c in [par.get(b)] + kids.get(b, []):
            if c is not None and zol.get(c) not in (None, zz):
                nb[zol[c]] += 1
    if not nb:
        break
    into = max(nb, key=nb.get)
    for b in mem:
        zol[b] = into
remap = {o: i+1 for i, o in enumerate(sorted(set(zol.values())))}
zol = {b: remap[v] for b, v in zol.items()}
line_zone = {pl[b][0]: zz for b, zz in zol.items()}
zl = lens(zol)
print(f"zones: {len(zl)}")

subn = {b: 1 for b in par}
for b in reversed(order):
    if par[b] is not None:
        subn[par[b]] = subn.get(par[b], 1) + subn.get(b, 1)
mx = max(subn.values())


def lw(b1, b2):
    ds = subn.get(b2, 1) if par.get(b2) == b1 else subn.get(b1, 1)
    return 9.5 if ds >= 0.12*mx else (6.0 if ds >= 0.02*mx else 3.8)


fuses = list(csv.DictReader(open(FUSECSV)))
l1 = [coords[r["tap"].upper()] for r in fuses if r["level"] == "1" and r["tap"].upper() in coords]
l2 = [coords[r["tap"].upper()] for r in fuses if r["level"] == "2" and r["tap"].upper() in coords]
# electrically separated deployment: equal |Z1| steps on stem / arm A / arm B
TOPO = [(r["bus"], r["mount_line"]) for r in csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), ("electrical_loaded_deployment.csv" if "--loaded" in sys.argv else "electrical_deployment.csv"))))]
RELABEL = {}
pmu_pts = []
for k, (bus, line) in enumerate(TOPO, 1):
    lbl = f"E{k}"
    RELABEL[lbl] = f"E{k} ({bus})"
    if bus.upper() in coords:
        pmu_pts.append((coords[bus.upper()], lbl))
der_pts = [(coords[b], b) for b in DG_SITES if b in coords]


def nearest(start):
    s = {start}; qq = deque([start])
    while qq:
        x = qq.popleft()
        if x in coords:
            return x
        for nb, _, _ in adj[x]:
            if nb not in s:
                s.add(nb); qq.append(nb)


meter_pts = []   # smart meters removed from the study
for r in []:
    mb = nearest(r["Bus1"].split(".")[0].upper())
    if mb:
        meter_pts.append(coords[mb])
print(f"fuses L1={len(l1)} L2={len(l2)}  PMUs={len(pmu_pts)}  DG={len(der_pts)}  SM={len(meter_pts)}")

zmid = defaultdict(list)
for nm, b1, b2, L in lines:
    zz = line_zone.get(nm)
    if zz and b1 in coords and b2 in coords:
        zmid[zz].append(((coords[b1][0]+coords[b2][0])/2, (coords[b1][1]+coords[b2][1])/2))
A = np.array(list(coords.values()))
R = float(np.hypot(np.ptp(A[:, 0]), np.ptp(A[:, 1])))
occ = [p for p, _ in pmu_pts] + [p for p, _ in der_pts]
badge = {}
for zz in sorted(zmid):
    P = np.array(zmid[zz]); cx, cy = P[:, 0].mean(), P[:, 1].mean()
    best, bs = None, -1e18
    for px, py in P:
        s = 2.2*min(min([np.hypot(px-ox, py-oy) for ox, oy in occ], default=R),
                    0.05*R)/R - np.hypot(px-cx, py-cy)/R
        if s > bs:
            bs, best = s, (px, py)
    badge[zz] = best; occ.append(best)

# ------------------------------------------------------------------ draw ---
fig, ax = plt.subplots(figsize=(19, 26))
fig.patch.set_facecolor("white"); ax.set_facecolor("white")

if meter_pts:
    xs, ys = np.array(meter_pts).T
    j = (xs.max()-xs.min())*0.004
    rr = np.random.default_rng(0)
    ax.scatter(xs + rr.normal(0, j, len(xs)), ys + rr.normal(0, j, len(ys)),
               s=13, c="0.35", alpha=0.40, edgecolors="none", zorder=1)

for nm, b1, b2, L in lines:
    if b1 not in coords or b2 not in coords:
        continue
    zz = line_zone.get(nm, 0)
    col = ZC[(zz-1) % len(ZC)] if zz else "#b8b8b8"
    (x1, y1), (x2, y2) = coords[b1], coords[b2]
    ax.plot([x1, x2], [y1, y2], color=col, lw=lw(b1, b2), zorder=2, solid_capstyle="round")

for x, y in l2:
    ax.plot(x, y, "s", ms=12, mfc="#ffd54f", mec="#3a2c00", mew=1.3, zorder=6)
for x, y in l1:
    ax.plot(x, y, "s", ms=18, mfc="#ff6f00", mec="#1a1a1a", mew=1.7, zorder=7)

for zz, (bx, by) in badge.items():
    ax.text(bx, by, str(zz), fontsize=24, fontweight="bold", ha="center", va="center",
            color="white", zorder=9,
            bbox=dict(boxstyle="circle,pad=0.34", fc=ZC[(zz-1) % len(ZC)], ec="white", lw=3.0))

CAND = [(26, 18), (26, -34), (-26, 18), (-26, -34)]
placed = [p for p, _ in pmu_pts] + [p for p, _ in der_pts] + list(badge.values()); lab = []
for (x, y), name, mk, mfc, mec, ms_, fc in (
        [(p, RELABEL[l], "^", "#0d47a1", "white", 30, "#0d47a1") for p, l in pmu_pts] +
        [(p, f"DG {b}", "D", "#2e7d32", "black", 26, "#2e7d32") for p, b in der_pts]):
    ax.plot(x, y, mk, ms=ms_, mfc=mfc, mec=mec, mew=2.6, zorder=11)
    best, bs = CAND[0], -1e18
    for dx, dy in CAND:
        lx, ly = x + dx/1000.0*R, y + dy/1000.0*R
        s = min(min([np.hypot(lx-ox, ly-oy) for ox, oy in placed], default=R),
                min([np.hypot(lx-ox, ly-oy) for ox, oy in lab], default=R))
        if s > bs:
            bs, best = s, (dx, dy)
    if name.startswith("E1 "):
        best = (34, -40)          # keep the substation PMU label clear of the legend
    lab.append((x + best[0]/1000.0*R, y + best[1]/1000.0*R))
    ax.annotate(name, (x, y), textcoords="offset points", xytext=best, fontsize=19,
                fontweight="bold", color=fc, zorder=12,
                ha="left" if best[0] > 0 else "right",
                bbox=dict(boxstyle="round,pad=0.26", fc="white", ec=fc, lw=1.7))

sx, sy = coords[nearest(SUB)]
ax.plot(sx, sy, "*", ms=58, mfc="#c62828", mec="black", mew=2.2, zorder=13)
# E1 is AT the substation: redraw its marker on top of the star so it stays visible
for (x, y), l in pmu_pts:
    if l == "E1":
        ax.plot(x, y, "^", ms=22, mfc="#0d47a1", mec="white", mew=2.4, zorder=14)
ax.annotate("SUBSTATION\n12.47 kV", (sx, sy), textcoords="offset points", xytext=(28, 14),
            fontsize=22, fontweight="bold", color="#c62828", zorder=13, ha="left",
            bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#c62828", lw=2.2))

ax.set_aspect("equal"); ax.axis("off")
ax.legend(handles=[
    Line2D([], [], marker="*", ls="", mfc="#c62828", mec="k", ms=30, label="Substation"),
    Line2D([], [], marker="^", ls="", mfc="#0d47a1", mec="w", mew=2, ms=22,
           label=f"\u03bcPMU, equal |Z1| spacing  ({len(pmu_pts)})"),
    Line2D([], [], marker="D", ls="", mfc="#2e7d32", mec="k", ms=19,
           label=f"DG \u2014 Cat 3520, 1.6 MW  ({len(der_pts)})"),
    Line2D([], [], marker="s", ls="", mfc="#ff6f00", mec="k", ms=18,
           label=f"Lateral fuse, level 1  ({len(l1)})"),
    Line2D([], [], marker="s", ls="", mfc="#ffd54f", mec="#3a2c00", ms=13,
           label=f"Sub-lateral fuse, level 2  ({len(l2)})"),
    Line2D([], [], marker="o", ls="", mfc="#555555", mec="w", mew=2, ms=22,
           label=f"Numbered circle = fault zone  ({len(zl)})"),
    Line2D([], [], color="#888888", lw=9.5, label="MV trunk"),
    Line2D([], [], color="#888888", lw=6.0, label="MV sub-trunk"),
    Line2D([], [], color="#888888", lw=3.8, label="MV lateral"),
], loc="upper left", fontsize=23, framealpha=0.97, borderpad=1.5,
    labelspacing=1.05, handletextpad=1.5).set_zorder(20)

fig.tight_layout(pad=0.4)
fig.savefig(os.path.join(OUT, FIGNAME + ".png"), dpi=150, bbox_inches="tight",
            facecolor="white")
fig.savefig(os.path.join(OUT, FIGNAME + ".pdf"), bbox_inches="tight", facecolor="white")
print("relabelled:", RELABEL)
print(f"saved {FIGNAME}.{{png,pdf}}")
