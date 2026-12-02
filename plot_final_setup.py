"""
plot_final_setup.py
===================
The CURRENT EPRI Ckt7 configuration, as used for the final datasets.

Left panel  - fault zones + sensors: 16 equal-length connected zones (line
              colour), the 8 PMU locations, the 3 DG sites, the substation.
Right panel - protection + metering: the two-level fuse scheme (20 lateral +
              28 sub-lateral) and the 867 smart meters at their MV feed buses.

Line width encodes downstream size, so the trunk reads as the trunk.
"""
import os, csv
from collections import defaultdict, deque
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import opendssdirect as dss
import advanced_pmu_fault_simulation as fs

OUT = r"C:\EPRI_Ckt7_DER_Project\Feeder_Map"
FUSECSV = r"C:\EPRI_Ckt7_DER_Project\fuse_sizing_2level.csv"
SM_CSV = r"C:\EPRI_Ckt7_DER_Project\smart_meter_locations.csv"
NZONE, MERGE_BELOW = 20, 0.30
PMU8 = ["PMU2", "PMU4", "PMU5", "PMU8", "PMU9", "PMU11", "PMU17", "PMU18"]
DG_SITES = ["181991", "181935", "181980"]
os.makedirs(OUT, exist_ok=True)

dss.Basic.Start(0)
dss.Command(f'Redirect "{fs.MASTER}"')
dss.Command("Set VoltageBases=[115, 12.47, 0.48]")
dss.Command("CalcVoltageBases"); dss.Command("Solve")

coords = {}
for b in dss.Circuit.AllBusNames():
    dss.Circuit.SetActiveBus(b)
    if dss.Bus.Coorddefined():
        coords[b.upper()] = (dss.Bus.X(), dss.Bus.Y())

mvs = set(fs.get_3phase_mv_buses())
adj = defaultdict(list); lines = []
i = dss.Lines.First()
while i > 0:
    nm = dss.Lines.Name().upper()
    b1 = dss.Lines.Bus1().split(".")[0].upper(); b2 = dss.Lines.Bus2().split(".")[0].upper()
    L = dss.Lines.Length()/1000.0
    dss.Circuit.SetActiveElement(f"Line.{nm}")
    if dss.CktElement.Enabled():
        adj[b1].append((b2, nm, L)); adj[b2].append((b1, nm, L))
        lines.append((nm, b1, b2, L))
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

# ---------- BFS tree + equal-length zone partition ----------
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
        if x in pl and x not in zol: zol[x] = zid
        for c in kids[x]:
            if c not in zol: st.append(c)
for b in reversed(order):
    nl = pl.get(b); own = nl[1] if nl and mvl(nl[0], par[b], b) else 0.0
    acc[b] += own
    if acc[b] >= tgt and par[b] is not None:
        z[0] += 1; close(b, z[0]); acc[b] = 0.0
    if par[b] is not None: acc[par[b]] += acc[b]
z[0] += 1
for b in order:
    if b in pl and b not in zol: zol[b] = z[0]
def lens(zm):
    o = defaultdict(float)
    for b, zz in zm.items():
        nm, L = pl[b]
        if mvl(nm, par[b], b): o[zz] += L
    return o
while True:
    zl = lens(zol); small = [k for k, v in zl.items() if v < MERGE_BELOW]
    if not small: break
    zz = min(small, key=lambda k: zl[k]); mem = [b for b, v in zol.items() if v == zz]
    nb = defaultdict(int)
    for b in mem:
        for cand in [par.get(b)] + kids.get(b, []):
            if cand is not None and zol.get(cand) not in (None, zz): nb[zol[cand]] += 1
    if not nb: break
    into = max(nb, key=nb.get)
    for b in mem: zol[b] = into
remap = {o: i+1 for i, o in enumerate(sorted(set(zol.values())))}
zol = {b: remap[v] for b, v in zol.items()}
line_zone = {pl[b][0]: zz for b, zz in zol.items()}
zl = lens(zol)
print(f"zones: {len(zl)}  {min(zl.values()):.3f}-{max(zl.values()):.3f} km")

# ---------- line widths ----------
subn = {b: 1 for b in par}
for b in reversed(order):
    if par[b] is not None:
        subn[par[b]] = subn.get(par[b], 1) + subn.get(b, 1)
mx = max(subn.values())
def lw(b1, b2):
    ds = subn.get(b2, 1) if par.get(b2) == b1 else subn.get(b1, 1)
    return 7.5 if ds >= 0.12*mx else (4.8 if ds >= 0.02*mx else 3.0)

# ---------- fuses / PMUs / DGs / meters ----------
fuses = list(csv.DictReader(open(FUSECSV)))
l1 = [(coords[r["tap"].upper()], r) for r in fuses if r["level"] == "1" and r["tap"].upper() in coords]
l2 = [(coords[r["tap"].upper()], r) for r in fuses if r["level"] == "2" and r["tap"].upper() in coords]
PMU_LINE = dict(fs.PMU_LINES)
pmu_pts = []
for lbl in PMU8:
    dss.Circuit.SetActiveElement(f"Line.{PMU_LINE[lbl]}")
    b = dss.CktElement.BusNames()[0].split(".")[0].upper()
    if b in coords: pmu_pts.append((coords[b], lbl))
der_pts = [(coords[b], b) for b in DG_SITES if b in coords]
def nearest_coord(start):
    seen = {start}; qq = deque([start])
    while qq:
        x = qq.popleft()
        if x in coords: return x
        for nb, _, _ in adj[x]:
            if nb not in seen: seen.add(nb); qq.append(nb)
    return None
meter_pts = []
for r in csv.DictReader(open(SM_CSV)):
    mb = nearest_coord(r["Bus1"].split(".")[0].upper())
    if mb: meter_pts.append(coords[mb])
print(f"fuses L1={len(l1)} L2={len(l2)}  PMUs={len(pmu_pts)}  DGs={len(der_pts)}  meters={len(meter_pts)}")

# ---------- draw ----------
cmap = plt.get_cmap("tab20")
fig, axes = plt.subplots(1, 2, figsize=(27, 18))
fig.patch.set_facecolor("white")
for ax in axes:
    ax.set_facecolor("white")
    for nm, b1, b2, L in lines:
        if b1 not in coords or b2 not in coords: continue
        zz = line_zone.get(nm, 0)
        col = cmap(((zz-1) % 20)/20.0) if zz else "0.75"
        (x1, y1), (x2, y2) = coords[b1], coords[b2]
        ax.plot([x1, x2], [y1, y2], color=col, lw=lw(b1, b2), zorder=2, solid_capstyle="round")
    sx, sy = coords[SUB] if SUB in coords else list(coords.values())[0]
    ax.plot(sx, sy, "*", ms=36, mfc="#c62828", mec="k", mew=1.5, zorder=10)
    ax.annotate("SUBSTATION", (sx, sy), textcoords="offset points", xytext=(14, 12),
                fontsize=14, fontweight="bold", color="#c62828", zorder=10)
    ax.set_aspect("equal"); ax.axis("off")

# --- left: zones + sensors ---
ax = axes[0]
zpts = defaultdict(list)
for nm, b1, b2, L in lines:
    if b1 in coords and b2 in coords and line_zone.get(nm):
        zpts[line_zone[nm]] += [coords[b1], coords[b2]]
for zz, pts in zpts.items():
    cx = np.mean([p[0] for p in pts]); cy = np.mean([p[1] for p in pts])
    ax.text(cx, cy, str(zz), fontsize=18, fontweight="bold", ha="center", va="center", zorder=9,
            bbox=dict(boxstyle="circle,pad=0.3", fc=cmap(((zz-1) % 20)/20.0), ec="k", lw=1.3, alpha=0.95))
for (x, y), lbl in pmu_pts:
    ax.plot(x, y, "^", ms=22, mfc="#0d47a1", mec="w", mew=2.0, zorder=11)
    ax.annotate(lbl, (x, y), textcoords="offset points", xytext=(13, 9), fontsize=12,
                fontweight="bold", color="#0d47a1", zorder=11,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#0d47a1", lw=0.9, alpha=0.9))
for (x, y), b in der_pts:
    ax.plot(x, y, "D", ms=20, mfc="#2e7d32", mec="k", mew=1.7, zorder=11)
    ax.annotate(f"DG {b}", (x, y), textcoords="offset points", xytext=(14, -18), fontsize=12,
                fontweight="bold", color="#1b5e20", zorder=11,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#2e7d32", lw=0.9, alpha=0.9))
ln = np.array(list(zl.values()))
ax.set_title(f"Fault zones and sensors\n{len(zl)} equal-length connected zones "
             f"({ln.min():.2f}-{ln.max():.2f} km)  |  8 PMUs  |  3 DG (Cat 3520, 1.6 MW each)",
             fontsize=16, fontweight="bold", pad=16, color="#0d47a1")
ax.legend(handles=[
    Line2D([], [], marker="^", ls="", mfc="#0d47a1", mec="w", ms=16, label="μPMU (8)"),
    Line2D([], [], marker="D", ls="", mfc="#2e7d32", mec="k", ms=14, label="DG / DER (3)"),
    Line2D([], [], marker="*", ls="", mfc="#c62828", mec="k", ms=22, label="Substation"),
    Line2D([], [], marker="o", ls="", mfc="w", mec="k", ms=15, label="(n) = fault zone"),
], loc="lower right", fontsize=13, framealpha=0.96, borderpad=1)

# --- right: protection + metering ---
ax = axes[1]
if meter_pts:
    xs, ys = np.array(meter_pts).T
    j = (xs.max()-xs.min())*0.004
    r = np.random.default_rng(0)
    ax.scatter(xs + r.normal(0, j, len(xs)), ys + r.normal(0, j, len(ys)),
               s=9, c="0.3", alpha=0.4, edgecolors="none", zorder=3)
for (x, y), r_ in l2:
    ax.plot(x, y, "s", ms=13, mfc="#ffd54f", mec="k", mew=1.1, zorder=7)
for (x, y), r_ in l1:
    ax.plot(x, y, "s", ms=19, mfc="#ff6f00", mec="k", mew=1.5, zorder=8)
ax.set_title(f"Protection and metering\n{len(l1)} lateral fuses (2.5x peak) + {len(l2)} sub-lateral fuses"
             f"  |  {len(meter_pts)} smart meters in 49 protection groups",
             fontsize=16, fontweight="bold", pad=16, color="#e65100")
ax.legend(handles=[
    Line2D([], [], marker="s", ls="", mfc="#ff6f00", mec="k", ms=15, label=f"Level-1 lateral fuse ({len(l1)})"),
    Line2D([], [], marker="s", ls="", mfc="#ffd54f", mec="k", ms=11, label=f"Level-2 sub-lateral fuse ({len(l2)})"),
    Line2D([], [], marker="o", ls="", mfc="0.3", mec="none", ms=7, alpha=0.5, label=f"Smart meters ({len(meter_pts)})"),
    Line2D([], [], color="0.4", lw=7.5, label="MV trunk"),
    Line2D([], [], color="0.4", lw=4.8, label="MV sub-trunk"),
    Line2D([], [], color="0.4", lw=3.0, label="MV lateral"),
], loc="lower right", fontsize=13, framealpha=0.96, borderpad=1)

fig.suptitle("EPRI Ckt7 — final configuration used for the datasets",
             fontsize=22, fontweight="bold", y=0.965)
fig.tight_layout(rect=[0, 0, 1, 0.945])
png = os.path.join(OUT, "ckt7_final_setup.png")
fig.savefig(png, dpi=150, bbox_inches="tight", facecolor="white")
print("saved", png)
