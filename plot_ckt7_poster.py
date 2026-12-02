"""
plot_ckt7_poster.py
===================
Single-panel EPRI Ckt7 drawing, rotated 90 degrees clockwise so it reads
landscape (aspect ~1.35, close to a 48x36 posterboard).

One drawing, everything on it:
  * 16 equal-length fault zones      - line colour + numbered badge on the zone
  * 48 two-level fuses               - squares, large=lateral, small=sub-lateral
  * 8 PMUs                           - triangles, labelled
  * 3 DG sites                       - diamonds, labelled
  * substation                       - star

Line width encodes downstream subtree size so the trunk reads as the trunk.
"""
import os, csv
from collections import defaultdict, deque
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import opendssdirect as dss
import advanced_pmu_fault_simulation as fs

OUT = r"C:\EPRI_Ckt7_DER_Project\Feeder_Map"
FUSECSV = r"C:\EPRI_Ckt7_DER_Project\fuse_sizing_2level.csv"
NZONE, MERGE_BELOW = 20, 0.30
PMU8 = ["PMU2", "PMU4", "PMU5", "PMU8", "PMU9", "PMU11", "PMU17", "PMU18"]
DG_SITES = ["181991", "181935", "181980"]

# 16 hand-picked, high-contrast colours (all dark enough to read on white)
ZC = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#008080",
      "#f032e6", "#9a6324", "#1f9ed4", "#808000", "#c9a227", "#000075",
      "#800000", "#66a61e", "#d1410c", "#6a3d9a"]

os.makedirs(OUT, exist_ok=True)
ROT = lambda x, y: (y, -x)          # 90 degrees clockwise

# --------------------------------------------------------------- circuit ---
dss.Basic.Start(0)
dss.Command(f'Redirect "{fs.MASTER}"')
dss.Command("Set VoltageBases=[115, 12.47, 0.48]")
dss.Command("CalcVoltageBases"); dss.Command("Solve")

coords = {}
for b in dss.Circuit.AllBusNames():
    dss.Circuit.SetActiveBus(b)
    if dss.Bus.Coorddefined():
        coords[b.upper()] = ROT(dss.Bus.X(), dss.Bus.Y())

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

# ------------------------------------------- BFS tree + equal-length zones ---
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
        for cand in [par.get(b)] + kids.get(b, []):
            if cand is not None and zol.get(cand) not in (None, zz):
                nb[zol[cand]] += 1
    if not nb:
        break
    into = max(nb, key=nb.get)
    for b in mem:
        zol[b] = into
remap = {o: i+1 for i, o in enumerate(sorted(set(zol.values())))}
zol = {b: remap[v] for b, v in zol.items()}
line_zone = {pl[b][0]: zz for b, zz in zol.items()}
zl = lens(zol)
NZ = len(zl)
print(f"zones: {NZ}  {min(zl.values()):.3f}-{max(zl.values()):.3f} km")

# ------------------------------------------------------------ line widths ---
subn = {b: 1 for b in par}
for b in reversed(order):
    if par[b] is not None:
        subn[par[b]] = subn.get(par[b], 1) + subn.get(b, 1)
mx = max(subn.values())


def lw(b1, b2):
    ds = subn.get(b2, 1) if par.get(b2) == b1 else subn.get(b1, 1)
    return 11.0 if ds >= 0.12*mx else (6.8 if ds >= 0.02*mx else 4.2)


# ------------------------------------------------------ devices / sensors ---
fuses = list(csv.DictReader(open(FUSECSV)))
l1 = [(coords[r["tap"].upper()], r) for r in fuses
      if r["level"] == "1" and r["tap"].upper() in coords]
l2 = [(coords[r["tap"].upper()], r) for r in fuses
      if r["level"] == "2" and r["tap"].upper() in coords]
PMU_LINE = dict(fs.PMU_LINES)
pmu_pts = []
for lbl in PMU8:
    dss.Circuit.SetActiveElement(f"Line.{PMU_LINE[lbl]}")
    b = dss.CktElement.BusNames()[0].split(".")[0].upper()
    if b in coords:
        pmu_pts.append((coords[b], lbl))
der_pts = [(coords[b], b) for b in DG_SITES if b in coords]
print(f"fuses L1={len(l1)} L2={len(l2)}  PMUs={len(pmu_pts)}  DGs={len(der_pts)}")

# zone badge anchor: pick the line midpoint in that zone that stays near the
# zone's length-weighted centroid but keeps clear of PMU/DG markers and of
# badges already placed, so nothing lands on top of anything else
zmid = defaultdict(list)
for nm, b1, b2, L in lines:
    zz = line_zone.get(nm)
    if zz and b1 in coords and b2 in coords:
        mx_, my_ = (coords[b1][0]+coords[b2][0])/2, (coords[b1][1]+coords[b2][1])/2
        zmid[zz].append((mx_, my_, max(L, 1e-6)))

_allxy = np.array(list(coords.values()))
R = float(np.hypot(np.ptp(_allxy[:, 0]), np.ptp(_allxy[:, 1])))
occupied = [p for p, _ in pmu_pts] + [p for p, _ in der_pts]

badge = {}
for zz in sorted(zmid):
    P = np.array(zmid[zz]); w = P[:, 2]
    cx, cy = (P[:, 0]*w).sum()/w.sum(), (P[:, 1]*w).sum()/w.sum()
    best, best_s = None, -1e18
    for px, py, _ in P:
        d_cen = np.hypot(px-cx, py-cy)
        d_occ = min([np.hypot(px-ox, py-oy) for ox, oy in occupied], default=R)
        s = 2.2*min(d_occ, 0.05*R)/R - d_cen/R          # clear first, central second
        if s > best_s:
            best_s, best = s, (px, py)
    badge[zz] = best
    occupied.append(best)

# ------------------------------------------------------------------ draw ---
fig, ax = plt.subplots(figsize=(30, 21))
fig.patch.set_facecolor("white"); ax.set_facecolor("white")

for nm, b1, b2, L in lines:
    if b1 not in coords or b2 not in coords:
        continue
    zz = line_zone.get(nm, 0)
    col = ZC[(zz-1) % len(ZC)] if zz else "#b8b8b8"
    (x1, y1), (x2, y2) = coords[b1], coords[b2]
    ax.plot([x1, x2], [y1, y2], color=col, lw=lw(b1, b2), zorder=2,
            solid_capstyle="round")

# fuses
for (x, y), _r in l2:
    ax.plot(x, y, "s", ms=13, mfc="#ffd54f", mec="#3a2c00", mew=1.4, zorder=6)
for (x, y), _r in l1:
    ax.plot(x, y, "s", ms=20, mfc="#ff6f00", mec="#1a1a1a", mew=1.9, zorder=7)

# zone badges
for zz, (bx, by) in badge.items():
    ax.text(bx, by, str(zz), fontsize=25, fontweight="bold", ha="center",
            va="center", color="white", zorder=9,
            bbox=dict(boxstyle="circle,pad=0.34", fc=ZC[(zz-1) % len(ZC)],
                      ec="white", lw=3.0))

# PMU / DG labels: pick, per marker, whichever of four offsets sits farthest
# from every other marker and from labels already placed (PMU17/PMU18 are close
# enough that fixed offsets overlap)
CAND = [(26, 18), (26, -34), (-26, 18), (-26, -34)]
placed = [p for p, _ in pmu_pts] + [p for p, _ in der_pts] + list(badge.values())
lab_at = []


def place(x, y, span):
    best, best_s = CAND[0], -1e18
    for dx, dy in CAND:
        lx, ly = x + dx/1000.0*R, y + dy/1000.0*R
        d1 = min([np.hypot(lx-ox, ly-oy) for ox, oy in placed], default=R)
        d2 = min([np.hypot(lx-ox, ly-oy) for ox, oy in lab_at], default=R)
        s = min(d1, d2) - span*abs(min(dx, 0))/1000.0*R
        if s > best_s:
            best_s, best = s, (dx, dy)
    lab_at.append((x + best[0]/1000.0*R, y + best[1]/1000.0*R))
    return best


for (x, y), lbl in pmu_pts:
    ax.plot(x, y, "^", ms=32, mfc="#0d47a1", mec="white", mew=3.0, zorder=11)
    off = place(x, y, 0.0)
    ax.annotate(lbl, (x, y), textcoords="offset points", xytext=off,
                fontsize=20, fontweight="bold", color="#0d47a1", zorder=12,
                ha="left" if off[0] > 0 else "right",
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#0d47a1", lw=1.8))

for (x, y), b in der_pts:
    ax.plot(x, y, "D", ms=28, mfc="#2e7d32", mec="black", mew=2.2, zorder=11)
    off = place(x, y, 0.0)
    ax.annotate(f"DG {b}", (x, y), textcoords="offset points", xytext=off,
                fontsize=19, fontweight="bold", color="#1b5e20", zorder=12,
                ha="left" if off[0] > 0 else "right",
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#2e7d32", lw=1.8))

# substation: the head bus itself carries no coordinate, so walk out to the
# nearest bus that does
def nearest_coord(start):
    seen = {start}; qq = deque([start])
    while qq:
        x = qq.popleft()
        if x in coords:
            return x
        for nb, _, _ in adj[x]:
            if nb not in seen:
                seen.add(nb); qq.append(nb)
    return None


sx, sy = coords[nearest_coord(SUB)]
ax.plot(sx, sy, "*", ms=62, mfc="#c62828", mec="black", mew=2.2, zorder=13)
ax.annotate("SUBSTATION\n12.47 kV", (sx, sy), textcoords="offset points",
            xytext=(30, 18), fontsize=23, fontweight="bold", color="#c62828",
            zorder=13, ha="left",
            bbox=dict(boxstyle="round,pad=0.34", fc="white", ec="#c62828", lw=2.2))

ax.set_aspect("equal"); ax.axis("off")

leg = ax.legend(handles=[
    Line2D([], [], marker="*", ls="", mfc="#c62828", mec="k", ms=30, label="Substation"),
    Line2D([], [], marker="^", ls="", mfc="#0d47a1", mec="w", mew=2, ms=22,
           label=f"\u03bcPMU  ({len(pmu_pts)})"),
    Line2D([], [], marker="D", ls="", mfc="#2e7d32", mec="k", ms=19,
           label=f"DG \u2014 Cat 3520, 1.6 MW  ({len(der_pts)})"),
    Line2D([], [], marker="s", ls="", mfc="#ff6f00", mec="k", ms=19,
           label=f"Lateral fuse, level 1  ({len(l1)})"),
    Line2D([], [], marker="s", ls="", mfc="#ffd54f", mec="#3a2c00", ms=13,
           label=f"Sub-lateral fuse, level 2  ({len(l2)})"),
    Line2D([], [], marker="o", ls="", mfc="#555555", mec="w", mew=2, ms=22,
           label="Numbered circle = fault zone"),
    Line2D([], [], color="#888888", lw=11.0, label="MV trunk"),
    Line2D([], [], color="#888888", lw=6.8, label="MV sub-trunk"),
    Line2D([], [], color="#888888", lw=4.2, label="MV lateral"),
], loc="lower right", fontsize=21, framealpha=0.97, borderpad=1.4,
    labelspacing=1.0, handletextpad=1.4)
leg.set_zorder(20)

ln = np.array(list(zl.values()))
fig.suptitle("EPRI Ckt7 \u2014 12.47 kV feeder configuration", fontsize=44,
             fontweight="bold", y=0.975)
ax.set_title(f"{NZ} equal-length fault zones ({ln.min():.2f}\u2013{ln.max():.2f} km)   |   "
             f"{len(l1)+len(l2)} fuses, two levels   |   {len(pmu_pts)} \u03bcPMUs   |   "
             f"{len(der_pts)} DG sites   |   867 customers",
             fontsize=26, pad=22, color="#333333")

fig.tight_layout(rect=[0, 0, 1, 0.955])
png = os.path.join(OUT, "ckt7_poster_horizontal.png")
fig.savefig(png, dpi=170, bbox_inches="tight", facecolor="white")
fig.savefig(os.path.join(OUT, "ckt7_poster_horizontal.pdf"), bbox_inches="tight",
            facecolor="white")
print("saved", png)
