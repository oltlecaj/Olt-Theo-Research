"""
plot_feeder_drawing.py
======================
Static feeder drawing of EPRI Ckt7: fault zones (line colour), smart meters
(at their MV feed bus), lateral fuses, and the substation. Model-derived
geometry from BusCoords; smart meters have no coordinates of their own, so
each is drawn at the MV bus that serves it (traced through its service xfmr).

Outputs: Feeder_Map/ckt7_drawing.pdf (vector) + .png (300 dpi, white bg).
"""
import os, csv
import numpy as np
from collections import defaultdict, deque
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import opendssdirect as dss
import advanced_pmu_fault_simulation as fs

OUT = r"C:\EPRI_Ckt7_DER_Project\Feeder_Map"
FUSECSV = r"C:\EPRI_Ckt7_DER_Project\fuse_sizing_nodg.csv"
SM_CSV = r"C:\EPRI_Ckt7_DER_Project\smart_meter_locations.csv"
os.makedirs(OUT, exist_ok=True)

dss.Basic.Start(0)
dss.Command(f'Redirect "{fs.MASTER}"')
dss.Command("Set VoltageBases=[115, 12.47, 0.48]")
dss.Command("CalcVoltageBases"); dss.Command("Solve")

# --- coordinates ---
coords = {}
for b in dss.Circuit.AllBusNames():
    dss.Circuit.SetActiveBus(b)
    if dss.Bus.Coorddefined():
        coords[b.upper()] = (dss.Bus.X(), dss.Bus.Y())

# --- full adjacency (lines + transformers), and MV line list ---
adj = defaultdict(list)
lines = []
i = dss.Lines.First()
while i > 0:
    nm = dss.Lines.Name().upper()
    b1 = dss.Lines.Bus1().split(".")[0].upper(); b2 = dss.Lines.Bus2().split(".")[0].upper()
    dss.Circuit.SetActiveElement(f"Line.{nm}")
    en = dss.CktElement.Enabled()
    lines.append((nm, b1, b2, dss.Lines.Phases(), en))
    if en:
        adj[b1].append(b2); adj[b2].append(b1)
    i = dss.Lines.Next()
i = dss.Transformers.First()
while i > 0:
    nm = dss.Transformers.Name().upper(); dss.Circuit.SetActiveElement(f"Transformer.{nm}")
    bs = [b.split(".")[0].upper() for b in dss.CktElement.BusNames()]
    for a in range(len(bs)):
        for b in range(a+1, len(bs)):
            adj[bs[a]].append(bs[b]); adj[bs[b]].append(bs[a])
    i = dss.Transformers.Next()

# --- fault zones ---
mv_buses = fs.get_3phase_mv_buses(); mv_set = set(mv_buses)
adj_mv, _ = fs.build_mv_adjacency(mv_set)
bus_zone = fs.build_bus_zone_map(adj_mv, mv_set)

# --- substation ---
dss.Meters.First(); elem = dss.Meters.MeteredElement(); term = dss.Meters.MeteredTerminal()
dss.Circuit.SetActiveElement(elem)
SUB = dss.CktElement.BusNames()[term-1].split(".")[0].upper()

# --- map each smart meter to the nearest bus that has coordinates (its MV feed) ---
def nearest_coord_bus(start):
    seen = {start}; q = deque([start])
    while q:
        x = q.popleft()
        if x in coords:
            return x
        for nb in adj[x]:
            if nb not in seen:
                seen.add(nb); q.append(nb)
    return None

meter_pts = []
with open(SM_CSV) as f:
    for row in csv.DictReader(f):
        b0 = row["Bus1"].split(".")[0].upper()
        mb = nearest_coord_bus(b0)
        if mb:
            meter_pts.append(coords[mb])
print(f"meters placed: {len(meter_pts)} / mapped to MV feed buses")

# --- fuses (tap bus has coords) ---
fuse_pts = []
with open(FUSECSV) as f:
    for r in csv.DictReader(f):
        tb = r["tap"].upper()
        if tb in coords:
            fuse_pts.append(coords[tb])
print(f"fuses: {len(fuse_pts)}")

# --- DER placements (DGs on the 3 biggest customers) ---
DG_SITES = ["181991", "181935", "181980"]   # customers 1001577, 1001933, 1000764
der_pts = [(coords[b], b) for b in DG_SITES if b in coords]
print(f"DERs: {len(der_pts)}")

# --- downstream MV-subtree size per bus (weights the trunk vs the laterals) ---
# Not to scale: line WIDTH encodes how much of the feeder is downstream, so the
# medium-voltage backbone (whole feeder below it) is thickest and taps are thin.
line_adj = defaultdict(list)
for nm, b1, b2, ph, en in lines:
    if en and b1 in coords and b2 in coords:
        line_adj[b1].append(b2); line_adj[b2].append(b1)
root = SUB if SUB in line_adj else nearest_coord_bus(SUB)
parent_t = {root: None}; order = [root]; q = deque([root])
while q:
    x = q.popleft()
    for nb in line_adj[x]:
        if nb not in parent_t:
            parent_t[nb] = x; order.append(nb); q.append(nb)
subtree = {b: 1 for b in parent_t}
for b in reversed(order):
    if parent_t[b] is not None:
        subtree[parent_t[b]] += subtree[b]
maxsub = max(subtree.values())

LW_TRUNK, LW_MAJOR, LW_MINOR = 9.5, 6.2, 4.4

def line_style(b1, b2):
    """(width, tier) from the downstream subtree size of this line's child end."""
    if parent_t.get(b1) == b2:
        ds = subtree.get(b1, 1)
    elif parent_t.get(b2) == b1:
        ds = subtree.get(b2, 1)
    else:
        ds = min(subtree.get(b1, 1), subtree.get(b2, 1))
    if ds >= 0.12 * maxsub:
        return LW_TRUNK, "trunk"
    if ds >= 0.02 * maxsub:
        return LW_MAJOR, "major"
    return LW_MINOR, "minor"

# ================= draw =================
fig, ax = plt.subplots(figsize=(17, 21))
fig.patch.set_facecolor("white"); ax.set_facecolor("white")
cmap = plt.get_cmap("tab20")
zmax = max(bus_zone.values())

# lines coloured by fault zone; width by downstream size (trunk thickest)
tier_ct = defaultdict(int)
for nm, b1, b2, ph, en in lines:
    if not en or b1 not in coords or b2 not in coords:
        continue
    z = bus_zone.get(b2, bus_zone.get(b1, 0))
    col = cmap((z - 1) % 20 / 20.0) if z >= 1 else "0.45"   # darker gray for unzoned laterals
    (x1, y1), (x2, y2) = coords[b1], coords[b2]
    lw, tier = line_style(b1, b2)
    tier_ct[tier] += 1
    ax.plot([x1, x2], [y1, y2], color=col, lw=lw, zorder=2, solid_capstyle="round")
print("line tiers:", dict(tier_ct))

# smart meters at MV feed buses (jittered so density shows)
if meter_pts:
    xs, ys = np.array(meter_pts).T
    span = (xs.max()-xs.min())
    j = span * 0.004
    xs = xs + np.random.default_rng(0).normal(0, j, len(xs))
    ys = ys + np.random.default_rng(1).normal(0, j, len(ys))
    ax.scatter(xs, ys, s=7, c="0.3", alpha=0.4, edgecolors="none", zorder=3)

# fuses / taps -- larger, with a white halo so they read over the thick lines
if fuse_pts:
    fx, fy = np.array(fuse_pts).T
    ax.scatter(fx, fy, s=330, marker="s", facecolor="white", edgecolor="white",
               linewidths=0, zorder=5.8)
    ax.scatter(fx, fy, s=230, marker="s", facecolor="#ff6f00", edgecolor="k",
               linewidths=1.3, zorder=6)

# DER placements (green diamonds, labelled)
for (x, y), b in der_pts:
    ax.plot(x, y, "D", ms=19, mfc="#2e7d32", mec="k", mew=1.7, zorder=9)
    ax.annotate(f"DG @ {b}", (x, y), textcoords="offset points", xytext=(15, 10),
                fontsize=12, fontweight="bold", color="#1b5e20", zorder=10,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#2e7d32", lw=0.8, alpha=0.85))

# zone number labels at zone centroids
zone_bus = defaultdict(list)
for b, z in bus_zone.items():
    if b in coords:
        zone_bus[z].append(coords[b])
for z, pts in zone_bus.items():
    if z < 1:
        continue
    cx = np.mean([p[0] for p in pts]); cy = np.mean([p[1] for p in pts])
    ax.text(cx, cy, str(z), fontsize=13, fontweight="bold", ha="center", va="center",
            color="k", zorder=7,
            bbox=dict(boxstyle="circle,pad=0.25", fc=cmap((z-1) % 20/20.0), ec="k", lw=0.8, alpha=0.9))

# substation (its own bus may have no coords -> use the feeder-head bus)
sx, sy = coords[SUB] if SUB in coords else coords[nearest_coord_bus(SUB)]
ax.plot(sx, sy, "*", ms=30, mfc="#c62828", mec="k", mew=1.2, zorder=8)
ax.annotate("SUBSTATION", (sx, sy), textcoords="offset points", xytext=(10, 10),
            fontsize=12, fontweight="bold", color="#c62828", zorder=8)

handles = [
    Line2D([], [], color="0.4", lw=LW_TRUNK, solid_capstyle="round", label="MV main line / trunk"),
    Line2D([], [], color="0.4", lw=LW_MAJOR, solid_capstyle="round", label="MV sub-trunk"),
    Line2D([], [], color="0.4", lw=LW_MINOR, solid_capstyle="round", label="MV lateral (taps off trunk)"),
    Line2D([], [], marker="o", ls="", mfc="0.35", mec="none", ms=6, alpha=0.5,
           label=f"Smart meters ({len(meter_pts)}, at MV feed bus)"),
    Line2D([], [], marker="s", ls="", mfc="#ff6f00", mec="k", ms=15, label=f"Lateral fuses / taps ({len(fuse_pts)})"),
    Line2D([], [], marker="D", ls="", mfc="#2e7d32", mec="k", ms=12, label=f"DER / DG ({len(der_pts)}× Cat 3520, 1.6 MW)"),
    Line2D([], [], marker="*", ls="", mfc="#c62828", mec="k", ms=20, label="Substation"),
    Line2D([], [], marker="o", ls="", mfc="w", mec="k", ms=13, label="(n) = fault zone number"),
]
ax.legend(handles=handles, loc="lower right", fontsize=11.5, framealpha=0.96, borderpad=1,
          title="lines coloured by fault zone", title_fontsize=10)
ax.set_title("EPRI Ckt7 — Feeder Drawing: Zones, Smart Meters, Fuses & DER Placements",
             fontsize=15, fontweight="bold", pad=14)
ax.set_aspect("equal"); ax.axis("off")
fig.tight_layout()

pdf = os.path.join(OUT, "ckt7_drawing.pdf"); png = os.path.join(OUT, "ckt7_drawing.png")
fig.savefig(pdf, bbox_inches="tight", facecolor="white")
fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
print(f"saved:\n  {pdf}\n  {png}")
print(f"zones drawn: {sorted(z for z in zone_bus if z >= 1)}")
