"""
plot_zone_comparison.py
=======================
Side-by-side map of the CURRENT 19 fault zones vs the proposed EQUAL-LENGTH
zones, so the re-segmentation is visible rather than just tabulated.

Left  : current zones -- wildly uneven (43 m to 2571 m, a 60x spread). The
        five zones under ~200 m are shorter than the distance estimator's
        error (median 27 m, MAE 72 m) and score ~0%.
Right : equal-length partition -- bottom-up subtree cuts, so every zone is a
        single CONNECTED piece of feeder (a DFS/traversal-order cut is not:
        it slices across backtrack points and leaves zones in several
        disconnected fragments).

Line width encodes downstream size as in plot_feeder_drawing.py, so the trunk
reads as the trunk.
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
NZONE = 20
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
adj_mv, _ = fs.build_mv_adjacency(mvs)
old_zone = fs.build_bus_zone_map(adj_mv, mvs)

adj = defaultdict(list); lines = []
i = dss.Lines.First()
while i > 0:
    nm = dss.Lines.Name().upper()
    b1 = dss.Lines.Bus1().split(".")[0].upper(); b2 = dss.Lines.Bus2().split(".")[0].upper()
    L = dss.Lines.Length()/1000.0; ph = dss.Lines.Phases()
    dss.Circuit.SetActiveElement(f"Line.{nm}")
    if dss.CktElement.Enabled():
        adj[b1].append((b2, nm, L)); adj[b2].append((b1, nm, L))
        lines.append((nm, b1, b2, L, ph))
    i = dss.Lines.Next()

dss.Meters.First(); el = dss.Meters.MeteredElement(); tm = dss.Meters.MeteredTerminal()
dss.Circuit.SetActiveElement(el)
SUB = dss.CktElement.BusNames()[tm-1].split(".")[0].upper()

# ---------- BFS tree + bottom-up equal-length partition ----------
par = {SUB: None}; parline = {}; order = [SUB]; q = deque([SUB])
while q:
    x = q.popleft()
    for nb, nm, L in adj[x]:
        if nb not in par:
            par[nb] = x; parline[nb] = (nm, L); order.append(nb); q.append(nb)
kids = defaultdict(list)
for b, p in par.items():
    if p is not None:
        kids[p].append(b)

mvl = lambda nm, a, b: (a in mvs or b in mvs)
total = sum(L for b, (nm, L) in parline.items() if mvl(nm, par[b], b))
target = total / NZONE
acc = defaultdict(float); zol = {}; z = [0]

def close(root, zid):
    st = [root]
    while st:
        x = st.pop()
        if x in parline and x not in zol:
            zol[x] = zid
        for c in kids[x]:
            if c not in zol:
                st.append(c)

for b in reversed(order):
    nl = parline.get(b)
    own = nl[1] if nl and mvl(nl[0], par[b], b) else 0.0
    acc[b] += own
    if acc[b] >= target and par[b] is not None:
        z[0] += 1; close(b, z[0]); acc[b] = 0.0
    if par[b] is not None:
        acc[par[b]] += acc[b]
z[0] += 1
for b in order:
    if b in parline and b not in zol:
        zol[b] = z[0]
new_line_zone = {parline[b][0]: zz for b, zz in zol.items()}
zlen = defaultdict(float)
for b, zz in zol.items():
    nm, L = parline[b]
    if mvl(nm, par[b], b):
        zlen[zz] += L
print(f"equal zones: {len(zlen)}   min {min(zlen.values()):.3f}  "
      f"median {np.median(list(zlen.values())):.3f}  max {max(zlen.values()):.3f} km")

# ---------- line width by downstream subtree size ----------
sub_n = {b: 1 for b in par}
for b in reversed(order):
    if par[b] is not None:
        sub_n[par[b]] = sub_n.get(par[b], 1) + sub_n.get(b, 1)
mx = max(sub_n.values())
def lw_of(b1, b2):
    ds = sub_n.get(b2, 1) if par.get(b2) == b1 else sub_n.get(b1, 1)
    if ds >= 0.12*mx: return 7.0
    if ds >= 0.02*mx: return 4.5
    return 2.8

# ---------- old zone lengths for the caption ----------
old_len = defaultdict(float)
for nm, b1, b2, L, ph in lines:
    zz = old_zone.get(b2, old_zone.get(b1, 0))
    if zz and zz >= 1:
        old_len[zz] += L

cmap = plt.get_cmap("tab20")
fig, axes = plt.subplots(1, 2, figsize=(26, 17))
fig.patch.set_facecolor("white")

for ax, mode in zip(axes, ("old", "new")):
    ax.set_facecolor("white")
    zpts = defaultdict(list)
    for nm, b1, b2, L, ph in lines:
        if b1 not in coords or b2 not in coords:
            continue
        if mode == "old":
            zz = old_zone.get(b2, old_zone.get(b1, 0))
        else:
            zz = new_line_zone.get(nm, 0)
        col = cmap(((zz-1) % 20)/20.0) if zz and zz >= 1 else "0.75"
        (x1, y1), (x2, y2) = coords[b1], coords[b2]
        ax.plot([x1, x2], [y1, y2], color=col, lw=lw_of(b1, b2), zorder=2,
                solid_capstyle="round")
        if zz and zz >= 1:
            zpts[zz] += [coords[b1], coords[b2]]
    for zz, pts in zpts.items():
        cx = np.mean([p[0] for p in pts]); cy = np.mean([p[1] for p in pts])
        ax.text(cx, cy, str(zz), fontsize=17, fontweight="bold", ha="center", va="center",
                zorder=8, color="k",
                bbox=dict(boxstyle="circle,pad=0.28", fc=cmap(((zz-1) % 20)/20.0),
                          ec="k", lw=1.2, alpha=0.95))
    sx, sy = coords.get(SUB, list(coords.values())[0])
    ax.plot(sx, sy, "*", ms=34, mfc="#c62828", mec="k", mew=1.4, zorder=9)
    ax.annotate("SUBSTATION", (sx, sy), textcoords="offset points", xytext=(12, 12),
                fontsize=14, fontweight="bold", color="#c62828", zorder=9)
    if mode == "old":
        ln = np.array(list(old_len.values()))
        ax.set_title(f"CURRENT zones  ({len(old_len)} zones)\n"
                     f"length {ln.min()*1:.3f} – {ln.max():.3f} km   "
                     f"spread {ln.max()/ln.min():.0f}×   "
                     f"5 zones below the 72 m error bar score ~0%",
                     fontsize=16, fontweight="bold", pad=16, color="#b71c1c")
    else:
        ln = np.array(list(zlen.values()))
        ax.set_title(f"EQUAL-LENGTH zones  ({len(zlen)} zones)\n"
                     f"length {ln.min():.3f} – {ln.max():.3f} km   "
                     f"spread {ln.max()/ln.min():.1f}×   "
                     f"every zone one connected piece",
                     fontsize=16, fontweight="bold", pad=16, color="#1b5e20")
    ax.set_aspect("equal"); ax.axis("off")

handles = [Line2D([], [], color="0.4", lw=7, label="MV main line / trunk"),
           Line2D([], [], color="0.4", lw=4.5, label="MV sub-trunk"),
           Line2D([], [], color="0.4", lw=2.8, label="MV lateral"),
           Line2D([], [], marker="*", ls="", mfc="#c62828", mec="k", ms=22, label="Substation"),
           Line2D([], [], marker="o", ls="", mfc="w", mec="k", ms=15, label="(n) = zone number")]
axes[1].legend(handles=handles, loc="lower right", fontsize=13, framealpha=0.96, borderpad=1)
fig.suptitle("EPRI Ckt7 — fault-zone definition: current vs equal-length re-segmentation",
             fontsize=20, fontweight="bold", y=0.965)
fig.tight_layout(rect=[0, 0, 1, 0.95])
png = os.path.join(OUT, "zone_comparison.png")
fig.savefig(png, dpi=150, bbox_inches="tight", facecolor="white")
print("saved", png)
