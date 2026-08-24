"""
plot_feeder_map.py
==================
EPRI Ckt7 feeder map + main-trunk tap-off identification. 100% model-derived:
  * geometry from BusCoords_ckt7.dss (via the compiled circuit)
  * trunk traced by following max line current from the substation at peak
  * tap-off buses = trunk buses where other energized MV lines depart
  * sensors: 19 PMUs (line bus1), 20 DGs (seed 2025), 2 capacitor banks

Outputs (Feeder_Map/):
  ckt7_feeder_map.pdf   vector -- infinite zoom, no pixelation
  ckt7_feeder_map.png   300 dpi raster for Word
  trunk_tap_buses.csv   tap bus, coords, lateral line(s), phases, current
"""

import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict
import opendssdirect as dss

MASTER = r"C:\EPRI_Ckt7_DER_Project\02_Base_Allocated\Master_ckt7_sim.dss"
OUTDIR = r"C:\EPRI_Ckt7_DER_Project\Feeder_Map"
MV_KV  = 12470 / 1.7321 / 1000
DG_SEED, DG_COUNT = 2025, 20

PMU_LINES = [("PMU1","215299"),("PMU2","298366"),("PMU3","157115"),("PMU4","157152"),
             ("PMU5","157168"),("PMU6","175038"),("PMU7","255473"),("PMU8","175060"),
             ("PMU9","175064"),("PMU10","175085"),("PMU11","175087"),("PMU12","182907"),
             ("PMU13","182915"),("PMU14","157127"),("PMU15","318388"),("PMU16","175042"),
             ("PMU17","262345"),("PMU18","174952"),("PMU19","175054")]

os.makedirs(OUTDIR, exist_ok=True)

# ---------------------------------------------------------------- compile
dss.Basic.Start(0)
dss.Command(f'Redirect "{MASTER}"')
dss.Command("Set VoltageBases=[115, 12.47, 0.48]")
dss.Command("CalcVoltageBases")
dss.Command("set loadmult=1.0")
dss.Command("set controlmode=static")
dss.Command("set maxcontroliter=100")
dss.Command("Solve")
print(f"Compiled + solved at peak. Converged: {dss.Solution.Converged()}")

# ---------------------------------------------------------------- geometry
coords = {}
for b in dss.Circuit.AllBusNames():
    dss.Circuit.SetActiveBus(b)
    if dss.Bus.Coorddefined():
        coords[b.upper()] = (dss.Bus.X(), dss.Bus.Y())
print(f"Buses with coordinates: {len(coords)}")

# line table: name, endpoints, phases, enabled, current
lines = {}
i = dss.Lines.First()
while i > 0:
    nm  = dss.Lines.Name().upper()
    b1  = dss.Lines.Bus1().split(".")[0].upper()
    b2  = dss.Lines.Bus2().split(".")[0].upper()
    ph  = dss.Lines.Phases()
    dss.Circuit.SetActiveElement(f"Line.{nm}")
    en  = dss.CktElement.Enabled()
    imax = 0.0
    if en:
        cm = dss.CktElement.CurrentsMagAng()
        imax = max(cm[0:2*ph:2]) if ph else 0.0
    lines[nm] = dict(b1=b1, b2=b2, ph=ph, en=en, i=imax)
    i = dss.Lines.Next()

drawable = {nm: L for nm, L in lines.items() if L["b1"] in coords and L["b2"] in coords}
print(f"Drawable MV lines: {len(drawable)}")

# adjacency over drawable, energized lines
adj = defaultdict(list)
for nm, L in drawable.items():
    if L["en"]:
        adj[L["b1"]].append((L["b2"], nm))
        adj[L["b2"]].append((L["b1"], nm))

# ---------------------------------------------------------------- substation
dss.Meters.First()
elem = dss.Meters.MeteredElement()
term = dss.Meters.MeteredTerminal()
dss.Circuit.SetActiveElement(elem)
substation = dss.CktElement.BusNames()[term - 1].split(".")[0].upper()
print(f"Substation bus: {substation}   head current: {lines[elem.split('.')[1].upper()]['i']:.0f} A"
      if elem.split('.')[1].upper() in lines else f"Substation bus: {substation}")

# ---------------------------------------------------------------- trunk trace
# Greedy walk: from the substation always follow the unvisited line with the
# highest current. Stops when nothing energized (>5 A) remains ahead.
trunk_buses = [substation]
trunk_lines = []
splits      = []          # (bus, followed_line, followed_A, runnerup_line, runnerup_A)
visited     = {substation}
used_lines  = set()
cur = substation
while True:
    cands = [(lines[nm]["i"], nb, nm) for nb, nm in adj[cur]
             if nm not in used_lines and nb not in visited and lines[nm]["i"] > 5.0]
    if not cands:
        break
    cands.sort(reverse=True)
    best_i, best_b, best_nm = cands[0]
    if len(cands) > 1 and cands[1][0] > 0.5 * best_i:
        splits.append((cur, best_nm, best_i, cands[1][2], cands[1][0]))
    trunk_lines.append(best_nm)
    used_lines.add(best_nm)
    visited.add(best_b)
    trunk_buses.append(best_b)
    cur = best_b
print(f"Trunk: {len(trunk_lines)} line segments, ends at {cur}")
for s in splits:
    print(f"  major split at {s[0]}: followed {s[1]} ({s[2]:.0f} A), runner-up {s[3]} ({s[4]:.0f} A)")

# ---------------------------------------------------------------- tap-offs
trunk_set = set(trunk_buses)
taps = []   # (bus, [(line, phases, amps, other_end), ...])
for b in trunk_buses:
    lat = [(nm, lines[nm]["ph"], lines[nm]["i"], nb) for nb, nm in adj[b]
           if nm not in trunk_lines and lines[nm]["en"]]
    if lat:
        taps.append((b, lat))
print(f"Tap-off buses on trunk: {len(taps)}")

with open(os.path.join(OUTDIR, "trunk_tap_buses.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["tap_bus", "x", "y", "lateral_line", "phases", "amps_at_peak", "feeds_toward_bus"])
    for b, lat in taps:
        x, y = coords[b]
        for nm, ph, amps, nb in lat:
            w.writerow([b, f"{x:.1f}", f"{y:.1f}", nm, ph, f"{amps:.1f}", nb])

# ---------------------------------------------------------------- sensors
pmu_pts = {}
for lbl, ln in PMU_LINES:
    L = lines[ln.upper()]
    x1, y1 = coords[L["b1"]]; x2, y2 = coords[L["b2"]]
    pmu_pts[lbl] = ((x1 + x2) / 2, (y1 + y2) / 2)

mv3 = sorted(b for b in dss.Circuit.AllBusNames()
             if (dss.Circuit.SetActiveBus(b) or True)
             and abs(dss.Bus.kVBase() - MV_KV) < 0.5 and dss.Bus.NumNodes() >= 3)
mv3 = sorted(b.upper() for b in mv3)
dg_buses = list(np.random.default_rng(DG_SEED).choice(mv3, size=DG_COUNT, replace=False))
dg_pts = [coords[b] for b in dg_buses if b in coords]

cap_pts = {}
i = dss.Capacitors.First()
while i > 0:
    nm = dss.Capacitors.Name()
    dss.Circuit.SetActiveElement(f"Capacitor.{nm}")
    cb = dss.CktElement.BusNames()[0].split(".")[0].upper()
    if cb in coords:
        cap_pts[nm.upper()] = coords[cb]
    i = dss.Capacitors.Next()

# open switches (context)
open_sw = [(nm, L) for nm, L in drawable.items()
           if not L["en"]]

# ---------------------------------------------------------------- plot
fig, ax = plt.subplots(figsize=(17, 22))

for nm, L in drawable.items():             # backbone
    if not L["en"]:
        continue
    (x1, y1), (x2, y2) = coords[L["b1"]], coords[L["b2"]]
    ax.plot([x1, x2], [y1, y2], color="0.62", lw=0.9 if L["ph"] == 3 else 0.5,
            zorder=1)

for nm in trunk_lines:                     # trunk
    L = lines[nm]
    (x1, y1), (x2, y2) = coords[L["b1"]], coords[L["b2"]]
    ax.plot([x1, x2], [y1, y2], color="#c62828", lw=2.6, zorder=3,
            solid_capstyle="round")

for nm, L in open_sw:                      # open switches
    (x1, y1), (x2, y2) = coords[L["b1"]], coords[L["b2"]]
    ax.plot([x1, x2], [y1, y2], color="k", lw=1.2, ls=(0, (2, 2)), zorder=2)
    ax.plot((x1 + x2) / 2, (y1 + y2) / 2, "x", color="k", ms=7, mew=1.6, zorder=4)

for b, lat in taps:                        # tap-off buses
    x, y = coords[b]
    ax.plot(x, y, "o", ms=7, mfc="none", mec="#1565c0", mew=1.6, zorder=5)
    ax.annotate(b, (x, y), textcoords="offset points", xytext=(4, 4),
                fontsize=5.2, color="#1565c0", zorder=6)

if dg_pts:                                 # DGs
    xs, ys = zip(*dg_pts)
    ax.plot(xs, ys, "s", ms=8, mfc="#2e7d32", mec="k", mew=0.6, ls="", zorder=5,
            alpha=0.9)

for lbl, (x, y) in pmu_pts.items():        # PMUs
    ax.plot(x, y, "^", ms=10, mfc="#f9a825", mec="k", mew=0.8, zorder=6)
    ax.annotate(lbl, (x, y), textcoords="offset points", xytext=(5, -9),
                fontsize=6.5, fontweight="bold", zorder=7)

for nm, (x, y) in cap_pts.items():         # capacitors
    ax.plot(x, y, "D", ms=9, mfc="#6a1b9a", mec="k", mew=0.8, zorder=6)
    ax.annotate(nm, (x, y), textcoords="offset points", xytext=(5, 5),
                fontsize=6.5, color="#6a1b9a", zorder=7)

sx, sy = coords[substation]                # substation
ax.plot(sx, sy, "*", ms=22, mfc="#d32f2f", mec="k", mew=0.9, zorder=8)
ax.annotate("SUBSTATION", (sx, sy), textcoords="offset points", xytext=(8, 8),
            fontsize=9, fontweight="bold", color="#d32f2f", zorder=8)

from matplotlib.lines import Line2D
handles = [
    Line2D([], [], color="#c62828", lw=2.6, label="Main trunk (max-current path)"),
    Line2D([], [], color="0.62", lw=0.9, label="MV lines (3-ph heavier)"),
    Line2D([], [], color="k", lw=1.2, ls=(0, (2, 2)), marker="x", ms=7,
           label="Open switch (normally open)"),
    Line2D([], [], marker="o", ls="", mfc="none", mec="#1565c0", ms=7, mew=1.6,
           label=f"Trunk tap-off bus ({len(taps)})"),
    Line2D([], [], marker="^", ls="", mfc="#f9a825", mec="k", ms=10,
           label="uPMU (19)"),
    Line2D([], [], marker="s", ls="", mfc="#2e7d32", mec="k", ms=8,
           label="DG 1.6 MW (20)"),
    Line2D([], [], marker="D", ls="", mfc="#6a1b9a", mec="k", ms=9,
           label="Capacitor bank (2)"),
    Line2D([], [], marker="*", ls="", mfc="#d32f2f", mec="k", ms=16,
           label="Substation"),
]
ax.legend(handles=handles, loc="lower right", fontsize=9, framealpha=0.95)
ax.set_title("EPRI Ckt7 - MV Feeder Map (model coordinates)\n"
             "trunk traced by peak-load current; tap-off buses labeled",
             fontsize=13)
ax.set_aspect("equal")
ax.axis("off")
fig.tight_layout()

pdf = os.path.join(OUTDIR, "ckt7_feeder_map.pdf")
png = os.path.join(OUTDIR, "ckt7_feeder_map.png")
fig.savefig(pdf, bbox_inches="tight")
fig.savefig(png, dpi=300, bbox_inches="tight")
print(f"\nSaved:\n  {pdf}\n  {png}\n  {os.path.join(OUTDIR, 'trunk_tap_buses.csv')}")
