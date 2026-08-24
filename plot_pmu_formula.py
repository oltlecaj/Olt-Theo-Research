"""
plot_pmu_formula.py
===================
Simple schematic of the two-ended (two-PMU) fault-distance formula.
Outputs Feeder_Map/pmu_formula.{pdf,png} (white background, for a paper).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow, Rectangle

OUT = r"C:\EPRI_Ckt7_DER_Project\Feeder_Map"
os.makedirs(OUT, exist_ok=True)

fig, ax = plt.subplots(figsize=(12, 6))
fig.patch.set_facecolor("white"); ax.set_facecolor("white")
ax.set_xlim(0, 12); ax.set_ylim(0, 8); ax.axis("off")

xA, xB, xF, yL = 1.7, 10.3, 6.0, 6.0
ydim = 4.4
LINE = "#222222"; BLUE = "#1565c0"; RED = "#d32f2f"

# conductor
ax.plot([xA, xB], [yL, yL], color=LINE, lw=3.2, solid_capstyle="round", zorder=2)

# PMU boxes + measured quantities
for x, name, vi in [(xA, "PMU A", r"$V_1,\ I_1$"), (xB, "PMU B", r"$V_2,\ I_2$")]:
    ax.add_patch(Rectangle((x-0.6, yL+0.5), 1.2, 0.72, fc=BLUE, ec="k", lw=1.2, zorder=4))
    ax.text(x, yL+0.86, name, color="w", ha="center", va="center", fontsize=12.5, fontweight="bold", zorder=5)
    ax.plot([x, x], [yL, yL+0.5], color="k", lw=1.4, zorder=3)
    ax.plot(x, yL, "o", ms=8, mfc="k", mec="k", zorder=5)
    ax.text(x, yL-0.55, vi, ha="center", va="center", fontsize=15, zorder=5)
    ax.text(x, yL-0.98, "(measured here)", ha="center", va="center", fontsize=9, color="0.45", style="italic")

# fault currents (toward the fault)
ax.add_patch(FancyArrow(xA+1.0, yL+0.23, 1.2, 0, width=0.012, head_width=0.15,
                        head_length=0.22, fc=LINE, ec=LINE, length_includes_head=True, zorder=3))
ax.text(xA+1.6, yL+0.46, r"$I_1$", fontsize=14, ha="center")
ax.add_patch(FancyArrow(xB-1.0, yL+0.23, -1.2, 0, width=0.012, head_width=0.15,
                        head_length=0.22, fc=LINE, ec=LINE, length_includes_head=True, zorder=3))
ax.text(xB-1.6, yL+0.46, r"$I_2$", fontsize=14, ha="center")

# line impedance label (top centre, clear of the boxes)
ax.text(xF, yL+0.82, r"line impedance  $Z$  ($\Omega$/km)", ha="center", va="center", fontsize=11.5, color="0.3")

# fault: short zig-zag + star, labelled
zx = [xF, xF-0.18, xF+0.18, xF]
zy = [yL, yL-0.24, yL-0.48, yL-0.7]
ax.plot(zx, zy, color=RED, lw=2.4, zorder=4)
ax.plot(xF, yL, "*", ms=22, mfc=RED, mec="k", mew=1.0, zorder=6)
ax.text(xF+0.42, yL-0.30, r"Fault", color=RED, fontsize=13, fontweight="bold", va="center")
ax.text(xF+0.42, yL-0.70, r"$V_f$", color=RED, fontsize=16, va="center")

# projector lines down to the dimension level
for x, y0 in [(xA, yL), (xB, yL), (xF, yL-0.7)]:
    ax.plot([x, x], [ydim, y0], color="0.6", lw=0.9, ls=(0, (3, 3)), zorder=1)

# dimensions
def dim(x1, x2, yy, label, col):
    ax.annotate("", (x2, yy), (x1, yy), arrowprops=dict(arrowstyle="<->", color=col, lw=1.5))
    ax.text((x1+x2)/2, yy+0.16, label, ha="center", va="bottom", fontsize=15, color=col)
dim(xA, xF, ydim, r"$d$", BLUE)
dim(xF, xB, ydim, r"$L-d$", BLUE)
dim(xA, xB, ydim-0.85, r"total line length  $L$", "#555")

# equations
ax.text(0.5, 2.05, "Two-ended fault location", fontsize=13.5, fontweight="bold")
ax.text(0.8, 1.42, r"from PMU A:   $V_f = V_1 - d\,Z\,I_1$", fontsize=15)
ax.text(6.5, 1.42, r"from PMU B:   $V_f = V_2 - (L-d)\,Z\,I_2$", fontsize=15)
ax.text(0.8, 0.72, r"set the two equal and solve for the fault distance  $d$", fontsize=12, color="0.35", style="italic")

fig.tight_layout()
fig.savefig(os.path.join(OUT, "pmu_formula.pdf"), bbox_inches="tight", facecolor="white")
fig.savefig(os.path.join(OUT, "pmu_formula.png"), dpi=300, bbox_inches="tight", facecolor="white")
print("saved pmu_formula.pdf / .png")
