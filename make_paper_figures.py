"""
make_paper_figures.py
=====================
Regenerates two paper figures as vector PDF + 600 dpi PNG:

  fig_symmetrical_components  - positive / negative / zero sequence phasors
  fig_fault_distance          - two-ended distance estimate geometry (Eq. 3-5)

Sized for IEEE two-column format (3.5 in single column).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT = r"C:\EPRI_Ckt7_DER_Project\Figures"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.8,
})

CA, CB, CC = "#1b4b8f", "#b3202c", "#1f7a3f"     # phase A / B / C
INK, MUTED = "#111111", "#666666"


# --------------------------------------------------------------------------
# Figure 1 - symmetrical components
# --------------------------------------------------------------------------
def phasor(ax, ang_deg, color, label, r=1.0, lab_r=1.28, dx=0.0):
    a = np.radians(ang_deg)
    x, y = r*np.cos(a) + dx, r*np.sin(a)
    ax.add_patch(FancyArrowPatch((dx, 0), (x, y), arrowstyle="-|>",
                                 mutation_scale=9, lw=1.6, color=color,
                                 shrinkA=0, shrinkB=0, zorder=3))
    ax.text(lab_r*np.cos(a) + dx, lab_r*np.sin(a), label, color=color,
            ha="center", va="center", fontsize=8.5, zorder=4)


def panel(ax, title, sub):
    ax.set_xlim(-1.62, 1.62); ax.set_ylim(-1.16, 1.58)
    ax.set_aspect("equal"); ax.axis("off")
    ax.axhline(0, color="#dddddd", lw=0.6, zorder=0)
    ax.axvline(0, color="#dddddd", lw=0.6, zorder=0)
    ax.set_title(title, fontsize=8.5, pad=1)
    ax.text(0, -1.03, sub, ha="center", va="center",
            fontsize=7.2, color=MUTED, style="italic")


fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.95))

# positive: A-B-C, each lagging 120 deg
panel(axes[0], "(a) Positive sequence", "rotation A–B–C")
for ang, c, l in [(90, CA, "$V_{a1}$"), (-30, CB, "$V_{b1}$"), (210, CC, "$V_{c1}$")]:
    phasor(axes[0], ang, c, l)

# negative: A-C-B, reversed rotation
panel(axes[1], "(b) Negative sequence", "rotation A–C–B")
for ang, c, l in [(90, CA, "$V_{a2}$"), (-30, CC, "$V_{c2}$"), (210, CB, "$V_{b2}$")]:
    phasor(axes[1], ang, c, l)

# zero: all three in phase, drawn side by side so all are visible
panel(axes[2], "(c) Zero sequence", "no rotation, all in phase")
for dx, c, l in [(-0.62, CA, "$V_{a0}$"), (0.0, CB, "$V_{b0}$"), (0.62, CC, "$V_{c0}$")]:
    a = np.radians(90)
    axes[2].add_patch(FancyArrowPatch((dx, 0), (dx, 1.0), arrowstyle="-|>",
                                      mutation_scale=9, lw=1.6, color=c,
                                      shrinkA=0, shrinkB=0, zorder=3))
    axes[2].text(dx, 1.20, l, color=c, ha="center", va="center", fontsize=8.5)

fig.tight_layout(pad=0.4)
fig.savefig(os.path.join(OUT, "fig_symmetrical_components.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig_symmetrical_components.png"), dpi=600,
            bbox_inches="tight", facecolor="white")
plt.close(fig)
print("wrote fig_symmetrical_components.{pdf,png}")


# --------------------------------------------------------------------------
# Figure 2 - two-ended fault distance geometry
# --------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.0, 2.1))
ax.set_xlim(-0.35, 10.35); ax.set_ylim(-1.20, 2.55)
ax.axis("off")

XA, XB, XF, Y = 0.7, 9.3, 5.6, 0.55

# conductor
ax.plot([XA, XB], [Y, Y], color=INK, lw=2.4, zorder=1, solid_capstyle="butt")

# PMU terminals
for x, name in [(XA, "$PMU_A$"), (XB, "$PMU_B$")]:
    ax.add_patch(Rectangle((x-0.46, Y-0.40), 0.92, 0.80, facecolor="white",
                           edgecolor=INK, lw=1.4, zorder=4))
    ax.text(x, Y, "PMU", ha="center", va="center", fontsize=7.4, zorder=5)
    ax.text(x, Y+0.72, name, ha="center", va="bottom", fontsize=9.5, zorder=5)

# fault: zigzag to ground, centred under the tap point
zz_x = [XF, XF-0.20, XF+0.20, XF-0.20, XF+0.20, XF]
zz_y = [Y-0.08, Y-0.32, Y-0.56, Y-0.80, Y-1.04, Y-1.28]
ax.plot(zz_x, zz_y, color=CB, lw=1.9, zorder=4, solid_joinstyle="miter")
ax.plot([XF-0.46, XF+0.46], [Y-1.28, Y-1.28], color=INK, lw=1.8, zorder=4)
for i, w in enumerate([0.30, 0.17, 0.06]):
    ax.plot([XF-w, XF+w], [Y-1.28-0.10*(i+1)]*2, color=INK, lw=1.2, zorder=4)
ax.plot([XF], [Y], marker="o", ms=5.5, color=CB, zorder=5)
ax.text(XF+0.42, Y-0.62, "$V_f$", color=CB, fontsize=10, va="center", ha="left")

# fault currents, flowing from each terminal toward the fault
ax.add_patch(FancyArrowPatch((XA+0.75, Y+0.30), (XA+2.15, Y+0.30),
                             arrowstyle="-|>", mutation_scale=11, lw=1.5,
                             color=CA, shrinkA=0, shrinkB=0, zorder=3))
ax.text((XA+1.45), Y+0.46, "$I_1$", color=CA, fontsize=10, ha="center", va="bottom")
ax.add_patch(FancyArrowPatch((XB-0.75, Y+0.30), (XB-2.15, Y+0.30),
                             arrowstyle="-|>", mutation_scale=11, lw=1.5,
                             color=CA, shrinkA=0, shrinkB=0, zorder=3))
ax.text((XB-1.45), Y+0.46, "$I_2$", color=CA, fontsize=10, ha="center", va="bottom")

# terminal voltages
for x, lab in [(XA, "$V_1$"), (XB, "$V_2$")]:
    ax.add_patch(FancyArrowPatch((x, Y-0.44), (x, Y-1.10), arrowstyle="-|>",
                                 mutation_scale=9, lw=1.2, color=MUTED,
                                 shrinkA=0, shrinkB=0, zorder=3))
    ax.text(x-0.18, Y-0.78, lab, color=INK, fontsize=10, ha="right", va="center")
    ax.plot([x-0.38, x+0.38], [Y-1.16]*2, color=INK, lw=1.5, zorder=3)
    for i, w in enumerate([0.24, 0.13, 0.05]):
        ax.plot([x-w, x+w], [Y-1.16-0.10*(i+1)]*2, color=INK, lw=1.0, zorder=3)

# distance dimensions
def dim(x0, x1, y, label, color=INK):
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="<|-|>", lw=1.1, color=color,
                                shrinkA=0, shrinkB=0, mutation_scale=9))
    ax.text((x0+x1)/2, y+0.13, label, ha="center", va="bottom",
            fontsize=10, color=color)

for x in (XA, XF, XB):
    ax.plot([x, x], [Y+0.40, Y+1.98], color="#cccccc", lw=0.7, ls=(0, (3, 3)), zorder=0)
dim(XA, XF, Y+1.15, "$d$", CB)
dim(XF, XB, Y+1.15, "$L-d$")
dim(XA, XB, Y+1.80, "$L$", MUTED)

# impedance label: left half only, clear of the fault branch at XF
ax.text((XA+XF)/2 + 0.35, Y-0.26, "line impedance  $Z_L$  per unit length",
        ha="center", va="top", fontsize=8, color=MUTED, style="italic")

fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(OUT, "fig_fault_distance.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig_fault_distance.png"), dpi=600,
            bbox_inches="tight", facecolor="white")
plt.close(fig)
print("wrote fig_fault_distance.{pdf,png}")
print("->", OUT)
