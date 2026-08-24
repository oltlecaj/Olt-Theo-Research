"""
plot_symmetrical_components.py
==============================
Phasor picture of symmetrical components (Fortescue): an unbalanced 3-phase
set = positive + negative + zero sequence. General symbol X (= V or I).
Outputs Feeder_Map/symmetrical_components.{pdf,png} (white bg, for a paper).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = r"C:\EPRI_Ckt7_DER_Project\Feeder_Map"
os.makedirs(OUT, exist_ok=True)

CA, CB, CC = "#d32f2f", "#2e7d32", "#1565c0"      # phase a, b, c colours

fig, ax = plt.subplots(figsize=(15, 5.8))
fig.patch.set_facecolor("white"); ax.set_facecolor("white")
ax.set_xlim(-1.4, 13.2); ax.set_ylim(-2.1, 2.9); ax.axis("off"); ax.set_aspect("equal")

def arrow(ox, oy, mag, ang, color, lab, dx=0.0):
    tx = ox + dx + mag*np.cos(np.radians(ang)); ty = oy + mag*np.sin(np.radians(ang))
    ax.annotate("", (tx, ty), (ox+dx, oy),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2.6, shrinkA=0, shrinkB=0), zorder=3)
    ax.text(tx + 0.10*np.cos(np.radians(ang)), ty + 0.12*np.sin(np.radians(ang)) + (0.06 if abs(ang-90)<1 else 0),
            lab, color=color, fontsize=12, ha="center", va="center", fontweight="bold", zorder=4)

def origin_dot(ox, oy):
    ax.plot(ox, oy, "o", ms=4, mfc="k", mec="k", zorder=2)

O = [0.0, 4.0, 7.7, 11.1]; oy = 0.6
titles = ["Unbalanced set", "Positive sequence", "Negative sequence", "Zero sequence"]
subs   = [r"$X_a,\ X_b,\ X_c$", r"balanced, a$\rightarrow$b$\rightarrow$c",
          r"balanced, a$\rightarrow$c$\rightarrow$b", r"all equal & in phase"]

# 1. unbalanced (arbitrary unequal)
origin_dot(O[0], oy)
for mag, ang, col, lab in [(1.15, 82, CA, "$X_a$"), (0.68, -150, CB, "$X_b$"), (0.9, -18, CC, "$X_c$")]:
    arrow(O[0], oy, mag, ang, col, lab)

# 2. positive sequence (equal, 120 apart, a-b-c)
origin_dot(O[1], oy)
for ang, col, lab in [(90, CA, "$X_a$"), (-30, CB, "$X_b$"), (210, CC, "$X_c$")]:
    arrow(O[1], oy, 0.9, ang, col, lab)

# 3. negative sequence (equal, 120 apart, a-c-b : b & c swapped)
origin_dot(O[2], oy)
for ang, col, lab in [(90, CA, "$X_a$"), (210, CB, "$X_b$"), (-30, CC, "$X_c$")]:
    arrow(O[2], oy, 0.62, ang, col, lab)

# 4. zero sequence (all in phase; offset slightly so all three show)
origin_dot(O[3], oy)
for k, (col, lab) in enumerate([(CA, "$X_a$"), (CB, "$X_b$"), (CC, "$X_c$")]):
    arrow(O[3], oy, 0.75, 90, col, lab, dx=(k-1)*0.16)

# operators between groups
for xop, sym in [(2.0, "="), (5.85, "+"), (9.4, "+")]:
    ax.text(xop, oy+0.35, sym, fontsize=30, ha="center", va="center", color="0.2")

# titles + subtitles
for i, (o, t, s) in enumerate(zip(O, titles, subs)):
    ax.text(o, 2.35, t, fontsize=13, fontweight="bold", ha="center", color="0.15")
    ax.text(o, -1.35, s, fontsize=10.5, ha="center", color="0.4", style="italic")

# footer: general term note only
ax.text(6.0, -1.75, r"$X$ = any phase quantity — use for voltage $V$ or current $I$",
        fontsize=12.5, ha="center", fontweight="bold")

ax.legend(handles=[Line2D([], [], color=CA, lw=3, label="phase a"),
                   Line2D([], [], color=CB, lw=3, label="phase b"),
                   Line2D([], [], color=CC, lw=3, label="phase c")],
          loc="upper center", ncol=3, fontsize=11, frameon=False, bbox_to_anchor=(0.5, 1.02))
ax.set_title("Symmetrical Components", fontsize=16, fontweight="bold", pad=24)

fig.tight_layout()
fig.savefig(os.path.join(OUT, "symmetrical_components.png"), dpi=300, bbox_inches="tight", facecolor="white")
print("saved symmetrical_components.png")
