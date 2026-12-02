"""
Distance-error CDF for the paper: learned (HGB) vs classical two-ended impedance,
4 / 6 / 8 PMU at the headline DG level, identical events.

Reads  e12_oof_distance.csv  (seed-42 per-event OOF predictions from E12)
Writes ../paper/fig_distance_cdf.{pdf,png}

PMU count is ordinal, so it uses one sequential hue (light -> dark); method is
encoded by line style, so the figure survives grayscale printing.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "paper" / "fig_distance_cdf"
DG = 3
PMUS = [4, 6, 8]
SHADE = {4: "#6da7ec", 6: "#2a78d6", 8: "#104281"}   # blue ramp 300 / 450 / 650
INK, MUTED = "#0b0b0b", "#52514e"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

df = pd.read_csv(HERE / "e12_oof_distance.csv")
df = df[df["dg"] == DG]

fig, ax = plt.subplots(figsize=(3.5, 2.4))          # IEEE single column
for n in PMUS:
    d = df[df["n_pmu"] == n]
    for col, ls in (("learned_km", "-"), ("analytic_km", "--")):
        e = np.sort(np.abs(d[col] - d["y_km"]).dropna().to_numpy() * 1000.0)
        ax.step(e, np.arange(1, len(e) + 1) / len(e), where="post",
                color=SHADE[n], ls=ls, lw=1.4)
    med = np.median(np.abs(d["learned_km"] - d["y_km"]) * 1000.0)
    print(f"{n} PMU, {DG} DG: n={len(d)}  learned median {med:.0f} m")

ax.set_xscale("log")
ax.set_xlim(1, 5000)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax.set_ylim(0, 1)
ax.set_xlabel("Absolute distance error (m)")
ax.set_ylabel("Fraction of faults")
ax.grid(True, which="major", color="#e4e3df", lw=0.5)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

handles = [Line2D([], [], color=SHADE[n], lw=1.4, label=f"{n} PMU") for n in PMUS]
handles += [Line2D([], [], color=MUTED, lw=1.4, ls="-", label="Learned (HGB)"),
            Line2D([], [], color=MUTED, lw=1.4, ls="--", label="Two-ended impedance")]
ax.legend(handles=handles, loc="upper left", frameon=False, handlelength=2.2)

fig.tight_layout(pad=0.3)
fig.savefig(OUT.with_suffix(".pdf"))
fig.savefig(OUT.with_suffix(".png"), dpi=300)
print(f"-> {OUT}.pdf / .png")
