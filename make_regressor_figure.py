"""
make_regressor_figure.py
========================
Distance-regressor performance figure, 8 PMU / 3 DG / 50% dropout.

  (a) learned regressor : predicted vs true distance, coloured by fault impedance
  (b) analytic two-ended formula : same axes, same events
  (c) error CDF for both, with median / MAE marked

Out-of-fold predictions, same model and folds used for the reported numbers.
Writes vector PDF + 600 dpi PNG.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

R = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
SRC = os.path.join(R, "Final data set", "8PMU", "3DG", "050pct", "results.csv")
OUT = r"C:\EPRI_Ckt7_DER_Project\Figures"
META = {"fault_id", "fault_type", "fault_line", "fault_frac", "zone", "impedance_type",
        "r_ground", "r_phase", "load_L1", "cap_CP_NR_613", "cap_CP_85W_900",
        "chain_attach_km", "fault_on_chain", "converged", "true_dist_km",
        "lateral_run_km", "true_path_km", "zone_equal", "sm_fired"}
SENT, SEEDS, NF = -999.0, (0, 1), 5
IMPC = {"bolted": "#1b4b8f", "arc": "#1f7a3f",
        "dry_grass": "#e08a1e", "wet_grass": "#b3202c"}
IMPL = {"bolted": "Bolted (0 Ω)", "arc": "Arc (2 Ω)",
        "dry_grass": "Dry grass (144 Ω)", "wet_grass": "Wet grass (288 Ω)"}
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.9,
})

d = pd.read_csv(SRC, low_memory=False)
y = pd.to_numeric(d["true_dist_km"], errors="coerce").to_numpy(float)
cols = [c for c in d.columns if c not in META and not c.startswith("smz_")]
X = np.nan_to_num(d[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float),
                  nan=SENT, posinf=SENT, neginf=SENT)

# ---- out-of-fold learned prediction ----
k = ~np.isnan(y)
pred = np.full(len(y), np.nan)
acc = np.zeros(k.sum())
for sd in SEEDS:
    p = np.full(k.sum(), np.nan)
    for tr, te in KFold(NF, shuffle=True, random_state=sd).split(X[k]):
        p[te] = RandomForestRegressor(n_estimators=200, random_state=sd, n_jobs=-1,
                                      max_features=0.3,
                                      min_samples_leaf=2).fit(X[k][tr], y[k][tr]).predict(X[k][te])
    acc += p
pred[k] = acc/len(SEEDS)

# ---- analytic two-ended estimate ----
dc = [c for c in d.columns if c.startswith("d_") and c.endswith("_km")]
est = d[dc].apply(pd.to_numeric, errors="coerce").to_numpy(float)
with np.errstate(invalid="ignore"):
    anal = np.nanmean(est, axis=1)

imp = d["impedance_type"].astype(str).to_numpy()
e_ml = np.abs(pred - y)*1000
e_an = np.abs(anal - y)*1000
print(f"ML   MAE {np.nanmean(e_ml):6.1f} m   median {np.nanmedian(e_ml):6.1f} m")
print(f"ANA  MAE {np.nanmean(e_an):6.1f} m   median {np.nanmedian(e_an):6.1f} m")

# ------------------------------------------------------------------ plot ---
fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.75))
LIM = float(np.nanmax(y))*1.04


def scatter(ax, est_, title, colr):
    m = (~np.isnan(y)) & (~np.isnan(est_))
    ax.plot([0, LIM], [0, LIM], color="#999999", lw=1.1, ls="--", zorder=1)
    for ip in ["bolted", "arc", "dry_grass", "wet_grass"]:
        s = m & (imp == ip)
        ax.scatter(y[s], est_[s], s=7, c=IMPC[ip], alpha=0.55,
                   edgecolors="none", zorder=2)
    err = np.abs(est_[m]-y[m])*1000
    ax.set_xlim(0, LIM); ax.set_ylim(0, LIM); ax.set_aspect("equal")
    ax.set_xlabel("true distance to fault  (km)", fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold", color=colr, pad=6)
    ax.text(0.035, 0.965, f"MAE  {err.mean():.0f} m\nmedian  {np.median(err):.0f} m",
            transform=ax.transAxes, va="top", ha="left", fontsize=9.2,
            bbox=dict(boxstyle="round,pad=0.36", fc="white", ec=colr, lw=1.1, alpha=0.94))
    ax.tick_params(labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


scatter(axes[0], pred, "(a) Learned regressor", "#1b4b8f")
axes[0].set_ylabel("predicted distance  (km)", fontsize=9)
scatter(axes[1], anal, "(b) Analytic two-ended formula", "#b3202c")

# ---- (c) error CDF ----
ax = axes[2]
for e, c, lab in [(e_ml, "#1b4b8f", "Learned regressor"),
                  (e_an, "#b3202c", "Analytic formula")]:
    v = np.sort(e[~np.isnan(e)])
    ax.plot(v, np.arange(1, len(v)+1)/len(v)*100, color=c, lw=2.2, zorder=3)
    ax.axvline(np.median(v), color=c, lw=1.0, ls=":", zorder=2)
ax.set_xscale("log")
ax.set_xlim(3, 3000); ax.set_ylim(0, 100)
ax.set_xlabel("absolute error  (m, log scale)", fontsize=9)
ax.set_ylabel("% of faults within error", fontsize=9)
ax.set_title("(c) Error distribution", fontsize=10, fontweight="bold",
             color="#333333", pad=6)
ax.grid(alpha=0.25, lw=0.6)
ax.tick_params(labelsize=8)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(handles=[Line2D([], [], color="#1b4b8f", lw=2.2, label="Learned regressor"),
                   Line2D([], [], color="#b3202c", lw=2.2, label="Analytic formula")],
          loc="lower right", fontsize=8.4, framealpha=0.95)

fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc=IMPC[i], mec="none",
                           ms=6.5, label=IMPL[i])
                    for i in ["bolted", "arc", "dry_grass", "wet_grass"]],
           loc="lower center", ncol=4, fontsize=9, frameon=False,
           bbox_to_anchor=(0.5, -0.035))

fig.tight_layout(rect=[0, 0.055, 1, 1])
fig.savefig(os.path.join(OUT, "fig_distance_regressor.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig_distance_regressor.png"), dpi=600,
            bbox_inches="tight", facecolor="white")
print("wrote fig_distance_regressor.{pdf,png}")
