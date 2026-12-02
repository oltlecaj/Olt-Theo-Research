"""
make_figures.py — paper and poster figures.

Six core figures, two supporting, and a three-figure poster subset.
Outputs PNG (300 dpi) and PDF (vector) into ml_training/figures/.

  usage: python ml_training/make_figures.py
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
OUT = HERE.parent / "figures"          # repo root — paper deliverables
OUT.mkdir(exist_ok=True)

# Wong colourblind-safe palette
BLUE, ORANGE, GREEN, VERM = "#0072B2", "#E69F00", "#009E73", "#D55E00"
PURPLE, SKY, GREY = "#CC79A7", "#56B4E9", "#666666"

PMU = [1, 2, 3, 4, 6, 8]
BASELINE = 0.0905
LATERAL_MEAN, LATERAL_MED = 199.7, 85.3

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.titleweight": "bold", "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"  {name}.png / .pdf")


def band(ax, df, model, colour, label, marker="o"):
    """Line at 3DG with a shaded band spanning all DG levels."""
    g = df[df.model == model]
    at3 = g[g.dg == 3].set_index("n_pmu").acc
    lo = g.groupby("n_pmu").acc.min()
    hi = g.groupby("n_pmu").acc.max()
    ax.fill_between(lo.index, lo, hi, color=colour, alpha=0.15, lw=0)
    ax.plot(at3.index, at3.values, marker + "-", color=colour, lw=2,
            ms=6, label=label)


# ---------------------------------------------------------------- 1
def fig1(res):
    z = res[res.task == "zone"]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    band(ax, z, "RF", BLUE, "Random Forest")
    band(ax, z, "SVM", ORANGE, "SVM (RBF)", marker="s")
    ax.axhline(BASELINE, color=VERM, ls="--", lw=1.4)
    ax.text(8, BASELINE + 0.014, f"majority baseline {BASELINE:.1%}",
            ha="right", va="bottom", color=VERM, fontsize=8.5)
    ax.set_xscale("log", base=2); ax.set_xticks(PMU)
    ax.set_xticklabels(PMU); ax.minorticks_off()
    ax.set_xlabel("micro-PMU budget"); ax.set_ylabel("zone accuracy (16 classes)")
    ax.set_ylim(0.04, 0.76); ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Zone localization accuracy vs sensor budget", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(0.015, 0.90))
    ax.text(0.015, 0.985, "line = 3 DG;  band = range across 0–3 DG",
            transform=ax.transAxes, va="top", fontsize=8, color=GREY)
    ax.annotate("", xy=(8, 0.700), xytext=(8, 0.597),
                arrowprops=dict(arrowstyle="<->", color="#444", lw=1.1))
    ax.text(7.55, 0.648, "RF +7.1 pts", ha="right", va="center",
            fontsize=7.8, color="#444", fontweight="bold")
    save(fig, "fig1_sensor_budget")


# ---------------------------------------------------------------- 2
def fig2(pz):
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    norm = plt.Normalize(pz.support.min(), pz.support.max())
    cols = plt.cm.Blues(0.38 + 0.5 * norm(pz.support.values))
    bars = ax.bar(pz.zone, pz.f1, color=cols, edgecolor="white", lw=0.8,
                  width=0.74, zorder=3)

    # sample count inside each bar, rotated — never collides with a neighbour
    for b, n in zip(bars, pz.support):
        ax.text(b.get_x() + b.get_width() / 2, 0.035, f"n={n}",
                ha="center", va="bottom", fontsize=7.4, rotation=90,
                color="white", fontweight="bold", zorder=4)
    # F1 value above each bar
    for b, f in zip(bars, pz.f1):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015,
                f"{f:.2f}", ha="center", fontsize=7.2, color="#333", zorder=4)

    mac = pz.f1.mean()
    ax.axhline(mac, color=GREY, ls=":", lw=1.3, zorder=2)
    ax.text(8.5, mac + 0.035, f"macro-F1  {mac:.3f}", fontsize=7.8,
            color=GREY, ha="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none",
                      alpha=0.85))

    # callouts placed in clear space above the bars
    for z, lbl, col, dy in (
            (4, "smallest class (n=54)\nyet 2nd-highest F1", GREEN, 0.20),
            (14, "weakest zone — but n=106,\nabove the median count", VERM, 0.52)):
        r = pz[pz.zone == z].iloc[0]
        ax.annotate(lbl, xy=(z, r.f1 + 0.05), xytext=(z, r.f1 + dy),
                    ha="center", fontsize=7.6, color=col, fontweight="bold",
                    zorder=5,
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.3,
                                    shrinkA=2, shrinkB=2))
    ax.set_xticks(pz.zone); ax.set_xlim(0.4, 16.6)
    ax.set_xlabel("zone"); ax.set_ylabel("F1")
    ax.set_ylim(0, 1.22)
    ax.set_title("Per-zone F1 with sample counts — 8 μPMU, 3 DG", loc="left")
    ax.text(0.0, -0.185, "No zone has F1 = 0.00 or zero recall. Performance "
            "tracks feeder geometry, not sample count.",
            transform=ax.transAxes, fontsize=8, color=GREY)
    save(fig, "fig2_perzone_f1")


# ---------------------------------------------------------------- 3
def fig3(cm):
    lab = list(cm.columns.astype(int))
    m = cm.values.astype(float)
    rn = m / m.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    im = ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(lab)):
        for j in range(len(lab)):
            if rn[i, j] >= 0.04:
                ax.text(j, i, f"{rn[i,j]*100:.0f}", ha="center", va="center",
                        fontsize=6.4,
                        color="white" if rn[i, j] > 0.55 else "#222")
    n = len(lab)
    for off, c in ((1.5, VERM), (2.5, ORANGE)):
        ax.plot([-0.5, n - 0.5 - off], [-0.5 + off, n - 0.5],
                color=c, lw=1.1, ls="--", alpha=0.85)
        ax.plot([-0.5 + off, n - 0.5], [-0.5, n - 0.5 - off],
                color=c, lw=1.1, ls="--", alpha=0.85)
    ax.set_xticks(range(n)); ax.set_xticklabels(lab, fontsize=7.5)
    ax.set_yticks(range(n)); ax.set_yticklabels(lab, fontsize=7.5)
    ax.set_xlabel("predicted zone"); ax.set_ylabel("true zone")
    ax.set_title("Confusion matrix, 8 μPMU — row-normalised %", loc="left")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.78, label="share of true class")
    ax.text(0.0, -0.155, "Dashed lines mark ±2 zones. 80.6 % of errors fall "
            "inside them — a resolution limit, not scattered failure.",
            transform=ax.transAxes, fontsize=8, color=GREY)
    save(fig, "fig3_confusion")


# ---------------------------------------------------------------- 4
def fig4(res):
    d = res[res.task == "distance"]
    best = d.loc[d.groupby(["n_pmu", "dg"]).mae.idxmin()]
    b = best.groupby("n_pmu").agg(mae=("mae", "mean"), med=("median", "mean"),
                                  p90=("p90", "mean"),
                                  tgt=("mean_target_m", "mean"))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.2),
                                  gridspec_kw={"width_ratios": [1.35, 1]})
    x = b.index
    ax.plot(x, b.p90, "^-", color=VERM, lw=2, ms=6, label="p90 error")
    ax.plot(x, b.mae, "o-", color=BLUE, lw=2, ms=6, label="MAE")
    ax.plot(x, b.med, "s-", color=GREEN, lw=2, ms=6, label="median error")
    ax.axhline(LATERAL_MEAN, color=PURPLE, ls="--", lw=1.5)
    ax.text(2.05, LATERAL_MEAN + 16, "mean unmonitored lateral run 199.7 m\n"
            "— identical at every budget", ha="left", fontsize=7.6,
            color=PURPLE)
    ax.set_xscale("log", base=2); ax.set_xticks(x); ax.set_xticklabels(x)
    ax.minorticks_off()
    ax.set_xlabel("micro-PMU budget"); ax.set_ylabel("error (m)")
    ax.set_title("Distance error decomposition", loc="left")
    ax.legend(loc="upper right")
    ax.annotate("median is flat —\nthe tail is what moves",
                xy=(5, b.med.loc[6]), xytext=(4.2, 250),
                fontsize=8, color=GREY, style="italic", ha="center",
                arrowprops=dict(arrowstyle="->", color=GREY, lw=1))

    ax2.plot(x, b.mae / b.tgt * 100, "o-", color=BLUE, lw=2, ms=6, label="MAE")
    ax2.plot(x, b.med / b.tgt * 100, "s-", color=GREEN, lw=2, ms=6,
             label="median")
    ax2.plot(x, b.p90 / b.tgt * 100, "^-", color=VERM, lw=2, ms=6, label="p90")
    a3 = ax2.twinx(); a3.plot(x, b.tgt, ":", color=GREY, lw=1.8)
    a3.set_ylabel("mean target distance (m)", color=GREY)
    a3.tick_params(colors=GREY); a3.grid(False)
    a3.text(3.1, b.tgt.iloc[1] + 60, "target shrinks 69 %", fontsize=7.6,
            color=GREY)
    ax2.set_xscale("log", base=2); ax2.set_xticks(x); ax2.set_xticklabels(x)
    ax2.minorticks_off()
    ax2.set_xlabel("micro-PMU budget")
    ax2.set_ylabel("error as % of true distance")
    ax2.set_title("The same errors, relative", loc="left")
    ax2.legend(loc="center right", fontsize=8.5)
    fig.text(0.005, -0.03, "Absolute error falls at every metric; relative "
             "error rises at every metric, because a fixed off-corridor "
             "ambiguity occupies a growing share of a shrinking target.",
             fontsize=8, color=GREY)
    save(fig, "fig4_distance_decomposition")


# ---------------------------------------------------------------- 5
def fig5(c6, c10):
    g = c6[c6.alpha == 0.10].groupby("n_pmu").agg(
        size=("avg_set", "mean"), covg=("coverage", "mean"),
        single=("singleton", "mean"))
    sv = c10[(c10.alpha == 0.10) & (c10.model == "SVM")].groupby("n_pmu").avg_set.mean()
    rf = c10[(c10.alpha == 0.10) & (c10.model == "RF")].groupby("n_pmu").avg_set.mean()

    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    ax.plot(g.index, g["size"], "o-", color=BLUE, lw=2, ms=6,
            label="Random Forest")
    ax.plot(sv.index, sv.values, "s--", color=ORANGE, lw=2, ms=6,
            label="SVM (RBF)")
    ax.axhline(3, color=GREY, ls=":", lw=1.3)
    ax.text(5.4, 3.10, "top-3 shortlist — fixed size, no guarantee",
            fontsize=8, color=GREY, ha="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none",
                      alpha=0.9))
    for n, r in g.iterrows():
        ax.annotate(f"{r['covg']:.0%}", xy=(n, r["size"]), xytext=(0, -14),
                    textcoords="offset points", ha="center", fontsize=7.4,
                    color=BLUE)
    for n in sv.index:
        ax.annotate(f"{sv[n]:.1f}", xy=(n, sv[n]), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=7.4,
                    color=ORANGE)
    ax.set_xscale("log", base=2); ax.set_xticks(PMU); ax.set_xticklabels(PMU)
    ax.minorticks_off(); ax.set_ylim(0, 6.4)
    ax.set_xlabel("micro-PMU budget")
    ax.set_ylabel("average conformal set size (of 16 zones)")
    ax.set_title("Guaranteed candidate-set size at 90 % coverage", loc="left")
    ax.legend(loc="upper right")
    ax.text(0.005, -0.185, "Blue annotations are achieved coverage. Both models "
            "meet the guarantee; RF needs 2.4× fewer zones to do it.",
            transform=ax.transAxes, fontsize=8, color=GREY)
    save(fig, "fig5_conformal_setsize")


# ---------------------------------------------------------------- 6
def fig6(con):
    s = con[(con.task == "zone") & (con.cut == "SLG_x_impedance")]
    piv = s.pivot_table(index="n_pmu", columns="level", values="value")
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    style = [("bolted", "bolted, 0.5 Ω", GREEN, "o-"),
             ("wet_grass", "wet grass, 144 Ω", ORANGE, "s-"),
             ("dry_grass", "dry grass, 288 Ω", VERM, "^-")]
    for key, lbl, col, mk in style:
        ax.plot(piv.index, piv[key], mk, color=col, lw=2, ms=6, label=lbl)
    ax.axhline(BASELINE, color=GREY, ls="--", lw=1.2)
    ax.text(1, BASELINE + 0.016, f"majority baseline {BASELINE:.1%}",
            ha="left", va="bottom", fontsize=8, color=GREY)
    lo, hi = piv["dry_grass"], piv["bolted"]
    ax.fill_between(piv.index, lo, hi, color=GREY, alpha=0.07, lw=0)
    ax.annotate("", xy=(8, hi[8]), xytext=(8, lo[8]),
                arrowprops=dict(arrowstyle="<->", color="#444", lw=1.2))
    ax.text(7.4, (hi[8] + lo[8]) / 2, f"{hi[8]-lo[8]:.2f}\nfrom impedance\nalone",
            ha="right", va="center", fontsize=7.8, color="#444",
            fontweight="bold")
    ax.set_xscale("log", base=2); ax.set_xticks(PMU); ax.set_xticklabels(PMU)
    ax.minorticks_off(); ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("micro-PMU budget"); ax.set_ylabel("zone accuracy")
    ax.set_title("Single-line-to-ground faults by fault impedance", loc="left")
    ax.legend(loc="lower right")
    ax.text(0.005, -0.185, "Fault type held constant. Bolted faults saturate "
            "early; dry-grass faults rise 3.1× and never catch up.",
            transform=ax.transAxes, fontsize=8, color=GREY)
    save(fig, "fig6_slg_impedance")


# ---------------------------------------------------------------- 7
def fig7(ms):
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    cmap = plt.cm.viridis(np.linspace(0.08, 0.85, len(PMU)))
    for c, n in zip(cmap, PMU):
        g = ms[ms.n_pmu == n].sort_values("dg")
        ax.errorbar(g.dg, g["mean"], yerr=2 * g.seed_std, marker="o", lw=1.9,
                    ms=5, capsize=3, color=c, label=f"{n} μPMU")
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel("DER penetration (number of 1.6 MW synchronous units)")
    ax.set_ylabel("zone accuracy")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Zone accuracy rises with DER penetration at every budget",
                 loc="left")
    ax.legend(ncol=2, fontsize=8.5, loc="lower right")
    ax.text(0.005, -0.185, "Error bars are ±2 seed std over 10 seeds. The trend "
            "exceeds that threshold at 6 of 6 budgets.",
            transform=ax.transAxes, fontsize=8, color=GREY)
    save(fig, "fig7_der_trend")


# ---------------------------------------------------------------- 8
def fig8(rb, rc):
    zb = rb[(rb.task == "zone") & (rb.model == "RF")].groupby("n_pmu").acc.mean()
    zc = rc[(rc.task == "zone") & (rc.model == "RF")].groupby("n_pmu").acc.mean()
    thr = 2 * rb[(rb.task == "zone") & (rb.model == "RF")].groupby("n_pmu").fold_std.mean()
    gap = zc - zb
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    cols = [GREEN if g > 0 else VERM for g in gap]
    ax.bar(range(len(PMU)), gap.values, color=cols, alpha=0.85,
           edgecolor="white", lw=0.8, width=0.6)
    ax.plot(range(len(PMU)), thr.values, "k--", lw=1.3,
            label="significance threshold (2 × fold std)")
    ax.plot(range(len(PMU)), -thr.values, "k--", lw=1.3)
    ax.axhline(0, color="#333", lw=1)
    for i, g in enumerate(gap.values):
        ax.text(i, g + (0.003 if g > 0 else -0.006), f"{g:+.3f}",
                ha="center", fontsize=7.8,
                va="bottom" if g > 0 else "top")
    ax.set_xticks(range(len(PMU))); ax.set_xticklabels(PMU)
    ax.set_xlabel("micro-PMU budget")
    ax.set_ylabel("zone accuracy, 31 features − 12 features")
    ax.set_title("Feature ablation: extra channels help only when sensors are scarce",
                 loc="left", fontsize=10.5)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.text(0.005, -0.185, "Positive = the full 31-channel set is better. It "
            "clears the threshold only at 1 μPMU, and is worse at 6 and 8.",
            transform=ax.transAxes, fontsize=8, color=GREY)
    save(fig, "fig8_feature_ablation")



# ---------------------------------------------------------------- 9
def fig9(res, c6):
    """How you ask the question changes the answer — the three reporting tiers."""
    z = res[(res.task == "zone") & (res.model == "RF")]
    t1 = z.groupby("n_pmu").acc.mean()
    t3 = z.groupby("n_pmu").top3.mean()
    conf = c6[c6.alpha == 0.10].groupby("n_pmu").agg(
        covg=("coverage", "mean"), size=("avg_set", "mean"),
        single=("singleton", "mean"))

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.3),
                                  gridspec_kw={"width_ratios": [1.15, 1]})
    x = t1.index
    ax.plot(x, conf.covg, "D-", color=GREEN, lw=2, ms=5.5,
            label="conformal set (guaranteed)")
    ax.plot(x, t3, "s-", color=ORANGE, lw=2, ms=6, label="top-3 shortlist")
    ax.plot(x, t1, "o-", color=BLUE, lw=2.4, ms=6.5, label="top-1 (exact zone)")
    ax.axhline(BASELINE, color=VERM, ls="--", lw=1.3)
    ax.text(1, BASELINE + 0.015, f"majority baseline {BASELINE:.1%}",
            ha="left", va="bottom", color=VERM, fontsize=8)
    for xx, yy, c in ((8, t1[8], BLUE), (8, t3[8], ORANGE),
                      (8, conf.covg[8], GREEN)):
        ax.annotate(f"{yy:.0%}", xy=(xx, yy), xytext=(6, 0),
                    textcoords="offset points", fontsize=8.5,
                    color=c, fontweight="bold", va="center")
    ax.set_xscale("log", base=2); ax.set_xticks(PMU); ax.set_xticklabels(PMU)
    ax.minorticks_off(); ax.set_xlim(0.9, 9.6); ax.set_ylim(0.04, 1.02)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("micro-PMU budget")
    ax.set_ylabel("share of faults containing the true zone")
    ax.set_title("Three ways to report the same model", loc="left")
    ax.legend(loc="lower right", fontsize=8.8)

    ax2.bar(range(len(x)), conf["size"], color=GREEN, alpha=0.8, width=0.55,
            edgecolor="white", label="conformal (adaptive)")
    ax2.axhline(3, color=ORANGE, ls="--", lw=1.6)
    ax2.text(5.45, 3.12, "top-3 always returns 3 zones", fontsize=8,
             color=ORANGE, ha="right")
    ax2.axhline(1, color=BLUE, ls="--", lw=1.6)
    ax2.text(5.45, 1.10, "top-1 always returns 1 zone", fontsize=8,
             color=BLUE, ha="right")
    for i, (n, r) in enumerate(conf.iterrows()):
        ax2.text(i, r["size"] + 0.12, f"{r['size']:.2f}", ha="center",
                 fontsize=8, color="#222", fontweight="bold")
        ax2.text(i, 0.16, f"{r.single:.0%}\nsingle", ha="center", fontsize=7,
                 color="white", fontweight="bold")
    ax2.set_xticks(range(len(x))); ax2.set_xticklabels(x)
    ax2.set_ylim(0, 6.0)
    ax2.set_xlabel("micro-PMU budget")
    ax2.set_ylabel("zones returned (of 16)")
    ax2.set_title("How many zones you have to search", loc="left")
    fig.text(0.005, -0.04, "Exact single-zone identification is information-limited "
             "at ~70 %. A conformal set reaches 90 % coverage while returning 1.81 "
             "zones at 8 μPMU — fewer than a top-3 shortlist, and with a guarantee.",
             fontsize=8, color=GREY)
    save(fig, "fig9_reporting_tiers")



# ---------------------------------------------------------------- 10
def fig10(bl):
    core = bl[bl.method.isin(["analytic", "learned", "mean"])]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.3))

    piv = core.pivot_table(index="n_pmu", columns="method", values="mae")
    x = piv.index
    ax.plot(x, piv["mean"], ":", color=GREY, lw=1.8, marker="v", ms=5,
            label="predict the mean (floor)")
    ax.plot(x, piv["analytic"], "s-", color=ORANGE, lw=2, ms=6,
            label="classical two-ended impedance")
    ax.plot(x, piv["learned"], "o-", color=BLUE, lw=2.4, ms=6.5,
            label="learned (HGB)")
    for n in x:
        ax.annotate(f"{piv['analytic'][n]/piv['learned'][n]:.1f}×",
                    xy=(n, (piv["analytic"][n] + piv["learned"][n]) / 2),
                    fontsize=7.6, color="#444", ha="center", fontweight="bold")
    ax.set_xscale("log", base=2); ax.set_xticks(x); ax.set_xticklabels(x)
    ax.minorticks_off()
    ax.set_xlabel("micro-PMU budget"); ax.set_ylabel("distance MAE (m)")
    ax.set_title("Learned vs classical, identical events", loc="left")
    ax.legend(loc="upper right", fontsize=8.5)

    for meth, col, mk, lbl in (("analytic", ORANGE, "s-", "classical"),
                               ("learned", BLUE, "o-", "learned")):
        by = core[core.method == meth].groupby("dg").mae.mean()
        ax2.plot(by.index, by.values, mk, color=col, lw=2.2, ms=6.5, label=lbl)
        ax2.annotate(f"{(by[3]/by[0]-1)*100:+.0f}%", xy=(3, by[3]),
                     xytext=(8, 0), textcoords="offset points",
                     color=col, fontweight="bold", fontsize=9, va="center")
    ax2.set_xticks([0, 1, 2, 3]); ax2.set_xlim(-0.25, 3.6)
    ax2.set_xlabel("DER penetration (units)")
    ax2.set_ylabel("distance MAE (m)")
    ax2.set_title("DER breaks the classical method", loc="left")
    ax2.legend(loc="center left", fontsize=9)
    fig.text(0.005, -0.04, "Two-ended impedance assumes a known source at both ends; "
             "DER infeed injects current between them and corrupts the apparent "
             "impedance. The learned estimator uses that same current as signal.",
             fontsize=8, color=GREY)
    save(fig, "fig10_baseline_comparison")


def main():
    rb = pd.read_csv(HERE / "e1_results_b.csv")
    rc = pd.read_csv(HERE / "e1_results_c.csv")
    con = pd.read_csv(HERE / "e1_conditional_b.csv")
    pz = pd.read_csv(HERE / "e8_perzone_8pmu_3dg.csv")
    cm = pd.read_csv(HERE / "e8_confusion_8pmu_3dg.csv", index_col=0)
    ms = pd.read_csv(HERE / "e9_multiseed_der.csv")
    bl = pd.read_csv(HERE / "e11_baseline.csv")
    c6 = pd.read_csv(HERE / "e6_conformal.csv")
    c10 = pd.read_csv(HERE / "e10_conformal_ext.csv")

    print("core figures:")
    fig1(rb); fig2(pz); fig3(cm); fig4(rb); fig5(c6, c10); fig6(con)
    print("supporting figures:")
    fig7(ms); fig8(rb, rc); fig9(rb, c6); fig10(bl)
    print(f"\n-> {OUT}")
    print("poster subset: fig1_sensor_budget, fig6_slg_impedance, fig2_perzone_f1")


if __name__ == "__main__":
    main()
