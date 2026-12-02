"""
e13_placement_subsets.py — does PMU placement matter at a fixed 6 PMUs?

Preliminary placement-sensitivity test from data already on disk. The 8PMU
Final data set (PMU2,4,5,8,9,11,17,18) shares its noise realisation with the
6PMU set (identical per-PMU columns), so any 6-of-8 subset is an exact
like-for-like placement: same events, same noise, only the sensors differ.
PMU2 (substation) and PMU11 (trunk end) are anchored -> C(6,4) = 15 subsets,
one of which is the E12 6PMU baseline (2,4,5,8,11,18).

Protocol mirrors E12: feature set (b), frozen E0 parameters, 5-fold OOF,
seeds 42..51, PCT 50.
  zone      RF  acc, macro-F1
  distance  HGB MAE / median / p90 on the ABSOLUTE path distance from PMU2
            (chain_attach_km + lateral_run_km). E12's true_dist_km is measured
            from the bounding pair's near PMU, so it depends on which PMUs are
            on the trunk and is not comparable across placements; the absolute
            target is. Same rows as E12 distance (true_dist_km not null).
  No analytic estimate: the d_PMUa_PMUb columns are the 8PMU chain's pairs.

The question is answered by comparing the spread ACROSS subsets with the
seed std WITHIN a subset.

  usage: python ml_training/e13_placement_subsets.py [n_seeds]   # default 10
  outputs: e13_long.csv, e13_summary.csv (resumable like E12)
"""
from __future__ import annotations

import sys
import time
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score

import ckt7_data as D
import models as M

warnings.filterwarnings("ignore")
POOL = [2, 4, 5, 8, 9, 11, 17, 18]
ANCHORS = [2, 11]
BASELINE = (2, 4, 5, 8, 11, 18)
DG_LEVELS = [0, 1, 2, 3]
PCT, FOLDS, N_PMU = 50, 5, 6
HERE = Path(__file__).parent
LONG = HERE / "e13_long.csv"

FREE = [p for p in POOL if p not in ANCHORS]
SUBSETS = [tuple(sorted(ANCHORS + list(c))) for c in combinations(FREE, N_PMU - len(ANCHORS))]


def label(sub):
    return "-".join(str(p) for p in sub)


def restrict(df, sub):
    """Drop every PMU block not in the subset; non-PMU columns untouched."""
    drop = [c for c in df.columns if (m := D.PMU_COL.match(c)) and int(m.group(1)) not in sub]
    return df.drop(columns=drop)


def run_config(df8, sub, dg, seeds):
    df = restrict(df8, sub)
    assert D.pmu_ids(df) == list(sub)
    rows = []

    def put(seed, task, model, **metrics):
        for k, v in metrics.items():
            rows.append(dict(subset=label(sub), baseline=sub == BASELINE, dg=dg,
                             seed=seed, task=task, model=model, metric=k, value=v))

    zd = D.task_data(df, N_PMU, "zone", "b")
    dd = D.task_data(df, N_PMU, "distance", "b")
    keep = df["true_dist_km"].notna().to_numpy()
    y_abs = (df.loc[keep, "chain_attach_km"] + df.loc[keep, "lateral_run_km"]).to_numpy(dtype=float)
    assert not np.isnan(y_abs).any()

    for s in seeds:
        y = zd["y"]
        rf = M.rf_clf("b", "zone"); rf.set_params(random_state=s)
        pred = cross_val_predict(rf, zd["X_tree"], y,
                                 cv=StratifiedKFold(FOLDS, shuffle=True, random_state=s))
        put(s, "zone", "RF", acc=accuracy_score(y, pred),
            macro_f1=f1_score(y, pred, average="macro"))

        hgb = M.hgb_reg("b"); hgb.set_params(random_state=s)
        p = cross_val_predict(hgb, dd["X_tree"], y_abs, cv=KFold(FOLDS, shuffle=True, random_state=s))
        err = np.abs(p - y_abs) * 1000.0
        put(s, "distance_abs", "HGB", mae=float(err.mean()), median=float(np.median(err)),
            p90=float(np.percentile(err, 90)))
    return pd.DataFrame(rows)


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    seeds = list(range(42, 42 + n_seeds))
    print("=" * 84)
    print(f"E13 — PLACEMENT SUBSETS, {len(SUBSETS)} x 6PMU from the 8PMU pool, "
          f"{n_seeds} seeds x {FOLDS}-fold OOF")
    print("=" * 84)

    done = set()
    if LONG.exists():
        prev = pd.read_csv(LONG)
        done = set(zip(prev.subset, prev.dg))
        print(f"  resuming — {len(done)} configs already in {LONG.name}")
    t0 = time.time()
    for dg in DG_LEVELS:
        df8 = D.load_config(8, dg, PCT)
        for sub in SUBSETS:
            if (label(sub), dg) in done:
                continue
            t = time.time()
            out = run_config(df8, sub, dg, seeds)
            out.to_csv(LONG, mode="a", header=not LONG.exists(), index=False)
            z = out[(out.task == "zone") & (out.metric == "acc")].value
            d = out[(out.task == "distance_abs") & (out.metric == "mae")].value
            tag = "  <- baseline" if sub == BASELINE else ""
            print(f"  {dg}DG  PMU {label(sub):16s} zone {z.mean():.4f} ± {z.std(ddof=0):.4f}"
                  f"  dist {d.mean():6.1f} ± {d.std(ddof=0):.1f} m   "
                  f"[{time.time()-t:.0f}s, total {time.time()-t0:.0f}s]{tag}", flush=True)

    long = pd.read_csv(LONG)
    summ = (long.groupby(["task", "metric", "dg", "subset", "baseline"]).value
            .agg(mean="mean", seed_std=lambda v: v.std(ddof=0), lo="min", hi="max",
                 n_seeds="count").reset_index())
    summ.to_csv(HERE / "e13_summary.csv", index=False)

    print("\nspread across placements vs seed noise")
    for (task, metric), g in summ[summ.metric.isin(["acc", "mae"])].groupby(["task", "metric"]):
        for dg, h in g.groupby("dg"):
            b = h[h.baseline]["mean"].iloc[0]
            print(f"  {task:12s} {dg}DG  best {h['mean'].max():.4f}  worst {h['mean'].min():.4f}  "
                  f"range {h['mean'].max()-h['mean'].min():.4f}  baseline {b:.4f} "
                  f"(rank {int((h['mean'] > b).sum() if metric == 'acc' else (h['mean'] < b).sum()) + 1}"
                  f"/{len(h)})  mean seed std {h.seed_std.mean():.4f}")
    print(f"\ndone in {time.time()-t0:.0f}s -> e13_long.csv, e13_summary.csv")


if __name__ == "__main__":
    main()
