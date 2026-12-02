"""
e15_topology_vs_baseline.py — placement B (topology) vs placement A (baseline), 7 PMU each.

Datasets from Olt's topology-pmu-deployment branch:
  Realistic_Simulation/PMU_dataset_v2/Topology_Comparison/datasets/{baseline,topology}/
      results_{dep}_7PMU_{d}DG_{dp}pct.csv
One OpenDSS run per DER level recorded both deployments, so the two see the same
2,000 solves; only the sensor sites differ (log_build.txt CHECKs 1-4).
  baseline  = PMU2,4,5,8,9,11,17        (8PMU set minus PMU18)
  topology  = T4,T5,T2,T3,T6,T1,T7      (top-7 branch buses, chain order)

Protocol mirrors E12 so the numbers sit beside the paper's: feature set (b), frozen
E0 parameters, 5-fold OOF, seeds 42..51, PCT 50, PMU channels only.
  zone        RF  acc, macro-F1, top-3, acc excl. zone 16, SLG x impedance acc
  fault_type  RF  acc, family acc
  distance    HGB on sub_dist_km — conductor distance from the substation, defined
              identically for both deployments and for all 2,000 events. This is
              the like-for-like comparison.
              HGB on true_dist_km — per-section distance from each deployment's own
              chain (1,861 vs 1,746 events), with the two-ended analytic estimate on
              the same rows. NOT matched across deployments; report per deployment.

T labels are renamed to PMU9x so ckt7_data's ^PMU\\d+_ whitelist and 31/PMU guard apply
unchanged (T1 -> PMU91, ..., T7 -> PMU97).

Placement C (electrical distance), from the results_baseline_topology_electrical branch:
  Realistic_Simulation/PMU_dataset_v2/Electrical_Comparison/datasets/{dep}/results_{dep}_7PMU_{d}DG.csv
  electrical_loaded = E1..E7 at equal steps of cumulative |Z1| along stem and arms, arm ends
                      taken on loaded branches (Olt's main version)
  electrical        = first version, E7 on an unloaded 575 m stub
Meter-free rebuild; its baseline/topology PMU columns equal the Topology_Comparison files
exactly, so those two are not re-run. E labels are renamed to PMU8x.

  usage: python ml_training/e15_topology_vs_baseline.py [n_seeds]   # default 10
  outputs: e15_long.csv, e15_summary.csv, e15_zone_oof.csv (resumable like E12)
"""
from __future__ import annotations

import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score

import ckt7_data as D
import models as M

warnings.filterwarnings("ignore")
DEPLOYMENTS = ["baseline", "topology", "electrical_loaded", "electrical"]
DG_LEVELS = [0, 1, 2, 3]
PCT, FOLDS, N_PMU = 50, 5, 7
HERE = Path(__file__).parent
V2 = D.REPO / "Realistic_Simulation" / "PMU_dataset_v2"
SRC = V2 / "Topology_Comparison" / "datasets"
SRC_E = V2 / "Electrical_Comparison" / "datasets"
LONG = HERE / "e15_long.csv"
OOF = HERE / "e15_zone_oof.csv"
X_COL = re.compile(r"(^|_)([TE])(\d)(?=_)")
X_ID = {"T": "9", "E": "8"}


def load(dep, dg):
    if dep.startswith("electrical"):
        path = SRC_E / dep / f"results_{dep}_7PMU_{dg}DG.csv"
    else:
        path = SRC / dep / f"results_{dep}_7PMU_{dg}DG_{PCT}pct.csv"
    df = pd.read_csv(path, low_memory=False)
    df = df.rename(columns=lambda c: X_COL.sub(
        lambda m: f"{m.group(1)}PMU{X_ID[m.group(2)]}{m.group(3)}", c))
    df = df[df["converged"] == True].reset_index(drop=True)   # noqa: E712
    return df.assign(fault_family=df["fault_type"].map(D._family)).copy()


def check_baseline_noise(df, dg):
    """Baseline PMU columns must equal the shipped 8PMU set's (same raw, same noise)."""
    ref = D.load_config(8, dg, PCT)
    cols = [c for c in df.columns if D.PMU_COL.match(c)]
    diff = np.nanmax(np.abs(df[cols].to_numpy(float) - ref[cols].to_numpy(float)))
    assert diff < 1e-9, f"{dg}DG baseline differs from shipped 8PMU by {diff}"


def dist_stats(err, y):
    return dict(mae=float(err.mean()), median=float(np.median(err)),
                p90=float(np.percentile(err, 90)),
                rel=float(err.mean() / (y.mean() * 1000.0)))


def run_config(dep, dg, seeds, oof_rows):
    df = load(dep, dg)
    if dep == "baseline":
        check_baseline_noise(df, dg)
    assert len(D.pmu_ids(df)) == N_PMU
    rows = []

    def put(seed, task, model, **metrics):
        for k, v in metrics.items():
            rows.append(dict(deployment=dep, dg=dg, seed=seed, task=task,
                             model=model, metric=k, value=v))

    zd = D.task_data(df, N_PMU, "zone", "b")
    fd = D.task_data(df, N_PMU, "fault_type", "b")
    dd = D.task_data(df, N_PMU, "distance", "b")
    keep = df["true_dist_km"].notna().to_numpy()
    dc = [c for c in df.columns if c.startswith("d_") and c.endswith("_km")]
    analytic = df.loc[keep, dc].bfill(axis=1).iloc[:, 0].to_numpy()
    y_sub = df["sub_dist_km"].to_numpy(dtype=float)
    assert not np.isnan(y_sub).any()
    imp_all = df["impedance_type"].to_numpy()

    for s in seeds:
        skf = StratifiedKFold(FOLDS, shuffle=True, random_state=s)
        kf = KFold(FOLDS, shuffle=True, random_state=s)

        # ---- zone, RF
        y = zd["y"]
        rf = M.rf_clf("b", "zone"); rf.set_params(random_state=s)
        proba = cross_val_predict(rf, zd["X_tree"], y, cv=skf, method="predict_proba")
        classes = np.unique(y)
        pred = classes[proba.argmax(1)]
        top3 = np.argsort(-proba, axis=1)[:, :3]
        z16 = y != 16
        put(s, "zone", "RF",
            acc=accuracy_score(y, pred),
            macro_f1=f1_score(y, pred, average="macro"),
            top3=float(np.mean([y[i] in classes[top3[i]] for i in range(len(y))])),
            acc_excl_z16=accuracy_score(y[z16], pred[z16]))
        slg = zd["family"] == "SLG"
        for lvl in np.unique(zd["impedance"][slg]):
            m = slg & (zd["impedance"] == lvl)
            put(s, "zone", "RF", **{f"acc_SLG_{lvl}": float(np.mean(pred[m] == y[m]))})
        if s == seeds[0]:
            oof_rows.append(pd.DataFrame(dict(deployment=dep, dg=dg,
                                              fault_id=df["fault_id"].to_numpy(),
                                              impedance=imp_all, y=y, pred=pred)))

        # ---- fault type, RF
        y = fd["y"]
        rf = M.rf_clf("b", "fault_type"); rf.set_params(random_state=s)
        pred = cross_val_predict(rf, fd["X_tree"], y, cv=skf)
        fam = np.vectorize(D._family)
        put(s, "fault_type", "RF", acc=accuracy_score(y, pred),
            acc_family=accuracy_score(fam(y), fam(pred)))

        # ---- distance from substation (matched across deployments)
        hgb = M.hgb_reg("b"); hgb.set_params(random_state=s)
        p = cross_val_predict(hgb, zd["X_tree"], y_sub, cv=kf)
        err = np.abs(p - y_sub) * 1000.0
        put(s, "distance_sub", "HGB", **dist_stats(err, y_sub))
        for lvl in np.unique(imp_all):
            m = imp_all == lvl
            put(s, "distance_sub", "HGB", **{f"mae_{lvl}": float(err[m].mean())})

        # ---- per-section distance (deployment's own chain; not matched)
        y = dd["y"]
        hgb = M.hgb_reg("b"); hgb.set_params(random_state=s)
        p = cross_val_predict(hgb, dd["X_tree"], y, cv=kf)
        put(s, "distance_section", "HGB", n=float(len(y)),
            **dist_stats(np.abs(p - y) * 1000.0, y))
        if s == seeds[0]:
            err = np.abs(analytic - y) * 1000.0
            put(s, "distance_section", "analytic", n=float(len(y)), **dist_stats(err, y))
    return pd.DataFrame(rows)


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    seeds = list(range(42, 42 + n_seeds))
    print("=" * 84)
    print(f"E15 — PLACEMENTS A/B/C, 7PMU, {n_seeds} seeds x {FOLDS}-fold OOF, {PCT}% dropout")
    print("=" * 84)

    done = set()
    if LONG.exists():
        prev = pd.read_csv(LONG)
        done = set(zip(prev.deployment, prev.dg))
        print(f"  resuming — {len(done)} configs already in {LONG.name}")
    t0 = time.time()
    for dg in DG_LEVELS:
        for dep in DEPLOYMENTS:
            if (dep, dg) in done:
                continue
            t = time.time()
            oof_rows = []
            out = run_config(dep, dg, seeds, oof_rows)
            out.to_csv(LONG, mode="a", header=not LONG.exists(), index=False)
            pd.concat(oof_rows).to_csv(OOF, mode="a", header=not OOF.exists(), index=False)
            g = lambda task, model, metric: out[(out.task == task) & (out.model == model)
                                                & (out.metric == metric)].value
            z, d = g("zone", "RF", "acc"), g("distance_sub", "HGB", "mae")
            print(f"  {dg}DG  {dep:8s}  zone {z.mean():.4f} ± {z.std(ddof=0):.4f}"
                  f"  type {g('fault_type', 'RF', 'acc').mean():.4f}"
                  f"  sub-dist {d.mean():6.1f} ± {d.std(ddof=0):.1f} m"
                  f"  section {g('distance_section', 'HGB', 'mae').mean():5.1f} m"
                  f" (analytic {g('distance_section', 'analytic', 'mae').mean():5.1f})"
                  f"   [{time.time()-t:.0f}s, total {time.time()-t0:.0f}s]", flush=True)

    long = pd.read_csv(LONG)
    summ = (long.groupby(["task", "model", "metric", "dg", "deployment"]).value
            .agg(mean="mean", seed_std=lambda v: v.std(ddof=0), n_seeds="count").reset_index())
    summ.to_csv(HERE / "e15_summary.csv", index=False)
    print(f"\ndone in {time.time()-t0:.0f}s -> e15_long.csv, e15_summary.csv, e15_zone_oof.csv")


if __name__ == "__main__":
    main()
