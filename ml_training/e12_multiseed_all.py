"""
e12_multiseed_all.py — every headline number over 10 seeds, in one environment.

Added in response to review (point 4, statistical reliability). E9 put only
zone accuracy through the multi-seed test; distance, fault type and the E11
analytic-vs-learned comparison (including the DER +86 % / -27 % claim) were
single-seed. This re-runs all of them on the same grid, same frozen E0
parameters, same 5-fold OOF protocol, with seeds 42..51.

It also fixes a reproducibility gap found while setting this up: on
scikit-learn 1.9.1 seed 42 gives zone 0.6005 at 4PMU/3DG against the recorded
0.6155. The 10-seed mean (0.606) sits within one recorded seed std of E9
(0.611), so nothing is wrong — but a single seed is not portable across
library versions. The canonical table is therefore built from THIS run only,
reported as mean ± seed std, with the library versions written alongside.

Per (PMU, DG, seed):
  zone        RF  acc, macro-F1, top-3, acc excl. zone 16, SLG x impedance acc
              SVM acc (predict, probability=False — fold split is the only
                  randomness, so Platt scaling adds cost without information)
  fault_type  RF  acc, macro-F1, 4-family acc
  distance    HGB, RF  MAE / median / p90 / rel, overall and by impedance
  analytic    two-ended estimate on identical events (deterministic, seed 42 row only)

Seed 42's per-event HGB distance predictions are kept for the error CDF.

  usage: python ml_training/e12_multiseed_all.py [n_seeds]   # default 10
  outputs: e12_long.csv          one row per (config, seed, task, model, metric)
           e12_summary.csv       mean / seed std / min / max per metric
           e12_oof_distance.csv  seed-42 per-event predictions, 2..8 PMU
           e12_env.json          library versions
"""
from __future__ import annotations

import json
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score

import ckt7_data as D
import models as M

warnings.filterwarnings("ignore")
PMU_COUNTS = [1, 2, 3, 4, 6, 8]
DG_LEVELS = [0, 1, 2, 3]
PCT, FOLDS = 50, 5
HERE = Path(__file__).parent
LONG = HERE / "e12_long.csv"
OOF = HERE / "e12_oof_distance.csv"   # appended per config, like LONG


def dist_stats(err, y):
    return dict(mae=float(err.mean()), median=float(np.median(err)),
                p90=float(np.percentile(err, 90)),
                rel=float(err.mean() / (y.mean() * 1000.0)))


def run_config(n_pmu, dg, seeds, oof_rows):
    df = D.load_config(n_pmu, dg, PCT)
    rows = []

    def put(seed, task, model, **metrics):
        for k, v in metrics.items():
            rows.append(dict(n_pmu=n_pmu, dg=dg, seed=seed, task=task,
                             model=model, metric=k, value=v))

    zd = D.task_data(df, n_pmu, "zone", "b")
    fd = D.task_data(df, n_pmu, "fault_type", "b")
    try:
        dd = D.task_data(df, n_pmu, "distance", "b")
        keep = df["true_dist_km"].notna().to_numpy()
        dc = [c for c in df.columns if c.startswith("d_PMU")]
        analytic = df.loc[keep, dc].bfill(axis=1).iloc[:, 0].to_numpy()
    except RuntimeError:
        dd = None

    for s in seeds:
        skf = StratifiedKFold(FOLDS, shuffle=True, random_state=s)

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

        # ---- zone, SVM
        svm = M.svm_clf("b", "zone", probability=False)
        pred = cross_val_predict(svm, zd["X_kernel"], y, cv=skf)
        put(s, "zone", "SVM", acc=accuracy_score(y, pred))

        # ---- fault type, RF
        y = fd["y"]
        rf = M.rf_clf("b", "fault_type"); rf.set_params(random_state=s)
        pred = cross_val_predict(rf, fd["X_tree"], y,
                                 cv=StratifiedKFold(FOLDS, shuffle=True, random_state=s))
        fam = np.vectorize(D._family)
        put(s, "fault_type", "RF",
            acc=accuracy_score(y, pred),
            macro_f1=f1_score(y, pred, average="macro"),
            acc_family=accuracy_score(fam(y), fam(pred)))

        # ---- distance (no labels at 1PMU)
        if dd is None:
            continue
        y = dd["y"]
        kf = KFold(FOLDS, shuffle=True, random_state=s)
        for mname, model in (("HGB", M.hgb_reg("b")), ("RF", M.rf_reg("b"))):
            model.set_params(random_state=s)
            p = cross_val_predict(model, dd["X_tree"], y, cv=kf)
            err = np.abs(p - y) * 1000.0
            put(s, "distance", mname, **dist_stats(err, y))
            for lvl in np.unique(dd["impedance"]):
                m = dd["impedance"] == lvl
                put(s, "distance", mname, **{f"mae_{lvl}": float(err[m].mean())})
            if mname == "HGB" and s == seeds[0]:
                oof_rows.append(pd.DataFrame(dict(
                    n_pmu=n_pmu, dg=dg, fault_id=df.loc[keep, "fault_id"].to_numpy(),
                    impedance=dd["impedance"], family=dd["family"],
                    y_km=y, learned_km=p, analytic_km=analytic)))

        if s == seeds[0]:           # analytic is deterministic — one row suffices
            err = np.abs(analytic - y) * 1000.0
            put(s, "distance", "analytic", **dist_stats(err, y))
            for lvl in np.unique(dd["impedance"]):
                m = dd["impedance"] == lvl
                put(s, "distance", "analytic", **{f"mae_{lvl}": float(err[m].mean())})

    return pd.DataFrame(rows)


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    seeds = list(range(42, 42 + n_seeds))
    env = dict(python=platform.python_version(), sklearn=sklearn.__version__,
               numpy=np.__version__, pandas=pd.__version__, seeds=seeds)
    (HERE / "e12_env.json").write_text(json.dumps(env, indent=2))

    print("=" * 84)
    print(f"E12 — ALL HEADLINE METRICS, {n_seeds} seeds x {FOLDS}-fold OOF   "
          f"sklearn {sklearn.__version__}")
    print("=" * 84)

    # resumable: configs already in e12_long.csv are skipped, so an interrupted
    # run picks up where it stopped. Delete the file to start clean.
    done = set()
    if LONG.exists():
        prev = pd.read_csv(LONG)
        done = set(zip(prev.n_pmu, prev.dg))
        print(f"  resuming — {len(done)} configs already in {LONG.name}")
    oof_rows, t0 = [], time.time()
    for n_pmu in PMU_COUNTS:
        for dg in DG_LEVELS:
            if (n_pmu, dg) in done:
                continue
            t = time.time()
            out = run_config(n_pmu, dg, seeds, oof_rows)
            out.to_csv(LONG, mode="a", header=not LONG.exists(), index=False)
            if oof_rows:
                oof_rows.pop().to_csv(OOF, mode="a", header=not OOF.exists(), index=False)
            z = out[(out.task == "zone") & (out.model == "RF") & (out.metric == "acc")].value
            msg = f"  {n_pmu}PMU {dg}DG  zone {z.mean():.4f} ± {z.std(ddof=0):.4f}"
            d = out[(out.task == "distance") & (out.model == "HGB") & (out.metric == "mae")].value
            if len(d):
                msg += f"  dist {d.mean():.1f} ± {d.std(ddof=0):.1f} m"
            print(msg + f"   [{time.time()-t:.0f}s, total {time.time()-t0:.0f}s]", flush=True)

    long = pd.read_csv(LONG)
    summ = (long.groupby(["task", "model", "metric", "n_pmu", "dg"]).value
            .agg(mean="mean", seed_std=lambda v: v.std(ddof=0), lo="min", hi="max",
                 n_seeds="count").reset_index())
    summ.to_csv(HERE / "e12_summary.csv", index=False)
    print(f"\ndone in {time.time()-t0:.0f}s -> e12_long.csv, e12_summary.csv, "
          f"e12_oof_distance.csv")


if __name__ == "__main__":
    main()
