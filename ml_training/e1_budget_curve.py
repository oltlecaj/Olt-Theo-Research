"""
e1_budget_curve.py — Stage 6 experiment E1 (and E2, which is the same runs).

6 PMU counts x 4 DG levels = 24 configs, feature set (b), frozen E0 parameters,
5-fold stratified CV with pooled out-of-fold predictions.

Read along the PMU axis this is the sensor-budget curve (E1).
Read along the DG axis it is the DER-invariance result (E2). One grid, two
readings — E2 costs nothing.

Distance runs at 2/3/4/6/8 PMU only; 1PMU has no distance labels (Stage 3).
Zone additionally reports accuracy excluding zone 16 (Stage 7 decision).

  usage: python ml_training/e1_budget_curve.py [feature_set]   # default b
  outputs: e1_results_{fs}.csv, e1_conditional_{fs}.csv
"""
from __future__ import annotations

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
SEED, FOLDS = 42, 5
PMU_COUNTS = [1, 2, 3, 4, 6, 8]
DG_LEVELS = [0, 1, 2, 3]
PCT = 50
HERE = Path(__file__).parent


def classify(model, X, y):
    cv = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
    proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")
    classes = np.unique(y)
    pred = classes[proba.argmax(1)]
    order = np.argsort(-proba, axis=1)[:, :3]
    top3 = float(np.mean([y[i] in classes[order[i]] for i in range(len(y))]))
    folds = [accuracy_score(y[te], pred[te]) for _, te in cv.split(X, y)]
    return pred, {
        "acc": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "top3": top3,
        "fold_std": float(np.std(folds)),
    }


def regress(model, X, y):
    cv = KFold(FOLDS, shuffle=True, random_state=SEED)
    pred = cross_val_predict(model, X, y, cv=cv)
    err = np.abs(pred - y) * 1000.0
    folds = [np.mean(np.abs(pred[te] - y[te]) * 1000.0) for _, te in cv.split(X)]
    return err, {
        "mae": float(err.mean()),
        "median": float(np.median(err)),
        "p90": float(np.percentile(err, 90)),
        "rel": float(err.mean() / (y.mean() * 1000.0)),
        "fold_std": float(np.std(folds)),
    }


def cuts(values, fam, imp, n_pmu, dg, task, model, kind):
    rows = []
    for grp, keys in (("family", fam), ("impedance", imp)):
        for k in sorted(pd.unique(keys)):
            m = keys == k
            rows.append(dict(n_pmu=n_pmu, dg=dg, task=task, model=model,
                             cut=grp, level=str(k), n=int(m.sum()),
                             value=float(np.mean(values[m])), kind=kind))
    slg = fam == "SLG"
    for k in sorted(pd.unique(imp[slg])):
        m = slg & (imp == k)
        rows.append(dict(n_pmu=n_pmu, dg=dg, task=task, model=model,
                         cut="SLG_x_impedance", level=str(k), n=int(m.sum()),
                         value=float(np.mean(values[m])), kind=kind))
    return rows


def main():
    fs = sys.argv[1] if len(sys.argv) > 1 else "b"
    print("=" * 86)
    print(f"E1 — SENSOR-BUDGET CURVE   feature set ({fs})   {PCT:03d}pct   "
          f"{FOLDS}-fold OOF, seed {SEED}")
    print(f"{len(PMU_COUNTS)} PMU counts x {len(DG_LEVELS)} DG levels = "
          f"{len(PMU_COUNTS)*len(DG_LEVELS)} configs   (E2 reads the same grid by DG)")
    print("=" * 86)

    rows, crows = [], []
    t_start = time.time()

    for n_pmu in PMU_COUNTS:
        for dg in DG_LEVELS:
            t0 = time.time()
            df = D.load_config(n_pmu, dg, PCT)
            line = f"  {n_pmu}PMU {dg}DG |"

            # ---- zone
            d = D.task_data(df, n_pmu, "zone", fs)
            base = D.majority_baseline(d["y"])
            for mname, model, X in (("RF", M.rf_clf(fs, "zone"), d["X_tree"]),
                                    ("SVM", M.svm_clf(fs, "zone"), d["X_kernel"])):
                pred, m = classify(model, X, d["y"])
                keep = d["y"] != 16
                m["acc_excl_z16"] = accuracy_score(d["y"][keep], pred[keep])
                m["baseline"] = base
                rows.append(dict(n_pmu=n_pmu, dg=dg, task="zone", model=mname,
                                 n=d["n_used"], **m))
                if mname == "RF":
                    line += f" zone {m['acc']:.4f}"
                    crows += cuts((pred == d["y"]).astype(float), d["family"],
                                  d["impedance"], n_pmu, dg, "zone", mname, "acc")

            # ---- fault type
            d = D.task_data(df, n_pmu, "fault_type", fs)
            for mname, model, X in (("RF", M.rf_clf(fs, "fault_type"), d["X_tree"]),
                                    ("SVM", M.svm_clf(fs, "fault_type"), d["X_kernel"])):
                pred, m = classify(model, X, d["y"])
                m["baseline"] = D.majority_baseline(d["y"])
                rows.append(dict(n_pmu=n_pmu, dg=dg, task="fault_type", model=mname,
                                 n=d["n_used"], **m))
                if mname == "RF":
                    line += f" | ftype {m['acc']:.4f}"

            # ---- distance (no labels at 1PMU)
            try:
                d = D.task_data(df, n_pmu, "distance", fs)
            except RuntimeError:
                line += " | dist n/a"
                print(line + f"   [{time.time()-t0:.0f}s]")
                continue

            best = None
            for mname, model, X in (("RF", M.rf_reg(fs), d["X_tree"]),
                                    ("HGB", M.hgb_reg(fs), d["X_tree"]),
                                    ("SVR", M.svr_reg(fs), d["X_kernel"])):
                err, m = regress(model, X, d["y"])
                m["mean_target_m"] = float(d["y"].mean() * 1000)
                rows.append(dict(n_pmu=n_pmu, dg=dg, task="distance", model=mname,
                                 n=d["n_used"], **m))
                if best is None or m["mae"] < best[1]["mae"]:
                    best = (mname, m, err)
            crows += cuts(best[2], d["family"], d["impedance"],
                          n_pmu, dg, "distance", best[0], "mae")
            line += (f" | dist {best[1]['mae']:.0f}m ({best[0]}) "
                     f"rel {best[1]['rel']*100:.1f}%")
            print(line + f"   [{time.time()-t0:.0f}s]")

    res = pd.DataFrame(rows)
    con = pd.DataFrame(crows)
    res.to_csv(HERE / f"e1_results_{fs}.csv", index=False)
    con.to_csv(HERE / f"e1_conditional_{fs}.csv", index=False)

    print("=" * 86)
    print(f"done in {time.time()-t_start:.0f}s -> e1_results_{fs}.csv, "
          f"e1_conditional_{fs}.csv")

    # ---------- E1 reading: budget curve, averaged over DG
    print(f"\nE1 — BUDGET CURVE (mean over DG levels, RF; distance = best model)")
    z = res[(res.task == "zone") & (res.model == "RF")].groupby("n_pmu")
    print(f"{'PMU':>4} {'zone acc':>9} {'±std':>7} {'excl z16':>9} {'top3':>7} {'macroF1':>8}")
    for n, g in z:
        print(f"{n:>4} {g.acc.mean():>9.4f} {g.fold_std.mean():>7.4f} "
              f"{g.acc_excl_z16.mean():>9.4f} {g.top3.mean():>7.4f} {g.macro_f1.mean():>8.4f}")

    d = res[res.task == "distance"]
    if len(d):
        print(f"\n{'PMU':>4} {'best':>5} {'MAE m':>8} {'median':>8} {'p90':>8} "
              f"{'rel %':>7} {'target m':>9}")
        for n, g in d.groupby("n_pmu"):
            best_model = g.groupby("model").mae.mean().idxmin()
            gm = g[g.model == best_model]
            print(f"{n:>4} {best_model:>5} {gm.mae.mean():>8.1f} {gm['median'].mean():>8.1f} "
                  f"{gm.p90.mean():>8.1f} {gm.rel.mean()*100:>7.2f} "
                  f"{gm.mean_target_m.mean():>9.0f}")

    # ---------- E2 reading: DER invariance
    print(f"\nE2 — DER INVARIANCE (zone acc, RF; 2x fold-std rule from Stage 5)")
    print(f"{'PMU':>4} " + " ".join(f"{d}DG".rjust(8) for d in DG_LEVELS) +
          f" {'range':>8} {'2xstd':>8}  verdict")
    for n, g in res[(res.task == "zone") & (res.model == "RF")].groupby("n_pmu"):
        by = g.set_index("dg").acc
        rng = by.max() - by.min()
        thr = 2 * g.fold_std.mean()
        verdict = "REAL trend" if rng > thr else "within noise"
        print(f"{n:>4} " + " ".join(f"{by[d]:8.4f}" for d in DG_LEVELS) +
              f" {rng:>8.4f} {thr:>8.4f}  {verdict}")


if __name__ == "__main__":
    main()
