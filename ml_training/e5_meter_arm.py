"""
e5_meter_arm.py — Stage 6 experiment E5. Where dropout finally matters.

6 PMU counts x 5 dropout levels x 3 variants, at fixed DG=3, feature set (b):

  pmu_only   PMU features alone (the E1 baseline; dropout-invariant)
  ungated    PMU + all 148 meter features, supplied on every event
  gated      PMU + meter features, zeroed where sm_fired == 0

The question: do the 49 protection-group meter aggregates help, and does
gating them help more than feeding them raw?

Prior work's diagnosis (UNVERIFIED) was that meters are silent on ~67% of
events and that ungated meters HURT high-impedance faults. Tested directly.

Imputation is live here — meter columns carry 5,569 NaN (all in smz_*_frac).
RandomForest cannot handle NaN, so it gets a Pipeline too; only HGB could
manage without one.

  usage: python ml_training/e5_meter_arm.py
  output: e5_results.csv
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score

import ckt7_data as D
import models as M

warnings.filterwarnings("ignore")
SEED, FOLDS, FS, DG = 42, 5, "b", 3
PMU_COUNTS = [1, 2, 3, 4, 6, 8]
DROPOUTS = [10, 20, 50, 80, 100]
HERE = Path(__file__).parent


def imputed(est):
    """Meter columns carry NaN; RF/HGB need an imputer in front."""
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("est", est)])


def run_zone(X, y, fam, imp):
    cv = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
    pred = cross_val_predict(imputed(M.rf_clf(FS, "zone")), X, y, cv=cv)
    folds = [accuracy_score(y[te], pred[te]) for _, te in cv.split(X, y)]
    ok = (pred == y).astype(float)
    slg = fam == "SLG"
    return {
        "acc": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "fold_std": float(np.std(folds)),
        "acc_slg_bolted": float(ok[slg & (imp == "bolted")].mean()),
        "acc_slg_drygrass": float(ok[slg & (imp == "dry_grass")].mean()),
        "acc_slg_wetgrass": float(ok[slg & (imp == "wet_grass")].mean()),
    }


def run_distance(X, y):
    cv = KFold(FOLDS, shuffle=True, random_state=SEED)
    pred = cross_val_predict(imputed(M.hgb_reg(FS)), X, y, cv=cv)
    err = np.abs(pred - y) * 1000.0
    return {"mae": float(err.mean()), "median": float(np.median(err)),
            "p90": float(np.percentile(err, 90))}


def main():
    print("=" * 92)
    print(f"E5 — METER ARM   DG={DG}, feature set ({FS}), {FOLDS}-fold OOF, seed {SEED}")
    print(f"{len(PMU_COUNTS)} PMU x {len(DROPOUTS)} dropout x 3 variants")
    print("=" * 92)
    print(f"{'PMU':>4} {'drop':>5} {'variant':>9} {'zone acc':>9} {'d(vs PMU)':>10} "
          f"{'SLG bolt':>9} {'SLG dry':>8} {'dist MAE':>9}")

    rows, t0 = [], time.time()
    for n_pmu in PMU_COUNTS:
        for pct in DROPOUTS:
            df = D.load_config(n_pmu, DG, pct)
            mcols = D.meter_columns(df)
            fired = df["sm_fired"].to_numpy()

            dz = D.task_data(df, n_pmu, "zone", FS)
            Xp, y, fam, imp = dz["X_tree"], dz["y"], dz["family"], dz["impedance"]
            Xm = df[mcols].to_numpy(dtype=np.float32)
            midx = list(range(Xp.shape[1], Xp.shape[1] + Xm.shape[1]))
            Xboth = np.hstack([Xp, Xm])

            try:
                dd = D.task_data(df, n_pmu, "distance", FS)
                Xpd = dd["X_tree"]
                Xmd = df.loc[df["true_dist_km"].notna(), mcols].to_numpy(dtype=np.float32)
                firedd = df.loc[df["true_dist_km"].notna(), "sm_fired"].to_numpy()
                yd = dd["y"]
            except RuntimeError:
                Xpd = None

            base_acc = None
            for variant in ("pmu_only", "ungated", "gated"):
                if variant == "pmu_only":
                    Xz = Xp
                elif variant == "ungated":
                    Xz = Xboth
                else:
                    Xz = D.gate_meters(Xboth, midx, fired)

                r = run_zone(Xz, y, fam, imp)
                if base_acc is None:
                    base_acc = r["acc"]
                delta = r["acc"] - base_acc

                dm = {}
                if Xpd is not None:
                    if variant == "pmu_only":
                        Xd = Xpd
                    else:
                        Xd = np.hstack([Xpd, Xmd])
                        if variant == "gated":
                            Xd = D.gate_meters(
                                Xd, list(range(Xpd.shape[1], Xd.shape[1])), firedd)
                    dm = run_distance(Xd, yd)

                rows.append(dict(n_pmu=n_pmu, dg=DG, pct=pct, variant=variant,
                                 n_meter_cols=len(mcols),
                                 fired_rate=float(fired.mean()),
                                 delta_vs_pmu=delta, **r, **dm))
                print(f"{n_pmu:>4} {pct:>5} {variant:>9} {r['acc']:>9.4f} "
                      f"{delta:>+10.4f} {r['acc_slg_bolted']:>9.3f} "
                      f"{r['acc_slg_drygrass']:>8.3f} "
                      f"{dm.get('mae', float('nan')):>9.1f}")

    out = pd.DataFrame(rows)
    out.to_csv(HERE / "e5_results.csv", index=False)
    print("=" * 92)
    print(f"done in {time.time()-t0:.0f}s -> e5_results.csv")

    # ---------------- summary
    print("\n[1] MEAN ZONE-ACCURACY CHANGE vs PMU-only, by dropout level\n")
    p = out.pivot_table(index="pct", columns="variant", values="delta_vs_pmu")
    print(f"{'drop%':>6} {'ungated':>10} {'gated':>10} {'gate gain':>11}")
    for pct, r in p.iterrows():
        print(f"{pct:>6} {r.ungated:>+10.4f} {r.gated:>+10.4f} "
              f"{r.gated-r.ungated:>+11.4f}")

    print("\n[2] MEAN ZONE-ACCURACY CHANGE vs PMU-only, by PMU count\n")
    p = out.pivot_table(index="n_pmu", columns="variant", values="delta_vs_pmu")
    print(f"{'PMU':>4} {'ungated':>10} {'gated':>10} {'gate gain':>11}")
    for n, r in p.iterrows():
        print(f"{n:>4} {r.ungated:>+10.4f} {r.gated:>+10.4f} "
              f"{r.gated-r.ungated:>+11.4f}")

    print("\n[3] THE PRIOR HYPOTHESIS — do ungated meters HURT high-impedance faults?\n")
    print(f"{'variant':>9} {'SLG bolted':>11} {'SLG dry_grass':>14} {'SLG wet_grass':>14}")
    for v in ("pmu_only", "ungated", "gated"):
        s = out[out.variant == v]
        print(f"{v:>9} {s.acc_slg_bolted.mean():>11.4f} "
              f"{s.acc_slg_drygrass.mean():>14.4f} {s.acc_slg_wetgrass.mean():>14.4f}")
    b = out[out.variant == "pmu_only"]
    for v in ("ungated", "gated"):
        s = out[out.variant == v]
        print(f"  {v} vs PMU-only:  bolted "
              f"{s.acc_slg_bolted.mean()-b.acc_slg_bolted.mean():+.4f}   "
              f"dry_grass {s.acc_slg_drygrass.mean()-b.acc_slg_drygrass.mean():+.4f}   "
              f"wet_grass {s.acc_slg_wetgrass.mean()-b.acc_slg_wetgrass.mean():+.4f}")

    print(f"\n[4] sm_fired rate by dropout level (meters are silent when 0)\n")
    for pct, g in out.groupby("pct"):
        print(f"  {pct:>3}pct dropout: fuse fired on {g.fired_rate.mean()*100:.1f}% of events")


if __name__ == "__main__":
    main()
