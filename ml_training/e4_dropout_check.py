"""
e4_dropout_check.py — Stage 6 experiment E4. A loader correctness test.

Stage 3 established by hash that PMU feature blocks are byte-identical across
dropout levels. PMU-only models are therefore dropout-invariant BY CONSTRUCTION,
not as an empirical finding — identical inputs must give identical outputs.

So this asserts EXACT equality, not similarity. Any difference means feature
selection is admitting meter columns (which do vary with dropout), and every
number downstream is compromised.

  usage: python ml_training/e4_dropout_check.py
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict

import ckt7_data as D
import models as M

warnings.filterwarnings("ignore")
N_PMU, N_DG, FS = 4, 3, "b"
DROPOUTS = [10, 20, 50, 80, 100]


def main():
    print("=" * 72)
    print(f"E4 — DROPOUT-INVARIANCE CHECK   {N_PMU}PMU/{N_DG}DG, feature set ({FS})")
    print("PMU-only models must be EXACTLY invariant across dropout.")
    print("=" * 72)

    ref_feat, ref_zone, ref_dist = None, None, None
    ok = True

    for pct in DROPOUTS:
        df = D.load_config(N_PMU, N_DG, pct)
        dz = D.task_data(df, N_PMU, "zone", FS)
        dd = D.task_data(df, N_PMU, "distance", FS)

        feat_hash = hash(dz["X_tree"].tobytes())

        zp = cross_val_predict(M.rf_clf(FS, "zone"), dz["X_tree"], dz["y"],
                               cv=StratifiedKFold(5, shuffle=True, random_state=42))
        acc = float((zp == dz["y"]).mean())

        rp = cross_val_predict(M.hgb_reg(FS), dd["X_tree"], dd["y"],
                               cv=KFold(5, shuffle=True, random_state=42))
        mae = float(np.abs(rp - dd["y"]).mean() * 1000)

        if ref_feat is None:
            ref_feat, ref_zone, ref_dist = feat_hash, acc, mae
            flag = "reference"
        else:
            same = (feat_hash == ref_feat and acc == ref_zone
                    and abs(mae - ref_dist) < 1e-9)
            flag = "identical" if same else "*** DIFFERS ***"
            ok &= same

        print(f"  {pct:3d}pct   features {feat_hash & 0xffffffff:08x}   "
              f"zone acc {acc:.6f}   dist MAE {mae:.6f} m   {flag}")

    print("=" * 72)
    if ok:
        print("PASS — PMU features and model outputs identical across all dropout levels.")
        print("Dropout collapses for the headline grid, as Stage 6 assumes.")
    else:
        print("FAIL — outputs differ. Feature selection is admitting dropout-varying")
        print("columns (meters). STOP: do not run E1 until this is resolved.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
