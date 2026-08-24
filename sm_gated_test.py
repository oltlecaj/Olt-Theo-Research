"""
sm_gated_test.py
================
Only feed the model smart-meter data when the meters actually fire.

Why: on the equal-zone dataset the meters help low-impedance faults (+2.5 to
+3.6 pts, a fuse operates and the dark pattern is informative) but HURT
high-impedance ones (-0.5 to -3.3, no fuse operates so 147 constant columns
just dilute the forest's split sampling). Net over the population ~ +0.1, i.e.
the two effects cancel. Gating should keep the gain and drop the penalty.

The gate is OBSERVABLE at inference: "did any meter report an outage?" needs
no knowledge of where the fault is, so this is not leakage.

Four configurations on identical folds:
  A  no SM ever
  B  all SM always              (current behaviour)
  C  GATED, two specialists     fired events -> model WITH meters
                                silent events -> model WITHOUT meters
                                (each test event routed by its own gate)
  D  all SM + an explicit `sm_fired` flag   -- does simply TELLING the forest
                                the gate work as well as splitting the model?

C splits the training data (~33% fired / ~67% silent), so each specialist sees
fewer rows; D avoids that. Reporting both separates "gating helps" from
"gating helps but costs sample size".
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

F = (r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
     r"\Final\6PMU\3DG\050pct_equalzones\results.csv")
META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km","zone_equal","sm_fired"}
SENT = -999.0
SEEDS = (0, 1, 2)
NFOLD = 5


def mk(sd):
    return RandomForestClassifier(n_estimators=200, random_state=sd, n_jobs=-1,
                                  max_features="sqrt")


def main():
    d = pd.read_csv(F, low_memory=False)
    y = d["zone_equal"].astype(int).to_numpy()
    imp = d["impedance_type"].to_numpy()

    ndark = [c for c in d.columns if c.startswith("smz_") and c.endswith("_ndark")]
    fired = (d[ndark].fillna(0).to_numpy() > 0).any(axis=1)
    d["sm_fired"] = fired.astype(float)
    print(f"n={len(d)}   meters fired in {fired.sum()} events ({fired.mean()*100:.1f}%)")

    base_cols = [c for c in d.columns if c not in META and not c.startswith("smz_")]
    sm_cols = [c for c in d.columns if c.startswith("smz_")]
    num = lambda cols: np.nan_to_num(d[cols].apply(pd.to_numeric, errors="coerce")
                                     .to_numpy(float), nan=SENT, posinf=SENT, neginf=SENT)
    Xa = num(base_cols)                       # no SM
    Xb = num(base_cols + sm_cols)             # all SM
    Xd = num(base_cols + sm_cols + ["sm_fired"])

    preds = {k: np.empty(len(y), dtype=object) for k in "ABCD"}
    for sd in SEEDS[:1]:
        for tr, te in StratifiedKFold(NFOLD, shuffle=True, random_state=sd).split(Xa, y):
            preds["A"][te] = mk(sd).fit(Xa[tr], y[tr]).predict(Xa[te])
            preds["B"][te] = mk(sd).fit(Xb[tr], y[tr]).predict(Xb[te])
            preds["D"][te] = mk(sd).fit(Xd[tr], y[tr]).predict(Xd[te])
            # --- C: two specialists, routed by the observable gate ---
            trf, trs = tr[fired[tr]], tr[~fired[tr]]
            tef, tes = te[fired[te]], te[~fired[te]]
            if len(trf) > 20 and len(tef):
                preds["C"][tef] = mk(sd).fit(Xb[trf], y[trf]).predict(Xb[tef])
            elif len(tef):
                preds["C"][tef] = preds["B"][tef]
            if len(trs) > 20 and len(tes):
                preds["C"][tes] = mk(sd).fit(Xa[trs], y[trs]).predict(Xa[tes])
            elif len(tes):
                preds["C"][tes] = preds["A"][tes]

    lbl = {"A": "no SM ever", "B": "all SM always (current)",
           "C": "GATED two specialists", "D": "all SM + sm_fired flag"}
    print(f"\n{'config':<26}{'overall':>10}{'fired evts':>12}{'silent evts':>13}"
          f"{'low-Z':>9}{'grass':>9}")
    print("-"*79)
    low = np.isin(imp, ("bolted", "arc"))
    for k in "ABCD":
        p = preds[k]
        ov = (p == y).mean()*100
        f_ = (p[fired] == y[fired]).mean()*100
        s_ = (p[~fired] == y[~fired]).mean()*100
        lz = (p[low] == y[low]).mean()*100
        gz = (p[~low] == y[~low]).mean()*100
        print(f"{lbl[k]:<26}{ov:>9.1f}%{f_:>11.1f}%{s_:>12.1f}%{lz:>8.1f}%{gz:>8.1f}%")
    print("-"*79)
    a, b, c, dd = [(preds[k] == y).mean()*100 for k in "ABCD"]
    print(f"\n  gated vs all-SM      : {c-b:+.2f} pts")
    print(f"  gated vs no-SM       : {c-a:+.2f} pts")
    print(f"  flag-only vs all-SM  : {dd-b:+.2f} pts")
    print(f"\n  (fired events are {fired.mean()*100:.0f}% of the data, so the gated model's "
          f"meter-specialist\n   trains on only ~{int(fired.sum()*0.8)} rows -- sample size is the "
          f"cost of splitting)")


if __name__ == "__main__":
    main()
