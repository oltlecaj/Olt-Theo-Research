"""
e8_perzone.py — per-zone F1 with counts, and the confusion matrix.

Added in response to review: without this you cannot claim the sparse-zone
failure of the old 19-zone label (zone 7, n=12, F1=0.00) is fixed rather than
relabelled. Also settles whether "16 equal zones" is a fair description —
the zones are equal in LENGTH, not in sample count.

  usage: python ml_training/e8_perzone.py [n_pmu] [dg]   # default 8 3
  output: e8_perzone_{n}pmu_{dg}dg.csv, e8_confusion_{n}pmu_{dg}dg.csv
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix

import ckt7_data as D
import models as M

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent


def main():
    n_pmu = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    dg = int(sys.argv[2]) if len(sys.argv) > 2 else 3

    df = D.load_config(n_pmu, dg, 50)
    d = D.task_data(df, n_pmu, "zone", "b")
    y = d["y"]
    pred = cross_val_predict(M.rf_clf("b", "zone"), d["X_tree"], y,
                             cv=StratifiedKFold(5, shuffle=True, random_state=42))

    print("=" * 76)
    print(f"PER-ZONE PERFORMANCE — {n_pmu}PMU / {dg}DG, RF, 5-fold OOF (all 2000 events)")
    print("=" * 76)

    # ---- is the label actually balanced?
    vc = pd.Series(y).value_counts().sort_index()
    print(f"\nCLASS BALANCE — 'equal zones' means equal LENGTH, not equal counts")
    print(f"  n classes            : {len(vc)}")
    print(f"  smallest / largest   : {vc.min()} / {vc.max()}  (ratio {vc.max()/vc.min():.2f}x)")
    print(f"  uniform would be     : {len(y)//len(vc)} per zone")
    print(f"  majority baseline    : {vc.max()/len(y):.4f}")
    print(f"  uniform baseline     : {1/len(vc):.4f}")
    print(f"  -> largest class is {(vc.max()/(len(y)/len(vc))-1)*100:.0f}% above uniform")

    rep = classification_report(y, pred, output_dict=True, zero_division=0)
    rows = [{"zone": int(k), "precision": v["precision"], "recall": v["recall"],
             "f1": v["f1-score"], "support": int(v["support"])}
            for k, v in rep.items() if k.isdigit()]
    t = pd.DataFrame(rows).sort_values("zone")
    t.to_csv(HERE / f"e8_perzone_{n_pmu}pmu_{dg}dg.csv", index=False)

    print(f"\nPER-ZONE F1 WITH COUNTS\n")
    print(f"{'zone':>5} {'n':>5} {'precision':>10} {'recall':>8} {'F1':>7}")
    for r in t.itertuples():
        print(f"{r.zone:>5} {r.support:>5} {r.precision:>10.3f} {r.recall:>8.3f} {r.f1:>7.3f}")
    print(f"\n  macro-F1 {rep['macro avg']['f1-score']:.4f}   "
          f"weighted-F1 {rep['weighted avg']['f1-score']:.4f}   "
          f"accuracy {rep['accuracy']:.4f}")

    print(f"\nSPARSE-ZONE CHECK — was the old 19-zone failure fixed or relabelled?")
    print(f"  zones with F1 = 0.00      : {(t.f1 == 0).sum()}")
    print(f"  zones with recall = 0.00  : {(t.recall == 0).sum()}")
    print(f"  zones with F1 < 0.30      : {(t.f1 < 0.30).sum()}  "
          f"{list(t[t.f1 < 0.30].zone) if (t.f1 < 0.30).any() else ''}")
    print(f"  weakest zone              : {t.loc[t.f1.idxmin(),'zone']} "
          f"(F1 {t.f1.min():.3f}, n={t.loc[t.f1.idxmin(),'support']})")
    print(f"  every zone predicted?     : "
          f"{'YES' if (t.recall > 0).all() else 'NO'}")

    # ---- confusion structure: adjacent vs scattered
    labels = sorted(np.unique(y))
    cm = confusion_matrix(y, pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(
        HERE / f"e8_confusion_{n_pmu}pmu_{dg}dg.csv")

    print(f"\nCONFUSION STRUCTURE — adjacent errors are benign, scattered ones are not")
    off = cm.copy(); np.fill_diagonal(off, 0)
    tot = off.sum()
    adj = sum(off[i, j] for i in range(len(labels)) for j in range(len(labels))
              if abs(labels[i] - labels[j]) == 1)
    near = sum(off[i, j] for i in range(len(labels)) for j in range(len(labels))
               if 1 <= abs(labels[i] - labels[j]) <= 2)
    print(f"  total errors              : {tot}")
    print(f"  to an adjacent zone (+-1) : {adj} ({adj/tot:.1%})")
    print(f"  within +-2 zones          : {near} ({near/tot:.1%})")
    print(f"  scattered (>2 away)       : {tot-near} ({(tot-near)/tot:.1%})")

    print(f"\n  worst confusions:")
    pairs = sorted(((off[i, j], labels[i], labels[j])
                    for i in range(len(labels)) for j in range(len(labels))),
                   reverse=True)[:6]
    for c, a, b in pairs:
        print(f"    zone {a:>2} -> predicted {b:>2}: {c} events "
              f"({'adjacent' if abs(a-b) == 1 else f'{abs(a-b)} zones away'})")

    print(f"\n-> e8_perzone_{n_pmu}pmu_{dg}dg.csv, e8_confusion_{n_pmu}pmu_{dg}dg.csv")


if __name__ == "__main__":
    main()
