"""
e7_mlp.py — Stage 6 experiment E7. Answers one question; not a sweep.

"Why didn't you use deep learning?" — Stage 4 gives three answers. Arguments 2
(tabular literature) and 3 (the features ARE the engineered representation;
symmetrical components are a century of theory already distilled) stand without
any run. This run makes argument 1 our own measurement rather than a borrowed
claim from prior work on a different label.

An MLP needs scaling, so it gets the same Pipeline treatment as SVM. Three
architectures, so a poor result cannot be blamed on one unlucky width. Compared
against the frozen RF on identical folds.

  usage: python ml_training/e7_mlp.py
  output: e7_mlp.csv
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score

import ckt7_data as D
import models as M

warnings.filterwarnings("ignore")
SEED, FOLDS, FS, DG, PCT = 42, 5, "b", 3, 50
PMU_COUNTS = [4, 8]
HERE = Path(__file__).parent

ARCHITECTURES = {
    "MLP-64":       (64,),
    "MLP-128-64":   (128, 64),
    "MLP-256-128":  (256, 128),
}


def mlp(hidden):
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", MLPClassifier(hidden_layer_sizes=hidden, max_iter=1500,
                              early_stopping=True, n_iter_no_change=25,
                              random_state=SEED)),
    ])


def score(model, X, y):
    cv = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
    t0 = time.time()
    pred = cross_val_predict(model, X, y, cv=cv)
    folds = [accuracy_score(y[te], pred[te]) for _, te in cv.split(X, y)]
    return {"acc": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro"),
            "fold_std": float(np.std(folds)),
            "secs": round(time.time() - t0, 1)}


def main():
    print("=" * 78)
    print(f"E7 — MLP vs RF   DG={DG}, {PCT:03d}pct, feature set ({FS}), "
          f"{FOLDS}-fold OOF")
    print("Makes the empirical half of the deep-learning answer our own measurement.")
    print("=" * 78)

    rows = []
    for n_pmu in PMU_COUNTS:
        df = D.load_config(n_pmu, DG, PCT)
        d = D.task_data(df, n_pmu, "zone", FS)
        X, y = d["X_tree"], d["y"]
        print(f"\n  {n_pmu}PMU  X={X.shape}  baseline {D.majority_baseline(y):.4f}")

        r = score(M.rf_clf(FS, "zone"), X, y)
        rows.append(dict(n_pmu=n_pmu, model="RF", **r))
        print(f"    {'RF':<12} acc={r['acc']:.4f} (±{r['fold_std']:.4f})  "
              f"macroF1={r['macro_f1']:.4f}  [{r['secs']}s]")
        rf_acc = r["acc"]

        for name, hidden in ARCHITECTURES.items():
            r = score(mlp(hidden), X, y)
            rows.append(dict(n_pmu=n_pmu, model=name, **r))
            print(f"    {name:<12} acc={r['acc']:.4f} (±{r['fold_std']:.4f})  "
                  f"macroF1={r['macro_f1']:.4f}  [{r['secs']}s]  "
                  f"vs RF {r['acc']-rf_acc:+.4f}")

    out = pd.DataFrame(rows)
    out.to_csv(HERE / "e7_mlp.csv", index=False)

    print("\n" + "=" * 78)
    print("VERDICT\n")
    best_mlp = out[out.model != "RF"].groupby("n_pmu").acc.max()
    rf = out[out.model == "RF"].set_index("n_pmu").acc
    for n in PMU_COUNTS:
        gap = rf[n] - best_mlp[n]
        print(f"  {n}PMU: RF {rf[n]:.4f}  vs best MLP {best_mlp[n]:.4f}  "
              f"-> RF ahead by {gap:+.4f}")
    if (rf - best_mlp > 0).all():
        print("\n  RF beats every MLP architecture at every PMU count tested.")
        print("  Argument 1 of the Stage 4 deep-learning answer is now measured,")
        print("  not cited. Arguments 2 and 3 stand independently.")
    else:
        print("\n  An MLP matched or beat RF somewhere — the Stage 4 answer needs")
        print("  revising. Report this honestly rather than keeping the claim.")
    print(f"\n-> e7_mlp.csv")


if __name__ == "__main__":
    main()
