"""
rf_feature_strength.py
======================
Which features actually carry the signal, for ZONE and for DISTANCE?

Three views, because no single one is trustworthy alone:
  A. Impurity importance ranking -- cheap, but biased toward continuous /
     high-cardinality features, so treat it as a ranking hint only.
  B. Grouped PERMUTATION importance -- shuffle a whole feature group on the
     held-out fold and measure the damage. This is a real causal test and is
     the number to quote.
  C. Top-k curve -- retrain using only the k highest-ranked features. Answers
     "how few features would actually do?", which matters for deployment.

Run on the final 8 PMU / 3 DG dataset at 50% dropout.
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split

ROOT = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2\Final"
META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km"}
SENT = -999.0
SEED = 0


def group_of(c):
    if c.startswith("smz_"):        return "smart meters (SM zones)"
    if c.startswith("resid_"):      return "residual Im(d)"
    if c.startswith("d_"):          return "analytic distance d_*"
    tail = c.split("_", 1)[1] if "_" in c else c
    if tail.startswith("dI") and tail.endswith("_ang"):  return "current ANGLE deltas"
    if tail.startswith("dI"):       return "current MAG deltas"
    if tail.startswith("dV") and tail.endswith("_ang"):  return "voltage ANGLE deltas"
    if tail.startswith("dV"):       return "voltage MAG deltas"
    if tail.startswith("I"):        return "current magnitudes"
    if tail.startswith("V"):        return "voltage magnitudes"
    return "other"


def main():
    df = pd.read_csv(os.path.join(ROOT, "8PMU", "3DG", "050pct", "results.csv"), low_memory=False)
    cols = [c for c in df.columns if c not in META]
    X = np.nan_to_num(df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float),
                      nan=SENT, posinf=SENT, neginf=SENT)
    groups = {}
    for i, c in enumerate(cols):
        groups.setdefault(group_of(c), []).append(i)

    tasks = [
        ("ZONE (accuracy %)", df["zone"].to_numpy(), "clf"),
        ("DISTANCE trunk (MAE m)", pd.to_numeric(df["true_dist_km"], errors="coerce").to_numpy(float), "reg"),
    ]

    for name, y, kind in tasks:
        k = ~pd.isna(y)
        Xg, yg = X[k], y[k]
        Xtr, Xte, ytr, yte = train_test_split(Xg, yg, test_size=0.25, random_state=SEED,
                                              stratify=yg if kind == "clf" else None)
        if kind == "clf":
            m = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1,
                                       max_features="sqrt").fit(Xtr, ytr)
            score = lambda XX: (m.predict(XX) == yte).mean()*100
            better_is = "higher"
        else:
            m = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1,
                                      max_features=0.3, min_samples_leaf=2).fit(Xtr, ytr)
            score = lambda XX: np.mean(np.abs(m.predict(XX) - yte))*1000
            better_is = "lower"
        base = score(Xte)
        print(f"\n{'='*76}\n{name}   baseline = {base:.2f}   ({better_is} is better)\n{'='*76}")

        print("  A. TOP 12 INDIVIDUAL FEATURES (impurity ranking -- hint only)")
        imp = pd.Series(m.feature_importances_, index=cols).sort_values(ascending=False)
        for c, v in imp.head(12).items():
            print(f"       {c:26} {v:.4f}   [{group_of(c)}]")

        print("\n  B. GROUPED PERMUTATION IMPORTANCE (shuffle the group -> damage)")
        rng = np.random.default_rng(SEED)
        rows = []
        for g, idx in groups.items():
            dmg = []
            for _ in range(3):
                Xp = Xte.copy()
                for j in idx:
                    Xp[:, j] = rng.permutation(Xp[:, j])
                s = score(Xp)
                dmg.append((s - base) if better_is == "lower" else (base - s))
            rows.append((g, len(idx), float(np.mean(dmg))))
        for g, n, d in sorted(rows, key=lambda r: -r[2]):
            print(f"       {g:26} n={n:4}   damage when shuffled: {d:+8.2f}")

        print("\n  C. TOP-k CURVE (retrain on only the k best-ranked features)")
        order = [cols.index(c) for c in imp.index]
        for kk in (5, 10, 20, 50, 100, len(cols)):
            sel = order[:kk]
            if kind == "clf":
                mm = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1,
                                            max_features="sqrt").fit(Xtr[:, sel], ytr)
                s = (mm.predict(Xte[:, sel]) == yte).mean()*100
            else:
                mm = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1,
                                           max_features=0.3, min_samples_leaf=2).fit(Xtr[:, sel], ytr)
                s = np.mean(np.abs(mm.predict(Xte[:, sel]) - yte))*1000
            print(f"       top {kk:4} features -> {s:8.2f}")


if __name__ == "__main__":
    main()
