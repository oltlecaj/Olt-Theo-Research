"""
rf_vs_svm.py
============
Would an SVM change the conclusions? Focus on the two places it plausibly
could: overall zone accuracy, and the LLG weak spot in fault typing.

IMPORTANT: the SVM cannot be fed the same arrays as the RF. Our prep uses a
-999 sentinel for missing values, which a tree treats as just another split
point but an RBF kernel treats as an enormous distance. Features also span
amps (to ~5000), degrees, km and meter counts. So the SVM gets a proper
pipeline -- median imputation + standardisation -- fitted INSIDE each fold to
avoid leakage. Anything less would be an unfair comparison, not a real test.
"""
import os, sys, warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")

ROOT = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2\Final"
META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km"}
NFOLD = 5
SEED = 0
CASES = [(8, 0), (8, 3), (4, 3)]      # representative datasets
LLG = ("LLG_ABG", "LLG_ACG", "LLG_BCG")


def load(npmu, ndg, dpct=50):
    f = os.path.join(ROOT, f"{npmu}PMU", f"{ndg}DG", f"{dpct:03d}pct", "results.csv")
    df = pd.read_csv(f, low_memory=False)
    cols = [c for c in df.columns if c not in META]
    X = np.array(df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float), copy=True)
    X[~np.isfinite(X)] = np.nan                 # keep NaN; each model handles it its own way
    return X, df["zone"].to_numpy(), df["fault_type"].to_numpy()


def evaluate(X, y, kind):
    """Out-of-fold predictions for RF (sentinel-filled) and SVM (imputed+scaled)."""
    pred = {"RF": np.empty(len(y), object), "SVM": np.empty(len(y), object)}
    for tr, te in StratifiedKFold(NFOLD, shuffle=True, random_state=SEED).split(X, y):
        Xtr_rf = np.nan_to_num(X[tr], nan=-999.0)
        Xte_rf = np.nan_to_num(X[te], nan=-999.0)
        rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1,
                                    max_features="sqrt").fit(Xtr_rf, y[tr])
        pred["RF"][te] = rf.predict(Xte_rf)
        sv = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                           SVC(kernel="rbf", C=10.0, gamma="scale", cache_size=1000))
        sv.fit(X[tr], y[tr])
        pred["SVM"][te] = sv.predict(X[te])
    return pred


if __name__ == "__main__":
    for npmu, ndg in CASES:
        X, zone, ft = load(npmu, ndg)
        print(f"\n{'='*66}\n{npmu} PMU, {ndg} DG   (n={len(zone)}, {X.shape[1]} features)\n{'='*66}")
        pz = evaluate(X, zone, "zone")
        pf = evaluate(X, ft, "ftype")
        print(f"  {'task':<28}{'RF':>9}{'SVM':>9}{'diff':>9}")
        a, b = (pz['RF']==zone).mean()*100, (pz['SVM']==zone).mean()*100
        print(f"  {'ZONE overall':<28}{a:>8.1f}%{b:>8.1f}%{b-a:>+9.1f}")
        for grp, name in ((("SLG_A","SLG_B","SLG_C"), "ZONE  SLG only"),
                          (("LL_AB","LL_BC","LL_CA"), "ZONE  LL only"),
                          (LLG, "ZONE  LLG only")):
            m = np.isin(ft, grp)
            a = (pz['RF'][m]==zone[m]).mean()*100; b = (pz['SVM'][m]==zone[m]).mean()*100
            print(f"  {name:<28}{a:>8.1f}%{b:>8.1f}%{b-a:>+9.1f}")
        a, b = (pf['RF']==ft).mean()*100, (pf['SVM']==ft).mean()*100
        print(f"  {'FAULT-TYPE overall':<28}{a:>8.1f}%{b:>8.1f}%{b-a:>+9.1f}")
        m = np.isin(ft, LLG)
        a = (pf['RF'][m]==ft[m]).mean()*100; b = (pf['SVM'][m]==ft[m]).mean()*100
        print(f"  {'FAULT-TYPE  LLG recall':<28}{a:>8.1f}%{b:>8.1f}%{b-a:>+9.1f}")
        # where do the LLG errors go?
        for mdl in ("RF", "SVM"):
            wrong = m & (pf[mdl] != ft)
            to_ll = np.isin(pf[mdl][wrong].astype(str), ("LL_AB","LL_BC","LL_CA")).mean()*100 if wrong.sum() else 0
            print(f"     {mdl} LLG errors landing on LL: {to_ll:.0f}% of {int(wrong.sum())} misses")
