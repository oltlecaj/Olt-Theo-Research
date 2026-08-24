"""
zone_by_impedance.py
====================
"Low-impedance faults always blow a fuse, so shouldn't the model get those
nearly right?"

Zone accuracy stratified by IMPEDANCE type (bolted / arc / dry_grass /
wet_grass) rather than by fault type, since impedance is what actually decides
whether a fuse operates and therefore whether the meters say anything.

Also splits by whether a fuse ACTUALLY operated, and reports what the model
gets wrong when it is wrong (how far off in zone terms), so we can tell
"ambiguous among neighbours" from "completely lost".
"""
import os, csv
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

ROOT = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
SRC = os.path.join(ROOT, "Fuse2Level", "3DG", "Faulty")
FUSECSV = r"C:\EPRI_Ckt7_DER_Project\fuse_sizing_2level.csv"
META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km"}
SENT = -999.0
SEEDS = (0, 1, 2)
NFOLD = 5
TCC_C = np.array([2, 2.1, 3, 4, 6, 22, 50])
TCC_T = np.array([300, 100, 10.1, 4, 1.4, 0.1, 0.02])
DG_FUSES = {"175038", "255473"}


def melt(cur, rating):
    c = np.asarray(cur, float)/rating
    o = np.full(c.shape, np.inf)
    m = np.isfinite(c) & (c >= TCC_C[0])
    o[m] = np.exp(np.interp(np.log(c[m]), np.log(TCC_C), np.log(TCC_T)))
    return o


def oof(X, y):
    votes = []
    for sd in SEEDS:
        p = np.empty(len(y), dtype=object)
        for tr, te in StratifiedKFold(NFOLD, shuffle=True, random_state=sd).split(X, y):
            m = RandomForestClassifier(n_estimators=200, random_state=sd, n_jobs=-1,
                                       max_features="sqrt").fit(X[tr], y[tr])
            p[te] = m.predict(X[te])
        votes.append(p)
    V = np.array(votes, dtype=object)
    out = np.empty(len(y), dtype=object)
    for i in range(len(y)):
        v, c = np.unique(V[:, i], return_counts=True)
        out[i] = v[np.argmax(c)]
    return out


def main():
    for npmu in (8,):
        df = pd.read_csv(os.path.join(ROOT, "Final", f"{npmu}PMU", "3DG", "050pct",
                                      "results.csv"), low_memory=False)
        cols = [c for c in df.columns if c not in META]
        X = np.nan_to_num(df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float),
                          nan=SENT, posinf=SENT, neginf=SENT)
        y = df["zone"].to_numpy()
        p = oof(X, y)

        lc = pd.read_csv(os.path.join(SRC, "lateral_currents.csv")) \
               .set_index("fault_id").reindex(df["fault_id"].values)
        rat = {r["line"].upper(): float(r["link"]) for r in csv.DictReader(open(FUSECSV))}
        anyblow = np.zeros(len(df), bool)
        for ln, r in rat.items():
            if ln in lc.columns:
                lim = min(0.5, 0.16) if ln in DG_FUSES else 0.5
                anyblow |= melt(pd.to_numeric(lc[ln], errors="coerce").to_numpy(), r) < lim

        imp = df["impedance_type"].to_numpy()
        ft = df["fault_type"].to_numpy()
        print(f"\n{'='*84}\n{npmu} PMU / 3 DG / 50% dropout   overall zone accuracy = "
              f"{(p==y).mean()*100:.1f}%\n{'='*84}")

        print("  BY IMPEDANCE TYPE")
        print(f"  {'impedance':<12}{'n':>6}{'fuse blew':>11}{'zone acc':>11}"
              f"{'acc | fuse blew':>18}{'acc | no fuse':>16}")
        for it in ("bolted", "arc", "dry_grass", "wet_grass"):
            m = imp == it
            if not m.sum():
                continue
            a = (p[m] == y[m]).mean()*100
            mb = m & anyblow
            mn = m & ~anyblow
            ab = (p[mb] == y[mb]).mean()*100 if mb.sum() else float("nan")
            an = (p[mn] == y[mn]).mean()*100 if mn.sum() else float("nan")
            print(f"  {it:<12}{m.sum():>6}{anyblow[m].mean()*100:>10.0f}%{a:>10.1f}%"
                  f"{ab:>17.1f}%{an:>15.1f}%")

        print("\n  LOW-IMPEDANCE ONLY (bolted + arc), by fault type")
        low = np.isin(imp, ("bolted", "arc"))
        print(f"  {'fault type':<12}{'n':>6}{'zone acc':>11}")
        for t in ("SLG_A","SLG_B","SLG_C","LL_AB","LL_BC","LL_CA",
                  "LLG_ABG","LLG_ACG","LLG_BCG","3PH"):
            m = low & (ft == t)
            if m.sum() >= 5:
                print(f"  {t:<12}{m.sum():>6}{(p[m]==y[m]).mean()*100:>10.1f}%")
        print(f"  {'ALL low-Z':<12}{low.sum():>6}{(p[low]==y[low]).mean()*100:>10.1f}%")

        print("\n  WHEN IT IS WRONG ON LOW-IMPEDANCE FAULTS, HOW WRONG?")
        wrong = low & (p != y)
        if wrong.sum():
            gap = np.abs(pd.to_numeric(pd.Series(p[wrong]), errors="coerce").to_numpy()
                         - y[wrong].astype(float))
            print(f"     {wrong.sum()} errors of {low.sum()} low-Z faults")
            print(f"     predicted an ADJACENT zone (|diff|=1): {(gap==1).mean()*100:.0f}%")
            print(f"     within 2 zones                       : {(gap<=2).mean()*100:.0f}%")
            print(f"     completely elsewhere (>3 zones)      : {(gap>3).mean()*100:.0f}%")
            tz = pd.Series(y[wrong]).value_counts().head(5)
            print(f"     true zones most often missed: {dict(tz)}")


if __name__ == "__main__":
    main()
