"""
final_report.py
===============
Full accuracy comparison on the corrected setup:
    16 equal-length connected zones, 3 DG, 50% meter dropout,
    smart meters applied through the TWO-SPECIALIST GATE.

Sections
  1. Localization (zone) accuracy per FAULT TYPE     x {4,6,8} PMU, noSM vs gated
  2. Localization accuracy per IMPEDANCE type        x {4,6,8} PMU, noSM vs gated
  3. Distance accuracy (MAE m) per fault type and per impedance type
  4. Smart-meter benefit summarised per PMU set
  5. Per-zone: does the meter gain land on the zones the PMUs handle WORST?

The gate routes each event by whether any meter reported an outage -- an
observable quantity that needs no knowledge of fault location, so it is not
leakage. Distance uses plain noSM/withSM (meters carry positional almost no
information, so gating is not relevant there).
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import StratifiedKFold, KFold

ROOT = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2\Final"
DP, NDG = 50, 3
PMUS = (4, 6, 8)
META = {"fault_id","fault_type","fault_line","fault_frac","zone","impedance_type",
        "r_ground","r_phase","load_L1","cap_CP_NR_613","cap_CP_85W_900",
        "chain_attach_km","fault_on_chain","converged",
        "true_dist_km","lateral_run_km","true_path_km","zone_equal","sm_fired"}
SENT = -999.0
SEEDS = (0, 1)
NFOLD = 5
FT = ["SLG_A","SLG_B","SLG_C","LL_AB","LL_BC","LL_CA","LLG_ABG","LLG_ACG","LLG_BCG","3PH"]
IMPS = ["bolted", "arc", "dry_grass", "wet_grass"]


def load(npmu):
    f = os.path.join(ROOT, f"{npmu}PMU", f"{NDG}DG", f"{DP:03d}pct_eq16", "results.csv")
    d = pd.read_csv(f, low_memory=False)
    base = [c for c in d.columns if c not in META and not c.startswith("smz_")]
    sm = [c for c in d.columns if c.startswith("smz_")]
    num = lambda c: np.nan_to_num(d[c].apply(pd.to_numeric, errors="coerce").to_numpy(float),
                                  nan=SENT, posinf=SENT, neginf=SENT)
    return d, num(base), num(base + sm), d["sm_fired"].to_numpy() > 0.5


def clf(sd):
    return RandomForestClassifier(n_estimators=200, random_state=sd, n_jobs=-1,
                                  max_features="sqrt")


def vote(preds):
    P = np.array(preds, dtype=object)
    return np.array([max(set(c), key=list(c).count) for c in zip(*P)], dtype=object)


def zone_preds(Xa, Xb, y, fired):
    """out-of-fold: no-SM, and GATED (fired->with meters, silent->without)."""
    A, C = [], []
    for sd in SEEDS:
        pa = np.empty(len(y), object); pc = np.empty(len(y), object)
        for tr, te in StratifiedKFold(NFOLD, shuffle=True, random_state=sd).split(Xa, y):
            pa[te] = clf(sd).fit(Xa[tr], y[tr]).predict(Xa[te])
            trf, trs = tr[fired[tr]], tr[~fired[tr]]
            tef, tes = te[fired[te]], te[~fired[te]]
            if len(tef):
                pc[tef] = (clf(sd).fit(Xb[trf], y[trf]).predict(Xb[tef])
                           if len(trf) > 20 else pa[tef])
            if len(tes):
                pc[tes] = (clf(sd).fit(Xa[trs], y[trs]).predict(Xa[tes])
                           if len(trs) > 20 else pa[tes])
        A.append(pa); C.append(pc)
    return vote(A), vote(C)


def dist_err(X, y):
    """out-of-fold |error| in metres."""
    k = ~np.isnan(y)
    out = np.full(len(y), np.nan)
    Xk, yk = X[k], y[k]
    acc = np.zeros(len(yk))
    for sd in SEEDS:
        p = np.full(len(yk), np.nan)
        for tr, te in KFold(NFOLD, shuffle=True, random_state=sd).split(Xk):
            m = RandomForestRegressor(n_estimators=200, random_state=sd, n_jobs=-1,
                                      max_features=0.3, min_samples_leaf=2).fit(Xk[tr], yk[tr])
            p[te] = m.predict(Xk[te])
        acc += np.abs(p - yk)*1000
    out[k] = acc/len(SEEDS)
    return out


if __name__ == "__main__":
    R = {}
    for n in PMUS:
        d, Xa, Xb, fired = load(n)
        y = d["zone_equal"].astype(int).to_numpy()
        pa, pc = zone_preds(Xa, Xb, y, fired)
        ea = dist_err(Xa, pd.to_numeric(d["true_dist_km"], errors="coerce").to_numpy(float))
        eb = dist_err(Xb, pd.to_numeric(d["true_dist_km"], errors="coerce").to_numpy(float))
        R[n] = dict(d=d, y=y, pa=pa, pc=pc, ea=ea, eb=eb,
                    ft=d["fault_type"].to_numpy(), imp=d["impedance_type"].to_numpy())
        print(f"  fitted {n} PMU", flush=True)
    d0 = R[PMUS[0]]

    print("\n" + "="*96)
    print(f"1. LOCALIZATION (zone) ACCURACY PER FAULT TYPE   16 equal zones, {NDG} DG, {DP}% dropout")
    print("="*96)
    hdr = f"  {'fault type':<12}{'n':>5}" + "".join(f"{f'{n}PMU noSM':>13}{f'{n}PMU gated':>13}" for n in PMUS)
    print(hdr); print("  " + "-"*(len(hdr)-2))
    for t in FT:
        m = d0["ft"] == t
        row = f"  {t:<12}{m.sum():>5}"
        for n in PMUS:
            r = R[n]
            row += f"{(r['pa'][m]==r['y'][m]).mean()*100:>12.1f}%{(r['pc'][m]==r['y'][m]).mean()*100:>12.1f}%"
        print(row)
    row = f"  {'OVERALL':<12}{len(d0['ft']):>5}"
    for n in PMUS:
        r = R[n]
        row += f"{(r['pa']==r['y']).mean()*100:>12.1f}%{(r['pc']==r['y']).mean()*100:>12.1f}%"
    print("  " + "-"*(len(hdr)-2)); print(row)

    print("\n" + "="*96)
    print("2. LOCALIZATION ACCURACY PER IMPEDANCE TYPE")
    print("="*96)
    print(hdr.replace("fault type", "impedance ")); print("  " + "-"*(len(hdr)-2))
    for it in IMPS + ["LOW-Z (bolted+arc)", "HIGH-Z (grass)"]:
        if it.startswith("LOW"):
            m = np.isin(d0["imp"], ("bolted", "arc"))
        elif it.startswith("HIGH"):
            m = np.isin(d0["imp"], ("dry_grass", "wet_grass"))
        else:
            m = d0["imp"] == it
        row = f"  {it:<12}{m.sum():>5}"
        for n in PMUS:
            r = R[n]
            row += f"{(r['pa'][m]==r['y'][m]).mean()*100:>12.1f}%{(r['pc'][m]==r['y'][m]).mean()*100:>12.1f}%"
        print(row)

    print("\n" + "="*96)
    print("3. DISTANCE ACCURACY (MAE metres, trunk distance)")
    print("="*96)
    h3 = f"  {'group':<20}{'n':>5}" + "".join(f"{f'{n}PMU noSM':>13}{f'{n}PMU +SM':>12}" for n in PMUS)
    print(h3); print("  " + "-"*(len(h3)-2))
    for t in FT:
        m = (d0["ft"] == t) & ~np.isnan(R[PMUS[0]]["ea"])
        row = f"  {t:<20}{m.sum():>5}"
        for n in PMUS:
            row += f"{np.nanmean(R[n]['ea'][m]):>12.1f}{np.nanmean(R[n]['eb'][m]):>12.1f}"
        print(row)
    print("  " + "-"*(len(h3)-2))
    for it in IMPS + ["LOW-Z (bolted+arc)", "HIGH-Z (grass)"]:
        if it.startswith("LOW"):
            mm = np.isin(d0["imp"], ("bolted", "arc"))
        elif it.startswith("HIGH"):
            mm = np.isin(d0["imp"], ("dry_grass", "wet_grass"))
        else:
            mm = d0["imp"] == it
        m = mm & ~np.isnan(R[PMUS[0]]["ea"])
        row = f"  {it:<20}{m.sum():>5}"
        for n in PMUS:
            row += f"{np.nanmean(R[n]['ea'][m]):>12.1f}{np.nanmean(R[n]['eb'][m]):>12.1f}"
        print(row)
    m = ~np.isnan(R[PMUS[0]]["ea"])
    row = f"  {'ALL':<20}{m.sum():>5}"
    for n in PMUS:
        row += f"{np.nanmean(R[n]['ea'][m]):>12.1f}{np.nanmean(R[n]['eb'][m]):>12.1f}"
    print("  " + "-"*(len(h3)-2)); print(row)

    print("\n" + "="*96)
    print("4. SMART-METER BENEFIT PER PMU SET")
    print("="*96)
    print(f"  {'PMU set':<10}{'zone noSM':>12}{'zone gated':>13}{'SM gain':>10}"
          f"{'dist noSM':>12}{'dist +SM':>11}{'dist gain':>11}")
    print("  " + "-"*69)
    for n in PMUS:
        r = R[n]
        a = (r['pa']==r['y']).mean()*100; c = (r['pc']==r['y']).mean()*100
        da, db = np.nanmean(r['ea']), np.nanmean(r['eb'])
        print(f"  {f'{n} PMU':<10}{a:>11.1f}%{c:>12.1f}%{c-a:>+10.2f}"
              f"{da:>11.1f}m{db:>10.1f}m{da-db:>+10.2f}m")

    print("\n" + "="*96)
    print("5. DO METERS HELP THE ZONES THE PMUs HANDLE WORST?  (8 PMU, sorted worst first)")
    print("="*96)
    r = R[8]
    rows = []
    for z in sorted(set(r["y"])):
        m = r["y"] == z
        rows.append(dict(z=z, n=int(m.sum()),
                         pmu=(r['pa'][m]==z).mean()*100, gate=(r['pc'][m]==z).mean()*100))
    for q in rows:
        q["gain"] = q["gate"] - q["pmu"]
    rows.sort(key=lambda q: q["pmu"])
    print(f"  {'zone':>5}{'n':>6}{'PMU only':>11}{'gated':>10}{'SM gain':>10}")
    print("  " + "-"*42)
    for q in rows:
        print(f"  {q['z']:>5}{q['n']:>6}{q['pmu']:>10.1f}%{q['gate']:>9.1f}%{q['gain']:>+10.1f}")
    pmu = np.array([q["pmu"] for q in rows]); gain = np.array([q["gain"] for q in rows])
    w = pmu < np.median(pmu)
    print(f"\n  corr(PMU-only accuracy, SM gain) = {np.corrcoef(pmu, gain)[0,1]:+.3f}")
    print(f"  weakest half of zones : mean SM gain {gain[w].mean():+.2f} pts")
    print(f"  strongest half        : mean SM gain {gain[~w].mean():+.2f} pts")
