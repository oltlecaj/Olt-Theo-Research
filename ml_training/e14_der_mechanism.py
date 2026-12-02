"""
e14_der_mechanism.py — WHY does DER help the learned model and hurt the analytic one?

Action-plan step 3. Tests the mechanism stated in Discussion V against data
already on disk; no new simulations.

All three DGs join the trunk between PMU5 (1.336 km) and PMU8 (2.025 km)
(der_sites.csv). The two-ended estimator assumes the fault is fed only from the
bounding PMU pair. A DG joining INSIDE that section injects current neither PMU
measures; a DG outside it is seen by one of the two PMUs. So the stated
mechanism makes a falsifiable prediction:

  P1  analytic error grows with DG only for faults whose bounding section
      contains a DG trunk join; elsewhere it stays flat.

For the learned model the claim is weaker (more infeed = more signal), tested as:

  P2  the 0->3 DG zone-accuracy gain is concentrated where the DGs change the
      measured currents (paired events, same fault_id, same seeds)
  P3  the measured fault-current change dI1 at each PMU, 0 -> 3 DG, by fault region

Fault region is set by chain_attach_km (trunk point the fault hangs off, from
PMU2's upstream bus): up = before PMU5, dg = PMU5..PMU8, down = after PMU8.
The 139 events with no chain_attach_km (no distance label) are 'unmapped'.

  usage: python ml_training/e14_der_mechanism.py [n_seeds]   # default 3
  outputs: e14_analytic_by_section.csv, e14_analytic_by_region.csv,
           e14_zone_by_region.csv, e14_current_ratio.csv

RESULT (2026-12-01, 3 seeds): P1 is NOT supported as stated. Downstream of the
DGs the analytic error is unchanged by DER; it degrades in the DG section AND
upstream of the DGs, where the DG infeed is measured at the far PMU (bolted
on-trunk faults upstream: median 32 -> 95 m). Far-end current share does not
explain it cleanly (pooled rho +0.37, within 3DG -0.54). Separating noise from
model error needs the estimator rerun on noise-free phasors (Olt's raws).
P2/P3: the ML zone gain is largest upstream of the DGs (+7.2 pts; wet grass
+18 pts), where back-feed raises dI0/dI1 at PMU4/PMU5 by 4-9x.
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import ckt7_data as D
import models as M

warnings.filterwarnings("ignore")
HERE = D.REPO / "ml_training"
CAND = pd.read_csv(D.REPO / "pmu_candidates.csv", index_col="pmu")
DG = pd.read_csv(D.REPO / "der_sites.csv")
JOIN = {int(p[3:]): CAND.loc[p, "trunk_join_km"] for p in CAND.index}
DG_JOIN = DG.sort_values("dg").trunk_join_km.to_numpy()      # DG k active at n_dg >= k
UP_EDGE, DOWN_EDGE = JOIN[5], JOIN[8]
PCT, FOLDS = 50, 5


def region(km):
    return np.select([np.isnan(km), km < UP_EDGE, km <= DOWN_EDGE], ["unmapped", "up", "dg"], "down")


def section(km, chain):
    """Bounding trunk pair (a, b) of the chain for each attach point."""
    edges = np.array([JOIN[p] for p in chain])
    k = np.clip(np.searchsorted(edges, km, side="right") - 1, 0, len(chain) - 2)
    return [f"PMU{chain[i]}-PMU{chain[i+1]}" for i in k], edges[k], edges[k + 1]


def analytic_by_section():
    oof = pd.read_csv(HERE / "e12_oof_distance.csv")
    rows = []
    for (n, dg), g in oof.groupby(["n_pmu", "dg"]):
        df = D.load_config(n, dg, PCT)
        chain = [p for p in D.pmu_ids(df) if CAND.loc[f"PMU{p}", "on_trunk"]]
        g = g.merge(df[["fault_id", "chain_attach_km"]], on="fault_id")
        km = g.chain_attach_km.to_numpy()
        lab, lo, hi = section(km, chain)
        n_dg_in = sum(((DG_JOIN[k] >= lo) & (DG_JOIN[k] < hi)).astype(int) for k in range(dg))
        geo_dg = sum(((j >= lo) & (j < hi)).astype(int) for j in DG_JOIN) > 0
        g = g.assign(section=lab, dg_section=geo_dg, active_dg_in_section=n_dg_in,
                     err_analytic=(g.analytic_km - g.y_km).abs() * 1000,
                     err_learned=(g.learned_km - g.y_km).abs() * 1000)
        for (sec, has), h in g.groupby(["section", "dg_section"]):
            rows.append(dict(n_pmu=n, dg=dg, section=sec, dg_section=has,
                             active_dg_in_section=int(h.active_dg_in_section.max()),
                             n=len(h), analytic_mae=h.err_analytic.mean(),
                             analytic_median=h.err_analytic.median(),
                             learned_mae=h.err_learned.mean()))
    return pd.DataFrame(rows)


def analytic_by_region(n_pmu=6):
    """Median analytic error by fault region x on/off trunk x impedance, every DG level."""
    oof = pd.read_csv(HERE / "e12_oof_distance.csv")
    parts = []
    for dg in (0, 1, 2, 3):
        df = D.load_config(n_pmu, dg, PCT)[["fault_id", "chain_attach_km", "fault_on_chain"]]
        g = oof[(oof.n_pmu == n_pmu) & (oof.dg == dg)].merge(df, on="fault_id")
        parts.append(g.assign(region=region(g.chain_attach_km.to_numpy()),
                              err=(g.analytic_km - g.y_km).abs() * 1000))
    g = pd.concat(parts)
    return g.pivot_table(index=["region", "fault_on_chain", "impedance"], columns="dg",
                         values="err", aggfunc="median")


def zone_by_region(seeds, n_pmu=6):
    out = {}
    for dg in (0, 3):
        df = D.load_config(n_pmu, dg, PCT)
        zd = D.task_data(df, n_pmu, "zone", "b")
        hits = []
        for s in seeds:
            rf = M.rf_clf("b", "zone"); rf.set_params(random_state=s)
            p = cross_val_predict(rf, zd["X_tree"], zd["y"],
                                  cv=StratifiedKFold(FOLDS, shuffle=True, random_state=s))
            hits.append(p == zd["y"])
        out[dg] = pd.DataFrame(dict(fault_id=df.fault_id, region=region(df.chain_attach_km.to_numpy()),
                                    impedance=df.impedance_type, hit=np.mean(hits, axis=0)))
    m = out[0].merge(out[3], on=["fault_id", "region", "impedance"], suffixes=("_0dg", "_3dg"))
    rows = []
    for keys, h in [(("all", "all"), m)] + list(m.groupby(["region", "impedance"])) + \
                   [((r, "all"), h) for r, h in m.groupby("region")]:
        rows.append(dict(region=keys[0], impedance=keys[1], n=len(h),
                         acc_0dg=h.hit_0dg.mean(), acc_3dg=h.hit_3dg.mean(),
                         gain_pts=100 * (h.hit_3dg.mean() - h.hit_0dg.mean()),
                         # events fixed vs broken by adding DG (majority vote over seeds)
                         fixed=int(((h.hit_0dg < .5) & (h.hit_3dg > .5)).sum()),
                         broken=int(((h.hit_0dg > .5) & (h.hit_3dg < .5)).sum())))
    return pd.DataFrame(rows)


def current_ratio(n_pmu=8):
    a, b = D.load_config(n_pmu, 0, PCT), D.load_config(n_pmu, 3, PCT)
    m = a.merge(b, on="fault_id", suffixes=("_0", "_3"))
    reg = region(m.chain_attach_km_0.to_numpy())
    rows = []
    for p in D.pmu_ids(a):
        for q in ("dI1_mag", "dI0_mag"):
            r = m[f"PMU{p}_{q}_3"] / m[f"PMU{p}_{q}_0"]
            for rg in ("up", "dg", "down"):
                v = r[reg == rg].replace([np.inf, -np.inf], np.nan).dropna()
                rows.append(dict(pmu=p, trunk_join_km=JOIN[p], feature=q, region=rg,
                                 median_ratio_3dg_over_0dg=v.median(),
                                 iqr_lo=v.quantile(.25), iqr_hi=v.quantile(.75), n=len(v)))
    return pd.DataFrame(rows)


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    seeds = list(range(42, 42 + n_seeds))
    pd.set_option("display.width", 200)
    print(f"DG trunk joins {DG_JOIN} km; DG section = PMU5..PMU8 = [{UP_EDGE}, {DOWN_EDGE}] km\n")

    a = analytic_by_section()
    a.to_csv(HERE / "e14_analytic_by_section.csv", index=False)
    print("P1  distance MAE (m) by bounding section, 0 vs 3 DG")
    piv = a[a.dg.isin([0, 3])].pivot_table(index=["n_pmu", "section", "dg_section"], columns="dg",
                                           values=["analytic_mae", "learned_mae", "n"])
    print(piv.round(0).to_string(), "\n")

    r = analytic_by_region()
    r.to_csv(HERE / "e14_analytic_by_region.csv")
    print("P1b 6PMU median analytic error (m) by region, on-trunk, impedance, DG level")
    print(r.round(0).to_string(), "\n")

    c = current_ratio()
    c.to_csv(HERE / "e14_current_ratio.csv", index=False)
    print("P3  median dI 3DG / 0DG at each PMU (8PMU), by fault region")
    print(c.pivot_table(index=["feature", "pmu", "trunk_join_km"], columns="region",
                        values="median_ratio_3dg_over_0dg").round(2).to_string(), "\n")

    z = zone_by_region(seeds)
    z.to_csv(HERE / "e14_zone_by_region.csv", index=False)
    print(f"P2  6PMU zone accuracy, paired events, RF seeds {seeds[0]}..{seeds[-1]}")
    print(z.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
