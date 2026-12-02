"""
pmu_placement_search.py
=======================
Greedy forward selection of PMU locations against the CURRENT 16-equal-zone
target. The existing 4/6/8-PMU sets were selected under the old 19-zone scheme
(where zones were defined BY the PMUs), so this re-runs the search against the
target actually used for the final datasets.

Candidate pool : all 19 monitored line sections
Objective      : out-of-fold zone-identification accuracy (16 equal zones)
Features       : PMU channels only - no analytic d_*/resid_*, since those
                 depend on which pairs exist and would change per candidate set

Search uses a cheap model (150 trees, 1 seed); the final sequence is re-scored
with the full settings used for the reported results.
"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
import advanced_pmu_fault_simulation as fs
import build_pmu_2_4_8_11_nodg as B
import build_complete_eq16 as C

RAW = os.path.join(C.SRCROOT, "3DG", "Faulty", "raw", "results.csv")
ALL = [f"PMU{i}" for i in range(1, 20)]
CURRENT = {4: ["PMU2", "PMU4", "PMU8", "PMU11"],
           6: ["PMU2", "PMU4", "PMU5", "PMU8", "PMU11", "PMU18"],
           8: ["PMU2", "PMU4", "PMU5", "PMU8", "PMU9", "PMU11", "PMU17", "PMU18"]}
MAXN, SENT = 8, -999.0


def acc(X, y, trees=150, seeds=(0,)):
    out = []
    for sd in seeds:
        p = np.empty(len(y), object)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=sd).split(X, y):
            p[te] = RandomForestClassifier(n_estimators=trees, random_state=sd, n_jobs=-1,
                                           max_features="sqrt").fit(X[tr], y[tr]).predict(X[te])
        out.append((p == y).mean()*100)
    return float(np.mean(out))


if __name__ == "__main__":
    lz = C.equal_zone_map()
    raw = pd.read_csv(RAW, low_memory=False)
    if "sample_id" in raw.columns:
        raw = raw.rename(columns={"sample_id": "fault_id"})
    sm_ids = [c[4:] for c in raw.columns if c.startswith("pre_SM")]
    noisy, _ = fs.apply_noise_to_raw(raw, [l for l, _ in fs.PMU_LINES], sm_ids, C.NOISE_SEED)

    B.TARGET, B.PAIRS = ALL, []
    feats = B.compute_features(noisy, ALL)
    zone = raw["fault_line"].astype(str).str.upper().map(lz)
    ok = zone.notna().to_numpy() & raw["converged"].astype(bool).to_numpy()
    y = zone[ok].astype(str).to_numpy()
    cols = {p: [c for c in feats.columns if c.startswith(p + "_")] for p in ALL}
    print(f"{len(y)} usable events, {len(set(y))} zones, "
          f"{len(cols['PMU2'])} features per PMU", flush=True)
    maj = pd.Series(y).value_counts(normalize=True).max()*100
    print(f"majority-class baseline: {maj:.1f}%\n", flush=True)

    def mat(sel):
        cs = [c for p in sel for c in cols[p]]
        return np.nan_to_num(feats.loc[ok, cs].apply(pd.to_numeric, errors="coerce")
                             .to_numpy(float), nan=SENT, posinf=SENT, neginf=SENT)

    sel, hist = [], []
    print(f"{'n':>2}  {'added':<7}{'zone acc':>10}   runner-up candidates")
    print("-"*72)
    while len(sel) < MAXN:
        scores = []
        for c in [p for p in ALL if p not in sel]:
            scores.append((acc(mat(sel + [c]), y), c))
        scores.sort(reverse=True)
        best_s, best_c = scores[0]
        sel.append(best_c); hist.append((len(sel), best_c, best_s))
        runner = "  ".join(f"{c}({s:.1f})" for s, c in scores[1:4])
        print(f"{len(sel):>2}  {best_c:<7}{best_s:>9.1f}%   {runner}", flush=True)

    print("\ngreedy sequence:", " -> ".join(c for _, c, _ in hist))
    print("\nRe-scored with the reported settings (200 trees, 2 seeds):")
    print(f"{'n':>2}  {'greedy set':<46}{'greedy':>9}{'current':>9}{'delta':>8}")
    print("-"*78)
    for n in (4, 6, 8):
        g = sorted(sel[:n], key=lambda s: int(s[3:]))
        a_g = acc(mat(g), y, trees=200, seeds=(0, 1))
        a_c = acc(mat(CURRENT[n]), y, trees=200, seeds=(0, 1))
        print(f"{n:>2}  {', '.join(g):<46}{a_g:>8.1f}%{a_c:>8.1f}%{a_g-a_c:>+8.1f}")
    print("\ncurrent sets for reference:")
    for n in (4, 6, 8):
        print(f"  {n}: {', '.join(CURRENT[n])}")
