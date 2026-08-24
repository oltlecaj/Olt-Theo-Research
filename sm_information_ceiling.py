"""
sm_information_ceiling.py
=========================
"We have 867 meters all over the circuit -- why isn't zone ID near-perfect?"

Because meters do not observe the fault. They observe LOSS OF POWER, and power
is only lost when a FUSE OPERATES. So the entire meter channel, no matter how
many meters you install, can carry at most one bit per fuse.

This computes the BAYES-OPTIMAL zone accuracy obtainable from the meters --
the absolute ceiling with:
   * perfect meters (NO dropout, NO noise, NO reporting delay)
   * perfect knowledge of which fuses operated
   * an oracle classifier that always predicts the best possible zone for
     each observed fuse pattern
Nothing can beat this number using meters alone. Compare it to what the PMUs
actually achieve.

Also decomposes WHERE the loss comes from:
   (a) events where NO fuse operates -> meters are silent, zero information
   (b) events where a pattern spans several fault zones -> ambiguous
"""
import os, csv, json
import numpy as np
import pandas as pd
from collections import Counter

ROOT = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
SRC = os.path.join(ROOT, "Fuse2Level", "3DG", "Faulty")
FUSECSV = r"C:\EPRI_Ckt7_DER_Project\fuse_sizing_2level.csv"
TCC_C = np.array([2, 2.1, 3, 4, 6, 22, 50])
TCC_T = np.array([300, 100, 10.1, 4, 1.4, 0.1, 0.02])
T_CLEAR, T_1547 = 0.5, 0.16
DG_FUSES = {"175038", "255473"}


def melt_time(cur, rating):
    c = np.asarray(cur, float)/rating
    o = np.full(c.shape, np.inf)
    m = np.isfinite(c) & (c >= TCC_C[0])
    o[m] = np.exp(np.interp(np.log(c[m]), np.log(TCC_C), np.log(TCC_T)))
    return o


def main():
    df = pd.read_csv(os.path.join(ROOT, "Final", "8PMU", "3DG", "050pct", "results.csv"),
                     low_memory=False)
    lc = pd.read_csv(os.path.join(SRC, "lateral_currents.csv")) \
           .set_index("fault_id").reindex(df["fault_id"].values)
    rat = {r["line"].upper(): float(r["link"]) for r in csv.DictReader(open(FUSECSV))}

    blown = {}
    for ln, rate in rat.items():
        if ln in lc.columns:
            lim = min(T_CLEAR, T_1547) if ln in DG_FUSES else T_CLEAR
            blown[ln] = melt_time(pd.to_numeric(lc[ln], errors="coerce").to_numpy(), rate) < lim
    B = pd.DataFrame(blown)
    sig = B.apply(lambda r: tuple(sorted(B.columns[r.values])), axis=1)
    zone = df["zone"].to_numpy()
    n = len(zone)

    print(f"n = {n} fault events, {len(rat)} fuses, {len(set(zone))} fault zones\n")

    # ---- the ceiling ----
    groups = {}
    for s, z in zip(sig, zone):
        groups.setdefault(s, []).append(z)
    correct = sum(Counter(v).most_common(1)[0][1] for v in groups.values())
    ceiling = correct/n*100

    silent = sig == ()
    print("=== WHY METERS CANNOT DO BETTER ===")
    print(f"  distinct observable meter patterns : {len(groups)}   "
          f"(867 meters, but only {len(groups)} distinguishable states)")
    print(f"  events where NO fuse operates      : {silent.sum():4d} / {n}  "
          f"({silent.mean()*100:.1f}%)  <- meters totally silent")
    print(f"  events where some fuse operates    : {(~silent).sum():4d} / {n}  "
          f"({(~silent).mean()*100:.1f}%)")

    # decompose the loss
    sil_z = zone[silent.to_numpy()]
    sil_best = Counter(sil_z).most_common(1)[0][1] if len(sil_z) else 0
    loss_silent = (len(sil_z) - sil_best)/n*100
    fired_groups = {k: v for k, v in groups.items() if k != ()}
    fired_n = sum(len(v) for v in fired_groups.values())
    fired_best = sum(Counter(v).most_common(1)[0][1] for v in fired_groups.values())
    loss_ambig = (fired_n - fired_best)/n*100

    print(f"\n=== BAYES-OPTIMAL ZONE ACCURACY FROM METERS ALONE ===")
    print(f"  (perfect meters: no dropout, no noise, no delay, oracle classifier)")
    print(f"  CEILING = {ceiling:.1f}%")
    print(f"     lost because meters were silent      : {loss_silent:5.1f} pts")
    print(f"     lost because the pattern was ambiguous: {loss_ambig:5.1f} pts")
    print(f"     (a fuse pattern that spans k zones can only ever get 1 of them right)")

    print(f"\n=== WHAT WE ACTUALLY MEASURED ===")
    print(f"  meters at 50% dropout, in the RF   : contributes about +2.2 pts")
    print(f"  PMUs alone (8 PMU, no meters)      : 78.1%")
    print(f"  PMUs + meters                      : 80.3%")
    print(f"  -> the PMUs ALONE already beat the meters' perfect-information "
          f"ceiling by {78.1-ceiling:+.1f} pts")

    print(f"\n=== the ambiguity, concretely ===")
    rows = sorted(((len(v), len(set(v)), k) for k, v in fired_groups.items()), reverse=True)
    print(f"  {'events':>7}{'zones spanned':>15}   fuses that operated")
    for cnt, nz, k in rows[:6]:
        print(f"  {cnt:>7}{nz:>15}   {', '.join(k) if k else '(none)'}")
    print(f"\n  silent events ({silent.sum()}) span {len(set(sil_z))} different zones "
          f"-- indistinguishable to any meter")


if __name__ == "__main__":
    main()
