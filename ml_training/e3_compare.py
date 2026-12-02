"""
e3_compare.py — apply the Stage 2 pre-declared switching rule to E1 vs E3.

The rule, fixed in METHODS_RATIONALE.md before any numbers existed:

    (b) is the model of record. (c) tests whether the additional 19 channels
    (angles and per-phase deltas) carry localization information beyond the
    sequence magnitudes.

    If (c) beats (b) on ZONE ACCURACY by more than the seed-to-seed noise
    (2 x fold std), the model of record changes to (c) and the paper states
    this. Otherwise (b) stands, and (c)'s near-equality is itself the evidence
    that the compact set is sufficient.

The verdict is computed, not judged. Nothing here is discretionary.

  usage: python ml_training/e3_compare.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent


def load(fs):
    return pd.read_csv(HERE / f"e1_results_{fs}.csv")


def main():
    b, c = load("b"), load("c")
    print("=" * 78)
    print("E3 — FEATURE ABLATION: pre-declared switching rule")
    print("=" * 78)

    # ---------------- the decisive test: zone accuracy, RF
    zb = b[(b.task == "zone") & (b.model == "RF")]
    zc = c[(c.task == "zone") & (c.model == "RF")]

    print("\n[DECISIVE TEST] zone accuracy, RF, per PMU count\n")
    print(f"{'PMU':>4} {'(b) 12/PMU':>11} {'(c) 31/PMU':>11} {'gap':>9} "
          f"{'2x std':>8}  {'exceeds?':>9}")
    exceed = []
    for n in sorted(zb.n_pmu.unique()):
        gb, gc = zb[zb.n_pmu == n], zc[zc.n_pmu == n]
        ab, ac = gb.acc.mean(), gc.acc.mean()
        thr = 2 * max(gb.fold_std.mean(), gc.fold_std.mean())
        hit = (ac - ab) > thr
        exceed.append(hit)
        print(f"{n:>4} {ab:>11.4f} {ac:>11.4f} {ac-ab:>+9.4f} {thr:>8.4f}  "
              f"{'YES' if hit else 'no':>9}")

    ab, ac = zb.acc.mean(), zc.acc.mean()
    thr = 2 * max(zb.fold_std.mean(), zc.fold_std.mean())
    overall = (ac - ab) > thr

    print(f"\n{'ALL':>4} {ab:>11.4f} {ac:>11.4f} {ac-ab:>+9.4f} {thr:>8.4f}  "
          f"{'YES' if overall else 'no':>9}")
    print(f"\n     exceeded at {sum(exceed)} of {len(exceed)} PMU counts")

    print("\n" + "=" * 78)
    if overall or sum(exceed) > len(exceed) / 2:
        print("VERDICT: (c) WINS — model of record changes to feature set (c).")
        print("The additional channels carry localization information beyond the")
        print("sequence magnitudes. The paper must state the switch and the rule.")
    else:
        print("VERDICT: (b) STANDS — the compact 12-feature sequence set is retained.")
        print("(c)'s near-equality is the evidence that the additional 19 channels")
        print("carry no localization information beyond the sequence magnitudes.")
        print("This is now OUR measurement, not an inherited claim.")
    print("=" * 78)

    # ---------------- informational: the other tasks
    print("\n[INFORMATIONAL] other tasks — not part of the switching rule\n")
    for task, col, better, unit in (("fault_type", "acc", "higher", ""),
                                    ("distance", "mae", "lower", " m")):
        print(f"  {task}:")
        print(f"  {'PMU':>4} {'model':>5} {'(b)':>9} {'(c)':>9} {'delta':>9}")
        for model in (["RF", "SVM"] if task == "fault_type" else ["RF", "HGB", "SVR"]):
            tb = b[(b.task == task) & (b.model == model)]
            tc = c[(c.task == task) & (c.model == model)]
            for n in sorted(tb.n_pmu.unique()):
                vb = tb[tb.n_pmu == n][col].mean()
                vc = tc[tc.n_pmu == n][col].mean()
                print(f"  {n:>4} {model:>5} {vb:>9.4f} {vc:>9.4f} {vc-vb:>+9.4f}{unit}")
            print()

    # ---------------- the E0 angle-dependence finding
    print("=" * 78)
    print("E0 FOLLOW-UP: does SVM depend on the angle features more than RF?")
    print("=" * 78)
    print(f"\n{'PMU':>4} {'RF (b)':>8} {'RF (c)':>8} {'RF gain':>8} | "
          f"{'SVM (b)':>8} {'SVM (c)':>8} {'SVM gain':>9}")
    for n in sorted(zb.n_pmu.unique()):
        row = [n]
        for model in ("RF", "SVM"):
            fb = b[(b.task == "fault_type") & (b.model == model) & (b.n_pmu == n)].acc.mean()
            fc = c[(c.task == "fault_type") & (c.model == model) & (c.n_pmu == n)].acc.mean()
            row += [fb, fc, fc - fb]
        print(f"{row[0]:>4} {row[1]:>8.4f} {row[2]:>8.4f} {row[3]:>+8.4f} | "
              f"{row[4]:>8.4f} {row[5]:>8.4f} {row[6]:>+9.4f}")

    rf_gain = (c[(c.task == "fault_type") & (c.model == "RF")].acc.mean()
               - b[(b.task == "fault_type") & (b.model == "RF")].acc.mean())
    sv_gain = (c[(c.task == "fault_type") & (c.model == "SVM")].acc.mean()
               - b[(b.task == "fault_type") & (b.model == "SVM")].acc.mean())
    print(f"\n  mean gain from the extra channels:  RF {rf_gain:+.4f}   SVM {sv_gain:+.4f}")
    if sv_gain > 3 * abs(rf_gain):
        print(f"  CONFIRMED — SVM gains {sv_gain/max(abs(rf_gain),1e-9):.0f}x what RF does.")
        print("  Kernel methods need the phase geometry made explicit; trees build it")
        print("  from per-phase magnitude thresholds. Same story as the sin/cos encoding.")
    else:
        print("  NOT confirmed at E1 scale — the E0 observation does not generalize.")


if __name__ == "__main__":
    main()
