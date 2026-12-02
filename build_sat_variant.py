"""
build_sat_variant.py
====================
Rebuild ONE dataset (8 PMU / 3 DG / 50% dropout) with the CT saturation model
enabled, so it can be compared against the shipped baseline.

Saturation is applied as a BIAS, not as extra scatter:
  * magnitude reads LOW by E once past K x rated
  * angle reads EARLY by ANG degrees
because a saturated CT is systematically wrong, not randomly wrong.

Reads the same raw phasors as the shipped build - no OpenDSS re-simulation.
Writes to Final_data_set_SAT/ ; the shipped dataset is not touched.
"""
import os
import numpy as np
import advanced_pmu_fault_simulation as fs
import build_pmu_2_4_8_11_nodg as B
import build_complete_eq16 as C
from add_path_distance import topology, make_lateral_run

NPMU, NDG, DROP = 8, 3, 50
SAT = {"K": 3.0, "E": 0.10, "ANG": 20.0}
OUTDIR = os.path.join(C.ROOT, "Final_data_set_SAT")

if __name__ == "__main__":
    print(f"CT ratings in use: "
          f"{ {k: fs.CT_RATINGS[k] for k in ['PMU2','PMU4','PMU8','PMU9']} }")
    print(f"saturation: K={SAT['K']}x rated, mag -{SAT['E']*100:.0f}%, "
          f"ang +{SAT['ANG']:.0f}deg\n")

    lz = C.equal_zone_map()
    B.TARGET = sorted({p for l, _ in C.PMU_SETS.values() for p in l},
                      key=lambda s: int(s[3:]))
    B.PAIRS = sorted({pr for _, prs in C.PMU_SETS.values() for pr in prs})
    geom = B.build_geometry()
    _m, _p, _k, _c = topology()
    RUN_FN = make_lateral_run(_m, _p, _k, _c)

    C.OUT = OUTDIR
    fs.CT_SAT = SAT
    p = C.prep(NPMU, NDG, geom, RUN_FN, lz)
    rows, ncol = C.write(p, NPMU, NDG, DROP)
    fs.CT_SAT = None
    print(f"\nDONE - {rows} rows x {ncol} cols -> "
          f"{os.path.join(OUTDIR, f'{NPMU}PMU', f'{NDG}DG', f'{DROP:03d}pct')}")
