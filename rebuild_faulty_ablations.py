"""
rebuild_faulty_ablations.py
===========================
Rebuild the Faulty clean + 19..01 ablation datasets from the already-saved
corrected raw phasors (Faulty/raw/results.csv), WITHOUT re-running OpenDSS.
Used after the fault sim's raw+clean saved but the ablation write failed on
a locked file. Reproduces exactly what the sim would have written (same
noise model + seed 10000 + 10% SM dropout). Locked files are skipped with a
clear message so they can be finished once unlocked.
"""
import os
import numpy as np
import pandas as pd
import advanced_pmu_fault_simulation as fs

BASE = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2\Faulty"

def main():
    raw = pd.read_csv(os.path.join(BASE, "raw", "results.csv"), low_memory=False)
    pmu_labels = [lbl for lbl, _ in fs.PMU_LINES]
    sm_ids    = [c[4:] for c in raw.columns if c.startswith("pre_SM")]
    meta_cols = [c for c in raw.columns if not (c.startswith("pre_") or c.startswith("flt_"))]
    meta_df   = raw[meta_cols]
    print(f"raw: {len(raw)} rows  |  {len(pmu_labels)} PMUs  |  {len(sm_ids)} SMs")

    # clean (no-noise) features -- already saved by the sim, rewrite if unlocked
    clean_feats = fs.compute_features(raw, pmu_labels, sm_ids)
    feat_cols   = [f"{l}_{s}" for l in pmu_labels for s in fs._FEAT_SUFFIXES]
    sm_feat     = [c for sid in sm_ids for c in (f"{sid}_V", f"{sid}_dV")]

    # degraded (noise + 10% dropout), identical seed to the sim
    seed = int(round(fs.DROPOUT_RATE * 100)) * 1000   # 10000
    noisy, rng = fs.apply_noise_to_raw(raw, pmu_labels, sm_ids, seed)
    deg = fs.compute_features(noisy, pmu_labels, sm_ids)
    deg = fs.apply_sm_dropout(deg, sm_ids, fs.DROPOUT_RATE, rng)
    deg_full = pd.concat([meta_df, deg], axis=1)
    print(f"noise + {fs.DROPOUT_RATE:.0%} dropout applied (seed={seed})")

    locked = []
    def write(path, df):
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            df.to_csv(path, index=False)
            print(f"  wrote {os.path.relpath(path, BASE)}")
        except PermissionError:
            locked.append(path)
            print(f"  LOCKED, skipped: {os.path.relpath(path, BASE)}")

    # clean
    clean_out = pd.concat([meta_df, clean_feats], axis=1)[meta_cols + feat_cols]
    write(os.path.join(BASE, "clean", "results.csv"), clean_out)

    # ablations 19..01
    for n in range(fs.N_PMUS, 0, -1):
        active = pmu_labels[:n]
        cols = meta_cols + [f"{l}_{s}" for l in active for s in fs._FEAT_SUFFIXES] + sm_feat
        write(os.path.join(BASE, f"{n:02d}_PMUs", "results.csv"), deg_full[cols])

    if locked:
        print(f"\n{len(locked)} file(s) still locked -- close them and re-run:")
        for p in locked:
            print(f"   {p}")
    else:
        print("\nAll Faulty datasets rebuilt.")

if __name__ == "__main__":
    main()
