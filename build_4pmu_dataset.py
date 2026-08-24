"""
build_4pmu_dataset.py
=====================
Custom reduced dataset built by reprocessing the v2 raw phasor files
(no OpenDSS re-run). Per user request:

  * Only PMU1, PMU5, PMU8, PMU17
  * ADD per-phase current angle deltas (dIa_ang, dIb_ang, dIc_ang) =
    wrap180(angle_fault - angle_pre) on the noisy phasors
  * REMOVE all PMU voltage features (Va..V2, dV*) -- currents only
  * Smart-meter voltage + delta kept, with 50% dropout (Faulty) / none (Clean)
  * Same CT log-linear + TVE noise model and seeds as the main v2 datasets

Feature columns per PMU (18, current-only):
  Ia Ib Ic  dIa dIb dIc  dIa_ang dIb_ang dIc_ang
  I0 I1 I2  dI0_mag dI0_ang dI1_mag dI1_ang dI2_mag dI2_ang

Output:
  PMU_dataset_v2/Custom_4PMU/Faulty/results.csv   (50% SM dropout)
  PMU_dataset_v2/Custom_4PMU/Clean/results.csv    (no dropout)
"""

import os
import numpy as np
import pandas as pd
import advanced_pmu_fault_simulation as fs   # reuse noise model + constants

TARGET_PMUS = ["PMU1", "PMU5", "PMU8", "PMU17"]
BASE = r"C:\EPRI_Ckt7_DER_Project\Realistic_Simulation\PMU_dataset_v2"
OUT  = os.path.join(BASE, "Custom_4PMU")

CUR_SUFFIXES = [
    "Ia", "Ib", "Ic", "dIa", "dIb", "dIc",
    "dIa_ang", "dIb_ang", "dIc_ang",
    "I0", "I1", "I2",
    "dI0_mag", "dI0_ang", "dI1_mag", "dI1_ang", "dI2_mag", "dI2_ang",
]

FAULT_NOISE_SEED = 10000     # matches advanced_pmu_fault_simulation.py
CLEAN_NOISE_SEED = 2025000   # matches advanced_pmu_normal_operations.py


def _num(df, col):
    return pd.to_numeric(df[col], errors="coerce").values.astype(float)


def _wrap180(x):
    return (x + 180.0) % 360.0 - 180.0


def compute_current_features(raw, pmu_labels, sm_ids):
    a   = fs._A_OP
    out = pd.DataFrame(index=raw.index)

    for lbl in pmu_labels:
        def ph(prefix, name):
            m = _num(raw, f"{prefix}_{lbl}_{name}")
            g = _num(raw, f"{prefix}_{lbl}_{name}_ang")
            return m, g, m * np.exp(1j * np.radians(g))

        ia_f, ga_f, Ia_f = ph("flt", "Ia"); ia_p, ga_p, Ia_p = ph("pre", "Ia")
        ib_f, gb_f, Ib_f = ph("flt", "Ib"); ib_p, gb_p, Ib_p = ph("pre", "Ib")
        ic_f, gc_f, Ic_f = ph("flt", "Ic"); ic_p, gc_p, Ic_p = ph("pre", "Ic")

        out[f"{lbl}_Ia"]  = ia_f
        out[f"{lbl}_Ib"]  = ib_f
        out[f"{lbl}_Ic"]  = ic_f
        out[f"{lbl}_dIa"] = ia_f - ia_p
        out[f"{lbl}_dIb"] = ib_f - ib_p
        out[f"{lbl}_dIc"] = ic_f - ic_p
        out[f"{lbl}_dIa_ang"] = _wrap180(ga_f - ga_p)
        out[f"{lbl}_dIb_ang"] = _wrap180(gb_f - gb_p)
        out[f"{lbl}_dIc_ang"] = _wrap180(gc_f - gc_p)

        out[f"{lbl}_I0"] = np.abs((Ia_f + Ib_f + Ic_f) / 3)
        out[f"{lbl}_I1"] = np.abs((Ia_f + a * Ib_f + a**2 * Ic_f) / 3)
        out[f"{lbl}_I2"] = np.abs((Ia_f + a**2 * Ib_f + a * Ic_f) / 3)

        dIa, dIb, dIc = Ia_f - Ia_p, Ib_f - Ib_p, Ic_f - Ic_p
        dI0 = (dIa + dIb + dIc) / 3
        dI1 = (dIa + a * dIb + a**2 * dIc) / 3
        dI2 = (dIa + a**2 * dIb + a * dIc) / 3
        out[f"{lbl}_dI0_mag"] = np.abs(dI0); out[f"{lbl}_dI0_ang"] = np.degrees(np.angle(dI0))
        out[f"{lbl}_dI1_mag"] = np.abs(dI1); out[f"{lbl}_dI1_ang"] = np.degrees(np.angle(dI1))
        out[f"{lbl}_dI2_mag"] = np.abs(dI2); out[f"{lbl}_dI2_ang"] = np.degrees(np.angle(dI2))

    for sid in sm_ids:
        v_f = _num(raw, f"flt_{sid}")
        v_p = _num(raw, f"pre_{sid}")
        out[f"{sid}_V"]  = v_f
        out[f"{sid}_dV"] = v_f - v_p

    return out


def build(branch, raw_path, noise_seed, dropout_rate):
    print(f"\n=== {branch} ===")
    raw = pd.read_csv(raw_path, low_memory=False)
    print(f"  raw: {len(raw)} rows x {len(raw.columns)} cols")

    all_labels = [lbl for lbl, _ in fs.PMU_LINES]        # all 19 (noise needs full order)
    sm_ids = [c[4:] for c in raw.columns if c.startswith("pre_SM")]
    # Meta = every column that is not a pre_/flt_ phasor (handles fault_id vs sample_id)
    meta_cols = [c for c in raw.columns if not (c.startswith("pre_") or c.startswith("flt_"))]
    print(f"  smart meters: {len(sm_ids)}   meta cols: {len(meta_cols)}")

    # Noise: reuse the exact v2 model + seed so the 4 PMUs' current noise
    # matches the main dataset; returns rng for the dropout draw.
    noisy, rng = fs.apply_noise_to_raw(raw, all_labels, sm_ids, noise_seed)
    feats = compute_current_features(noisy, TARGET_PMUS, sm_ids)

    if dropout_rate > 0:
        feats = fs.apply_sm_dropout(feats, sm_ids, dropout_rate, rng)
        drop_seen = feats[f"{sm_ids[0]}_V"].isna().mean()
        print(f"  applied {dropout_rate:.0%} SM dropout")

    pmu_cols = [f"{lbl}_{s}" for lbl in TARGET_PMUS for s in CUR_SUFFIXES]
    sm_cols  = [c for sid in sm_ids for c in (f"{sid}_V", f"{sid}_dV")]
    out_cols = meta_cols + pmu_cols + sm_cols

    meta = raw[meta_cols].reset_index(drop=True)
    full = pd.concat([meta, feats.reset_index(drop=True)], axis=1)[out_cols]

    dst_dir = os.path.join(OUT, branch)
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, "results.csv")
    full.to_csv(dst, index=False)
    kb = os.path.getsize(dst) // 1024
    print(f"  -> {dst}")
    print(f"     {len(full)} rows x {len(out_cols)} cols  "
          f"({len(meta_cols)} meta + {len(pmu_cols)} PMU + {len(sm_cols)} SM)  {kb:,} KB")


if __name__ == "__main__":
    build("Clean",
          os.path.join(BASE, "Clean", "raw", "results.csv"),
          CLEAN_NOISE_SEED, dropout_rate=0.0)
    build("Faulty",
          os.path.join(BASE, "Faulty", "raw", "results.csv"),
          FAULT_NOISE_SEED, dropout_rate=0.50)
    print("\nDONE")
