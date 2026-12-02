"""
ckt7_data.py — loader for the EPRI Ckt7 Final data set.

Implements the decisions recorded in METHODS_RATIONALE.md:

  Stage 1  targets are zone_equal (16), true_dist_km, fault_type (10)
  Stage 2  whitelist feature selection over ^PMU\\d+_, with a 31 x n_pmu
           count assertion; four-bin column classification; feature sets
           (b) primary and (c) ablation
  Stage 3  one file = one experiment; distance drops its 139 null rows
           (task-only); 5-fold stratified CV lives in the caller
  Stage 4  two feature matrices — raw for trees, sin/cos-encoded for
           kernel methods (encoding is stateless, so it may sit outside
           the CV loop); everything stateful belongs in a Pipeline
  Stage 5  fault family / impedance cuts exposed for conditional reporting
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
ROOT = REPO / "Realistic_Simulation" / "PMU_dataset_v2" / "Final data set"

PMU_COL = re.compile(r"^PMU(\d+)_")
FEATS_PER_PMU = 31

# ---------------------------------------------------------------- bins (Stage 2)

TARGETS = {"zone", "zone_equal", "true_dist_km", "true_path_km",
           "lateral_run_km", "fault_line", "fault_frac", "fault_type"}

SIM_BOOKKEEPING = {"r_ground", "r_phase", "impedance_type", "converged",
                   "chain_attach_km", "fault_on_chain", "fault_id"}

BASELINE_COL = re.compile(r"^(d|resid)_PMU\d+_PMU\d+_km$")   # bin 4 — reserved comparator

# Stage 2 repair: the inherited guard used "SM_", which does not match the
# lowercase meter columns in this dataset.
BANNED_PREFIXES = ("true_dist", "true_path", "lateral_run", "d_PMU", "resid_PMU",
                   "chain_attach", "fault_frac", "fault_line", "fault_on_chain",
                   "fault_id", "zone", "fault_type", "impedance_type", "r_ground",
                   "r_phase", "load_", "cap_", "converged", "smz_", "sm_fired")

# ---------------------------------------------------------------- feature sets

SEQ_12 = ["V0", "V1", "V2", "I0", "I1", "I2",
          "dV0_mag", "dV1_mag", "dV2_mag", "dI0_mag", "dI1_mag", "dI2_mag"]
PER_PHASE_6 = ["Ia", "Ib", "Ic", "Va", "Vb", "Vc"]


def config_path(n_pmu: int, n_dg: int, pct: int) -> Path:
    return ROOT / f"{n_pmu}PMU" / f"{n_dg}DG" / f"{pct:03d}pct" / "results.csv"


def load_config(n_pmu: int, n_dg: int, pct: int) -> pd.DataFrame:
    """Load one config. One file is one experiment — never concatenate these."""
    df = pd.read_csv(config_path(n_pmu, n_dg, pct), low_memory=False)
    df = df[df["converged"] == True].reset_index(drop=True)   # noqa: E712
    return df.assign(fault_family=df["fault_type"].map(_family)).copy()


def _family(s: str) -> str:
    if s.startswith("SLG"):
        return "SLG"
    if s.startswith("LLG"):
        return "LLG"
    if s.startswith("LL"):
        return "LL"
    return "3PH"


def pmu_ids(df: pd.DataFrame) -> list[int]:
    return sorted({int(m.group(1)) for c in df.columns if (m := PMU_COL.match(c))})


def admitted_columns(df: pd.DataFrame, n_pmu: int) -> list[str]:
    """
    Whitelist over the PMU namespace, plus the Stage 2 count assertion.

    The whitelist is the protection; the banned-prefix check is an assertion
    that has never fired and structurally cannot. The count assertion guards
    the documented fragility: a future column named e.g. PMU2_PMU4_d_km would
    match the pattern and silently become a feature.
    """
    cols = [c for c in df.columns if PMU_COL.match(c)]

    leaked = [c for c in cols if c.startswith(BANNED_PREFIXES)]
    if leaked:
        raise RuntimeError(f"LEAKAGE: banned columns admitted: {leaked}")

    expected = FEATS_PER_PMU * n_pmu
    if len(cols) != expected:
        raise RuntimeError(
            f"column-count guard: admitted {len(cols)}, expected {expected} "
            f"({FEATS_PER_PMU} x {n_pmu} PMU). A column may have been added or renamed."
        )
    return cols


def feature_columns(df: pd.DataFrame, n_pmu: int, feature_set: str, task: str) -> list[str]:
    """
    feature_set 'b' — the model of record:
        zone, distance -> 12 sequence features per PMU
        fault_type     -> all 31 per PMU   [POST-HOC REFINEMENT, 2026-08-24]
    feature_set 'c' — the pre-declared ablation:
        all 31 per PMU, every task

    POST-HOC REFINEMENT (recorded, not hidden). Fault type originally took
    12 sequence + 6 per-phase = 18 per PMU, on the Stage 2 principle that
    *phase identity requires phase-resolved channels*. E3 showed the current-
    angle channels are also phase-resolved and carry real information: RF
    +0.012 and SVM +0.125 at every PMU count. Extending fault type to the full
    31 therefore follows the existing principle rather than introducing a new
    one — but the change was made AFTER seeing results, and the pre-declared
    switching rule covered ZONE ONLY. It is labelled as post-hoc wherever
    reported. Zone and distance are untouched: (b) stands there by the rule.
    """
    admitted = set(admitted_columns(df, n_pmu))
    ids = pmu_ids(df)

    if feature_set == "c":
        return [c for c in df.columns if c in admitted]

    if feature_set != "b":
        raise ValueError(f"unknown feature_set {feature_set!r}; use 'b' or 'c'")

    if task == "fault_type":                       # post-hoc refinement
        return [c for c in df.columns if c in admitted]

    cols = [f"PMU{i}_{q}" for i in ids for q in SEQ_12]

    missing = [c for c in cols if c not in admitted]
    if missing:
        raise RuntimeError(f"feature set 'b' expects columns absent from data: {missing}")
    return cols


METER_COL = re.compile(r"^smz_")


def meter_columns(df: pd.DataFrame) -> list[str]:
    """
    Stage 6 (E5) only — not admitted by default, headline models are PMU-only.

    Stage 2 decision: widen the whitelist EXPLICITLY to ^(PMU\\d+_|smz_) plus
    sm_fired. Never widen to "everything except BANNED" — that converts a
    fail-closed design into a fail-open one.

    Note these columns contain NaN (5,569 in smz_*_frac), so imputation becomes
    live here and must sit inside the Pipeline.
    """
    cols = [c for c in df.columns if METER_COL.match(c)]
    if "sm_fired" in df.columns:
        cols.append("sm_fired")
    return cols


def gate_meters(X: np.ndarray, meter_idx: list[int], fired: np.ndarray) -> np.ndarray:
    """
    Gated variant: meter features are supplied only on events where a fuse
    actually operated. On events with sm_fired == 0 the meter block is zeroed,
    so the model sees PMU features alone.

    Prior work's diagnosis (unverified) was that meters are silent on ~67% of
    events and that feeding them ungated hurts high-impedance faults. This
    tests it directly.
    """
    Xg = X.copy()
    Xg[np.ix_(~fired.astype(bool), meter_idx)] = 0.0
    return Xg


# ---------------------------------------------------------------- matrices (Stage 4)

def encode_angles(X: np.ndarray, cols: list[str]) -> np.ndarray:
    """
    Map each *_ang column to [sin, cos] so the RBF kernel sees +179 and -179
    as adjacent rather than maximally distant.

    Stateless — nothing is learned across rows — so this may sit outside the
    CV loop without leaking. Trees do not need it and do not receive it.
    A no-op for feature set 'b', which contains no angle columns.
    """
    ang = [k for k, c in enumerate(cols) if c.endswith("_ang")]
    if not ang:
        return X
    other = [k for k in range(len(cols)) if k not in ang]
    rad = np.deg2rad(X[:, ang])
    return np.hstack([X[:, other], np.sin(rad), np.cos(rad)]).astype(np.float32)


def matrices(df: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return (X_tree, X_kernel). Trees get raw; kernel methods get angle-encoded."""
    X = df[cols].to_numpy(dtype=np.float32)
    return X, encode_angles(X, cols)


# ---------------------------------------------------------------- task assembly

def task_data(df: pd.DataFrame, n_pmu: int, task: str, feature_set: str = "b"):
    """
    Returns dict with X_tree, X_kernel, y, cols, and the conditional-reporting
    cuts (fault_family, impedance_type) aligned to the rows actually used.

    Distance drops its null rows here and only here — Stage 1 decision: those
    139 events keep their zone and fault_type labels.
    """
    cols = feature_columns(df, n_pmu, feature_set, task)

    if task == "zone":
        mask = np.ones(len(df), dtype=bool)
        y = df.loc[mask, "zone_equal"].to_numpy()
    elif task == "fault_type":
        mask = np.ones(len(df), dtype=bool)
        y = df.loc[mask, "fault_type"].astype(str).to_numpy()
    elif task == "distance":
        mask = df["true_dist_km"].notna().to_numpy()
        if mask.sum() == 0:
            raise RuntimeError(
                f"no distance labels at {n_pmu}PMU — expected; the distance "
                f"curve is five points (2/3/4/6/8), see Stage 3."
            )
        y = df.loc[mask, "true_dist_km"].to_numpy(dtype=float)
    else:
        raise ValueError(f"unknown task {task!r}")

    sub = df.loc[mask]
    X_tree, X_kernel = matrices(sub, cols)
    return {
        "X_tree": X_tree,
        "X_kernel": X_kernel,
        "y": y,
        "cols": cols,
        "n_used": int(mask.sum()),
        "n_total": len(df),
        "family": sub["fault_family"].to_numpy(),
        "impedance": sub["impedance_type"].to_numpy(),
    }


def majority_baseline(y) -> float:
    return float(pd.Series(y).value_counts(normalize=True).max())
