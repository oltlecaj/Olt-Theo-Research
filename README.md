# Fault Localization and Classification Using Machine Learning Methods in Distribution Feeders

Synthetic PMU / smart-meter datasets and analysis code for fault location, zone
identification and fault-type classification on the **EPRI Ckt7** distribution
feeder (12.47 kV) under distributed-generation penetration.

All electrical simulation is done in **OpenDSS**; noise modelling, feature
engineering and machine learning are done in Python.

---

## `Final data set/` — 120 datasets

```
Final data set/{n}PMU/{d}DG/{dp}pct/results.csv
```

| dimension | values |
|---|---|
| PMU deployment | 1, 2, 3, 4, 6, 8 |
| DG penetration | 0, 1, 2, 3 units (0 / 1.6 / 3.2 / 4.8 MW ~ 0 / 30 / 61 / 91 %) |
| Smart-meter dropout | 10, 20, 50, 80, 100 % |

2000 fault events per file. Fault mix: 1400 SLG (500 wet grass, 500 dry grass,
400 bolted), 200 LLG, 300 LL, 100 3-phase. Load varies per event through a
two-layer model (global 0.2–1.1 pu, per-load 0.8–1.2).

### Columns

| group | contents |
|---|---|
| meta | `fault_id`, `fault_type`, `fault_line`, `fault_frac`, `impedance_type`, `r_ground`, `r_phase`, `load_L1`, capacitor states, `converged` |
| targets | `zone_equal` (16 equal zones), `zone` (19 original), `true_dist_km`, `lateral_run_km`, `true_path_km` |
| PMU features | 31 per PMU — phase currents/voltages, sequence components, pre/during-fault deltas in magnitude and angle |
| analytic | `d_{A}_{B}_km` two-ended distance estimate, `resid_{A}_{B}_km` off-line residual Im(d) |
| smart meters | 49 SM zones x {`nrep`, `ndark`, `frac`}, plus `sm_fired` |

`fault_line`, `fault_frac` and `chain_attach_km` are ground truth used to build
the labels — exclude them from any feature set.

---

## Modelling choices worth knowing

**Fault zones are re-segmented.** The feeder's stock 19 zones ranged 0.043 to
2.571 km (60x spread) and five were *shorter than the distance estimator's own
error* (median 27 m, MAE 72 m), making them physically unresolvable. The 16
zones in `zone_equal` are equal-length, connected, 0.495–1.104 km, and cover all
219 MV lines. Both labels are shipped.

**Fuse operation is time-based.** A fuse operates only if its TCC melt time is
shorter than the fault clearing time (0.5 s; 0.16 s on DG-path fuses per IEEE
1547). A bare `I > 2 x rating` rule ignores time and produces ~74 % phantom
operations — DG backfeed at ~5x rating needs ~2 s to melt, but the fault is
cleared in 0.5 s.

**Protection is two-level.** 48 fuses: 20 lateral + 28 sub-lateral, sized at
2.5x lateral peak load, rounded to standard EEI-NEMA T-links, with upstream
links raised where parent/child selectivity was tighter than 2:1.

**Smart meters are grouped, not raw.** Every meter behind a fuse goes dark
together, so 867 raw binary columns is the same information duplicated — and it
measurably *hurts* a tree model. Meters are aggregated into 49 protection
groups. `sm_fired` supports gating: feed the meter features only on events where
a fuse actually operated.

**Instrumentation.** IEEE C57.13 Class 0.3 CTs/VTs (CT error log-linear in
loading), IEEE C37.118 TVE 0.3 %, ANSI C12.20 Class 0.5 meters. DG is a
Caterpillar 3520 (1.6 MW / 2.0 MVA, arrangement 1586422) modelled as a voltage
source behind its subtransient impedance, with the EMF recomputed per event from
the pre-fault operating point.

---

## Headline results

16 zones, 3 DG, 50 % dropout, gated meters, out-of-fold cross-validation:

| | 4 PMU | 6 PMU | 8 PMU |
|---|---|---|---|
| zone accuracy (majority baseline 9.0 %) | 66.2 % | 69.8 % | 71.3 % |
| distance MAE | 95.6 m | 82.4 m | 71.4 m |
| distance MAE, low-impedance faults | ~26 m | ~29 m | ~26 m |
| distance MAE, high-impedance (grass) | 147 m | 122 m | 105 m |
| fault-type accuracy | 95.7 % | 96.0 % | 96.0 % |

- Learned distance estimation beats the analytic two-ended formula 2–4x, and
  **improves** with DG penetration while the formula degrades 45 %.
- Smart meters substitute for sparse PMU coverage (+8.1 pts at 1 PMU, decaying
  to +2.4 at 8) and target the zones PMUs handle worst — but one added PMU
  always beats the entire meter deployment.
- Meters help low-impedance faults (+2.5 to +3.6 pts) and *hurt* high-impedance
  ones when fed ungated, because they are silent on ~67 % of events.

---

## Reproducing

```bash
python add_fuses_2level.py        # 48 fuses, two levels, coordination check
python build_sm_zones.py          # meter -> protection-group map
python dgsweep_fault_raw.py <n>   # OpenDSS fault simulation, n = DG count
python build_complete_eq16.py     # assemble the 120 datasets
```

Analysis entry points: `final_report.py` (accuracy tables),
`sm_value_vs_pmu_count.py` (meter value vs PMU count),
`rf_feature_strength.py` (permutation importance),
`plot_zone_comparison.py` (zone maps).

Raw per-event captures and superseded dataset generations are excluded from
this repository; both are regenerable from the scripts above.

---

## Limitations

Simulation only, single feeder, and the models are cross-validated on the same
feeder they were trained on — cross-feeder generalization is untested. Results
assume an accurate network model; sensitivity to line-parameter error has not
been characterised. No hyperparameter tuning was performed, so the reported
figures are a floor rather than a ceiling.
