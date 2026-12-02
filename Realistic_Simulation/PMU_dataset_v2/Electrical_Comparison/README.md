# 7-PMU deployment datasets: electrical vs baseline vs topology (no smart meters)

Each file has 2000 fault events on EPRI Ckt7. All three deployments use the **same events**, loads, capacitor states, DER and noise model. Only the PMU locations differ. There is one file per DER level (0–3 DG units). Smart meters were removed from the study, so there are no meter features and no dropout variants.

```
datasets/electrical_loaded/results_electrical_loaded_7PMU_{0,1,2,3}DG.csv   E1..E7, loaded feeder only  <- MAIN electrical version
datasets/electrical/results_electrical_7PMU_{0,1,2,3}DG.csv   E1..E7  (first version, E7 on an unloaded stub)
datasets/baseline/results_baseline_7PMU_{0,1,2,3}DG.csv       PMU2,4,5,8,9,11,17
datasets/topology/results_topology_7PMU_{0,1,2,3}DG.csv       T1..T7  (branch buses)
```

Row `i` is the same fault event in every file. `fault_id` matches across files.

## Columns

| Group | Columns | Use |
|---|---|---|
| Meta / labels | `fault_id, fault_type, fault_line, fault_frac, zone, impedance_type, r_ground, r_phase, load_L1, cap_*, chain_attach_km, fault_on_chain, converged` | **not features** |
| Zone target | `zone_equal` (16 equal-length zones, identical in all deployments) | classification target |
| Type target | `fault_type` (SLG / LLG / LL / 3PH) | classification target |
| Distance targets | `sub_dist_km` = conductor distance from the substation to the fault (**same for all deployments, use this to compare**); `true_dist_km` = distance from the upstream PMU of the fault's section (depends on the deployment); `lateral_run_km`, `true_path_km` | regression targets, **not features** |
| PMU features | 31 per PMU: `{label}_*` (phase magnitudes, sequence components, pre/during-fault deltas) | features |
| Analytic features | `d_{A}_{B}_km` (two-ended distance estimate), `resid_{A}_{B}_km` (off-line residual) per adjacent PMU pair. NaN when the fault is outside that section | features |

Electrical files: 248 columns (7×31 PMU, 6 pairs). Baseline: 246 (5 pairs). Topology: 248 (6 pairs).

Columns to exclude from the feature set (same list as the earlier studies): `fault_id, fault_type, fault_line, fault_frac, zone, impedance_type, r_ground, r_phase, load_L1, cap_*, chain_attach_km, fault_on_chain, converged, true_dist_km, lateral_run_km, true_path_km, sub_dist_km, zone_equal`.

## Electrical deployment, loaded feeder (MAIN version: `electrical_loaded`)

The rule is the same as the first version below, except that branches carrying no load are removed before measuring impedance. An arm's end is the remaining bus with the highest |Z1| from the junction. This changes only E7. Instead of the unloaded stub (158676), it moves to **bus 181894, line 174957**, 3.05 km from the substation, on arm B's loaded branch (zones 7 and 4). It is 0.386 Ω from the junction and carries about 5.6 A peak load (50:5 CT). E1–E6 are on the same lines as the first version, and their feature columns are identical. The analytic pairs are the same.

E7 sits at the end of a branch, so its fault current only rises for faults beyond it: 19 events, all in zone 4. Its value is its load current before the fault and its voltage at the far end of the loaded branch.

## Electrical deployment, first version (`electrical`, E7 on the unloaded stub)

The feeder is an upside-down T: a stem from the substation to junction bus 181918, then arm A and arm B. PMUs sit at equal steps of cumulative |Z1|. The stem is measured from the substation and the arms from the junction.

| PMU | Where | Bus | Line | km from sub |
|---|---|---|---|---:|
| E1 | substation | 318412 | 333 | 0.00 |
| E2 | stem 1/3 | 165451 | 157119 | 1.14 |
| E3 | stem 2/3 | 165495 | 282435 | 1.56 |
| E4 | junction | 181918 | 174983 | 2.35 |
| E5 | arm A 1/2 | 182023 | 175091 | 3.33 |
| E6 | arm A end | 182162 | 182916 | 4.04 |
| E7 | arm B end | 158676 | 174945 | 3.36 |

Analytic pairs: E1-E2, E2-E3, E3-E4, E4-E5, E5-E6, E4-E7. The 7 faults on the short segment between E4 and the junction belong to both E4-E5 and E4-E7, so both `d_` columns are filled for them.

**Note on E7:** it monitors a 575 m dead-end stub with no load beyond it, so its pre-fault current is 0 A. Its current channels only carry information for faults on that stub. Its voltage channels are normal.

Placement details: `Electrical_PMU_Deployment/electrical_deployment.csv` and `electrical_deployment_7pmu.png`.
Build log, with consistency checks: `log_build.txt`.
