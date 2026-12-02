# Setup reference (action plan step 1)

*Compiled 2026-12-01 from code and data, not from the draft. Where the 2026-09-08 draft
disagrees, the draft is wrong; see "Draft corrections" at the end. Numbers for the paper
still come only from `CANONICAL_NUMBERS.md`.*

## Feeder and DER

| item | value | source |
|---|---|---|
| feeder | EPRI Ckt7, 12.47 kV, 1,255 buses, 867 customer meters | README |
| load model | Load_i = base_i · L1 · L2,i; L1 ~ U(0.2, 1.1) per event, L2,i ~ U(0.8, 1.2) per customer | `advanced_pmu_fault_simulation.py:69-70` |
| DER | 1.6 MW / 2.0 MVA synchronous (Cat 3520), X''d = 0.0180 Ω (0.156 pu on 480 V), 5.75 % step-up | `dgsweep.py:24-30` |
| DER sites (n DG uses the first n) | DG1 bus 181991, DG2 181935, DG3 181980 | `dgsweep.py:31` |
| DER trunk joins (km from PMU2) | 1.900 / 1.686 / 1.484, i.e. all between PMU5 (1.336) and PMU8 (2.025) | `der_sites.csv` |
| penetration | 0 / 30 / 61 / 91 % of feeder peak | CANONICAL_NUMBERS |

## PMU sites

Dataset labels (`PMU2` etc.) are the labels used everywhere in code and data. Trunk =
PMU2→PMU11 path. CT ratings are the no-DG ratings in `ct_ratings_nodg.csv`; the Final data
set uses them (`build_final_datasets.py` imports `build_pmu_2_4_8_11_nodg`, which patches
`fs.CT_RATINGS` from that file). The `CT_RATINGS` dict inside
`advanced_pmu_fault_simulation.py:88` (PMU2 = 1500 A …) is **not** what the data used.

| PMU | line | on trunk | km from sub | trunk join km | peak A | CT | in deployments |
|---|---|---|---|---|---|---|---|
| PMU2 | 298366 | yes | 0.670 | 0.159 | 297.8 | 600:5 | 1, 2, 3, 4, 6, 8 |
| PMU4 | 157152 | yes | 1.398 | 0.887 | 234.3 | 400:5 | 4, 6, 8 |
| PMU5 | 157168 | yes | 1.847 | 1.336 | 223.3 | 400:5 | 6, 8 |
| PMU8 | 175060 | yes | 2.536 | 2.025 | 55.5 | 100:5 | 3, 4, 6, 8 |
| PMU9 | 175064 | yes | 2.960 | 2.449 | 28.6 | 50:5 | 8 |
| PMU11 | 175087 | yes | 3.283 | 2.773 | 22.6 | 50:5 | 2, 3, 4, 6, 8 |
| PMU17 | 262345 | no | 2.826 | 1.843 | 34.7 | 50:5 | 8 |
| PMU18 | 174952 | no | 2.906 | 1.843 | 29.1 | 50:5 | 6, 8 |

Deployments are nested: 1 = {2}; 2 = {2, 11}; 3 = {2, 8, 11}; 4 = {2, 4, 8, 11};
6 = {2, 4, 5, 8, 11, 18}; 8 = {2, 4, 5, 8, 9, 11, 17, 18}. **There is no 7-PMU
configuration.** The 19 candidate sites and their electrical distances are in
`pmu_candidates.csv` / `pmu_electrical_distance.csv`.

Two-ended chain pairs (analytic baseline), from `build_final_datasets.py:37-44`:
4 PMU: 2-4, 4-8, 8-11 · 6 PMU: 2-4, 4-5, 5-8, 8-11 · 8 PMU: 2-4, 4-5, 5-8, 8-9, 9-11.

## Measurement noise

CT: IEEE C57.13 Class 0.3, magnitude bound 0.3 % · (1 − log10 max(p, 0.1)), p = I/I_rated;
angle bound scales from 15 arcmin. VT: Class 0.3. PMU: C37.118.1 / 60255-118-1 TVE 0.3 %
split equally between magnitude and angle. Smart meters: ANSI C12.20 Class 0.5.
(`advanced_pmu_fault_simulation.py:76-98`.) Noise seed 10000.

## Fault events

2,000 per configuration; the **same 2,000 faults** (same fault_id, line, position, type,
resistance) in every PMU × DG configuration, so DG and PMU comparisons are paired.

| impedance | R | families | events |
|---|---|---|---|
| bolted | 0.5 Ω to ground | SLG, LLG | 450 |
| arc | 2 Ω phase-phase | LL, 3φ | 400 |
| wet grass | 144 Ω to ground | SLG, LLG | 575 |
| dry grass | 288 Ω to ground | SLG, LLG | 575 |

Families: SLG 1,400 (A/B/C ≈ 467 each), LL 300, LLG 200, 3φ 100; 10 fault-type classes.
29.7 % of faults are on the trunk chain, the rest on laterals.

## Zones

16 equal-length connected zones (`zone_equal`, 0.495–1.104 km), 54–181 events each,
majority baseline 9.05 %. **Zone 16 = exactly the 139 events with no distance label**
(7 fault lines; no `chain_attach_km`, so no bounding PMU pair). The RF classifies it ~100 % correctly, so it lifts
headline accuracy: 6 PMU / 3 DG is 67.5 % with it and 65.0 % without
(`acc_excl_z16` in `e12_summary.csv`). Report both, or state it.

## Protocol and metrics

| item | value |
|---|---|
| split | 5-fold out-of-fold CV; StratifiedKFold on the class label (zone, fault type), shuffled KFold (distance) |
| repeats | seeds 42–51 (10), mean ± seed std |
| tuning | once on the designated config, frozen (`frozen_params.json`, E0); never per config |
| features | set (b): 12 sequence features/PMU for zone & distance; all 31/PMU for fault type (post-hoc, disclosed) |
| models | RF zone & fault type; HGB distance; SVM baseline |
| zone metrics | accuracy, top-3, macro-F1, accuracy excl. zone 16, SLG accuracy by resistance |
| distance metrics | MAE, median, p90, relative MAE; target = distance from the near PMU of the bounding pair (`true_dist_km`, 1,861 events) |
| analytic baseline | Za = (Va − Vb + Zt·Ib)/(Ia + Ib), positive sequence, d from Im(Za) |
| E13 distance | measured from PMU2 along the path (`chain_attach_km + lateral_run_km`), **not comparable to E12 MAE**; label it |
| environment | Python 3.12.10, sklearn 1.9.1, numpy 2.5.4, pandas 3.1.0 (`e12_env.json`) |

## Draft corrections (PAPER_DRAFT_2026-09-08)

1. Abstract and contributions: 78/85/88 % and 66.2/69.8/71.3 % → 60.6/67.5/69.0 %; "7 PMU" → 8; "19 zones" → 16; conformal sentence cut; MAE 140–190 m → 93/80/73 m.
2. Sec. III-A: L2 range is 0.8–1.2, not 0.2–1.1.
3. Sec. III-B: PMU table uses a different numbering (paper PMU16 = dataset PMU2, PMU13 = PMU4, PMU11 = PMU5, PMU8 = PMU8, PMU5 = PMU9, PMU3 = PMU11, PMU17 = PMU17), omits PMU18 (line 174952), and its deployment column is wrong. Replace with the table above.
4. Sec. III-B: "16 candidate monitored line sections" → 19 recorded sites; "greedy forward selection maximizing zone accuracy" needs checking against how the sets were actually chosen; in any case do not call it optimal.
5. Sec. III-B has a duplicate heading; Sec. III-D says zones are 0.4 km and "each PMU served one zone" (both wrong).
6. Contribution 4 (CT-saturation recovery) has no supporting experiment yet; cut unless the raws arrive.
