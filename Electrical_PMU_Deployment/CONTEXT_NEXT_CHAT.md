# Context for the next chat: Electrically separated PMU deployment vs. baseline

**Read this whole file before writing any code.** It is the hand-off from a chat that ran out of
context. Project root: `C:/EPRI_Ckt7_DER_Project`. Repo: `github.com/olecaj4-arch/Olt-Theo-Research`,
branch **`topology-pmu-deployment`** (stay on it; the user wants `main` kept uncluttered).

A parallel study (topology-based deployment) has its own hand-off at
`Topology_PMU_Deployment/CONTEXT_NEXT_CHAT.md`. It shares the same frozen pipeline described here.

---

## 1. Goal

Build a third PMU deployment, placed by **equal electrical (impedance) spacing**. Run the **full
fault-injection pipeline** on it, extract **exactly the same features**, and compare its fault-zone,
fault-type, and fault-distance performance against the **baseline** (and against the topology
deployment if that study has run).

## 1b. ALREADY DONE by the topology chat: reuse it, don't rebuild

The topology study finished its simulation and datasets before this file was written (commit
`b300126` on this branch). Reusing its pieces is what makes this comparison consistent:

- **Simulation hook.** `dgsweep_fault_raw.py` now accepts
  `DGSWEEP_EXTRA_PMUS=<csv with label,mount_line,bus1_is_upstream>`. It records that extra PMU set at
  each mount line's **upstream terminal** (handles bus1-downstream lines and faults on the mount line),
  appended after all baseline columns, read-only, so baseline solves and columns are unchanged.
  `DGSWEEP_RAWNAME` / `DGSWEEP_LATNAME` set the output file paths.
- **Raw runs:** `Realistic_Simulation/PMU_dataset_v2/Topology_Comparison/raw/raw_both_{0,1,2,3}DG.csv`
  (baseline + topology lines). These do **not** contain the electrical lines, so this study needs its own run.
- **Baseline datasets (7 PMU, all 4 DER x 5 dropouts):**
  `Topology_Comparison/datasets/baseline/results_baseline_7PMU_{d}DG_{dp}pct.csv`. **Reuse these
  exact files** as the baseline. Do not rebuild a separate baseline; then all three deployments share
  one baseline.
- **Build / eval code:** `Topology_PMU_Deployment/build_topology_comparison.py` and
  `eval_topology_vs_baseline.py`. Copy them into this folder and change **only** the deployment inputs
  (deployment CSV, labels, pairs, paths, names). Same code = same pipeline.
- **Topology results** for the three-way comparison: `Topology_Comparison/eval/` (and its log).

## 2. THE RULE: the study must run the same and be consistent

The only thing allowed to differ between deployments is **where the PMUs are**.
Everything else is frozen and must match the baseline bit-for-bit where possible:

- same 2000 fault events (type, impedance, faulted line, position along line)
- same per-event load draws and capacitor states
- same DER sites, count, model, and per-event EMF
- same fuse scheme and TCC timing rule
- same noise model, standards, and CT sizing rule
- same features (31 per PMU + analytic + smart-meter)
- same 16-zone target, same model, same hyperparameters, same CV folds and seeds
- same number of PMUs (7 vs 7)

If any of these has to change, change it for **both** deployments and re-run both.
Never tune the electrical placement (step size, snapping, which buses) after seeing accuracy.
That would bias the baseline you are trying to beat.

---


## 3. The deployments

### Baseline: 7 PMUs (the paper's configuration)

| Paper label | Internal ID | Monitored line | km from sub | CT |
|---|---|---|---:|---:|
| PMU16 | PMU2 | 298366 | 0.51 | 600:5 |
| PMU13 | PMU4 | 157152 | 1.35 | 400:5 |
| PMU11 | PMU5 | 157168 | 1.55 | 400:5 |
| PMU8 | PMU8 | 175060 | 2.42 | 100:5 |
| PMU5 | PMU9 | 175064 | 2.90 | 50:5 |
| PMU3 | PMU11 | 175087 | 3.23 | 50:5 |
| PMU17 | PMU17 | 262345 | 2.78 | 50:5 |

- Analytic pairs (unchanged from the 8-PMU set): (PMU2,PMU4) (PMU4,PMU5) (PMU5,PMU8) (PMU8,PMU9) (PMU9,PMU11).
- PMU18 was **dropped** because it sat 80 m from PMU17 in the same zone and added +0.7 pts (inside noise).
- **No 7-PMU baseline dataset exists yet.** The shipped sets are `{1,2,3,4,6,8}PMU`. Build the 7-PMU
  baseline = the 8-PMU build minus PMU18. PMU18 is in no analytic pair, so the pairs don't change.
- Internal IDs are what the code and data use. Paper labels are display-only.


### Electrically separated: 7 PMUs (THIS STUDY; placements still to be computed)

**The user's rule:** use the three-phase impedance table in section 9 (the feeder is an upside-down
T: a stem from the substation to junction bus 181918, then arm A and arm B).

| Where | PMUs |
|---|---:|
| Substation | 1 |
| Junction (bus 181918) | 1 |
| Main branch (stem), between substation and junction | the rest = **2** |
| Arm A (left, 1.271 ohm) | 2 |
| Arm B (right, 0.382 ohm) | 1 |
| **Total** | **7** |

Placement within a section: take the **cumulative positive-sequence impedance** of that section,
divide it into equal steps, and put each PMU on the bus whose cumulative impedance (measured **from the
substation**) is closest to each step. In the user's words: "gather the cumulative impedance from
substation to junction and divide it by 4 (since there's 4 PMUs) ... place the PMUs on the buses that
correlate to that impedance, from substation to that impedance."

> ### FIRST THING TO DO: confirm the step size with the user
> The stem carries 4 PMUs (substation, 2 between, junction). The user said to **divide by 4**, but
> 4 equally spaced points that include both ends make **3** equal gaps:
>
> - **Default (7 PMUs, matches the user's count):** stem PMUs at 0, 1/3, 2/3, 1 of the stem |Z1|
>   (1.004 ohm), i.e. targets at 0, 0.335, 0.669, 1.004 ohm.
> - **Literal divide by 4 (gives 8 PMUs):** 0, 1/4, 1/2, 3/4, 1 (targets 0, 0.251, 0.502, 0.753, 1.004 ohm).
>   That puts 3 PMUs between the ends, not 2, which contradicts "the rest = 2".
>
> **Arms (also confirm):** the junction already has a PMU, so measure from the junction.
> - Default: arm A at 1/2 and 1 (the far end) of 1.271 ohm; arm B at 1 (the far end) of 0.382 ohm.
>   This is the same "divide by the number of PMUs and step outward" logic as the stem.
> - Alternative: evenly inside the arm, i.e. arm A at 1/3 and 2/3, arm B at 1/2.
>
> Ask the user, record the answer in this file, then compute placements.

> **ANSWERED (user, 2026-12-02):** stem divided by **3** (4 PMUs on the trunk incl. substation and
> junction; "divide by 4" was a slip). Arm A: |Z1| from the junction to the far end divided by 2,
> PMUs at 1/2 and the end. Arm B: same procedure, 1 PMU at the end. (= the "Default" options above.)
>
> **Resulting deployment** (`electrical_deployment.csv`, `select_electrical_deployment.py`):
>
> | Label | Section | Bus | Mount line | km | |Z1| target | snapped | miss | I_peak | CT | bus1 up |
> |---|---|---|---|---:|---:|---:|---:|---:|---:|---|
> | E1 | stem 0 | 318412 (meas. CKT7) | 333 | 0.00 | 0.000 | 0.000 | 0 | 301.7 | 600 | yes |
> | E2 | stem 1/3 | 165451 | 157119 (= T4) | 1.14 | 0.335 | 0.350 | +0.015 | 297.8 | 600 | yes |
> | E3 | stem 2/3 | 165495 | 282435 | 1.56 | 0.669 | 0.531 | **-0.138** | 225.8 | 400 | yes |
> | E4 | junction | 181918 | 174983 (= T1) | 2.35 | 1.004 | 1.004 | 0 | 120.2 | 200 | no |
> | E5 | arm A 1/2 | 182023 | 175091 | 3.33 | 0.635 | 0.604 | -0.032 | 19.9 | 50 | yes |
> | E6 | arm A end | 182162 | 182916 | 4.04 | 1.271 | 1.271 | 0 | 2.8 | 50 | yes |
> | E7 | arm B end | 158676 | 174945 | 3.36 | 0.382 | 0.382 | 0 | **0.0** | 50 | yes |
>
> Arm |Z1| values are measured from the junction. E3's large miss is a gap in the stem's bus list
> (no bus between 0.531 and ~0.8 ohm). **E7 sits on a 575 m unloaded dead-end stub** (nothing beyond
> 158676), so it reads 0 A pre-fault and only sees current for faults on line 174945 itself; kept
> because it is what the agreed rule gives (PMU17 on 262345, the loaded arm-B branch, is already in
> every raw file if that is ever wanted).
>
> **Smart meters removed from the study (user, 2026-12-02).** No smz_*/sm_fired features, no dropout
> dimension. Datasets: `Electrical_Comparison/datasets/{electrical,baseline,topology}/results_{dep}_7PMU_{d}DG.csv`
> (baseline/topology = existing files with meter columns dropped; verified identical across dropouts).
> **LOADED-FEEDER VERSION = MAIN (user, 2026-12-02):** prune three-phase branches with 0 kW beyond
> them, arm end = max |Z1| from the junction among the rest. Only E7 moves: 181894, line 174957,
> 0.386 ohm, 5.6 A, CT 50. `select_electrical_deployment.py --loaded` -> `electrical_loaded_deployment.csv`;
> `build_electrical_dataset.py --loaded` -> `datasets/electrical_loaded/results_electrical_loaded_7PMU_{d}DG.csv`;
> raw `raw_electrical_loaded_{d}DG.csv`; figure `electrical_loaded_deployment_7pmu.png`. E1..E6 raw and
> features identical to the first version (checked).
>
> **Dataset-only scope:** the user's friend does all ML; do not train or evaluate models.

**Fixed implementation details** (consistent with the other deployments):

- **Impedance** = magnitude of the cumulative complex Z1 = sum of (R1 + jX1) x length over three-phase
  lines along the path. Not a sum of magnitudes. Source impedance behind the substation bus is excluded.
- **Paths:** stem = substation CKT7 to 181918 (36 buses); arm A = 181918 to far end 182162
  (29 buses); arm B = 181918 to far end 158676 (**only 4 buses**, so snapping is coarse; report
  the target-vs-snapped miss). Use `Topology_PMU_Deployment/junction_impedance.py` as the base code;
  it already builds the three-phase tree and these paths.
- **Snap:** nearest bus on that path by cumulative |Z1|. Report target, snapped value, and miss for each PMU.
- **Mount line:** the line **entering** the snapped bus (same convention as the topology study).
  Substation PMU: mount on **Line.333** (the feeder-head bridge, CKT7 -> 318412). Junction PMU: the
  line entering 181918 is **174983** (the topology study's T1 line; bus1 is DOWNSTREAM, see trap 1).
- **CTs:** baseline rule. `Topology_PMU_Deployment/select_topology_deployment.py` already implements
  it and checks it against `ct_ratings_nodg.csv` (19/19). Reuse it.
- **Analytic pairs:** consecutive along each path:
  (sub, s1) (s1, s2) (s2, J) (J, A1) (A1, A2) (J, B1). Like the baseline chain, sections include
  laterals, so tapped-load infeed is part of the error (that is what the resid / Im(d) feature captures).
- Write `Electrical_PMU_Deployment/electrical_deployment.csv` with columns matching
  `Topology_PMU_Deployment/topology_deployment.csv` (label, bus, mount_line, km, z1_target, z1_snapped,
  miss, i_peak, ct, bus1_is_upstream, chain/pairs). Plot it with the same figure script style.

## 4. The baseline pipeline to replicate (frozen parameters)

### Simulation: `dgsweep_fault_raw.py <n_dg> [max_events]`
- Baseline raw was produced with env vars:
  `DGSWEEP_OUT=C:/EPRI_Ckt7_DER_Project/Realistic_Simulation/PMU_dataset_v2/Fuse2Level/{n}DG/Faulty`
  `DGSWEEP_FUSECSV=C:/EPRI_Ckt7_DER_Project/fuse_sizing_2level.csv`
  It writes `raw/results.csv` and `lateral_currents.csv`. Run for n_dg = 0, 1, 2, 3.
- Seeds: `FAULT_SEED = 2025` (advanced_pmu_fault_simulation.py).
  - Fault type/impedance list: `dgsweep.build_fault_list_bolted`, `random.Random(2025)`.
  - Faulted line and position: `np.random.default_rng(2025 + 77)`, length-weighted over three-phase MV lines,
    frac ~ U(0.02, 0.98), mid-line fault via line split (FLTSEG_A / FLTPT / FLTSEG_B).
  - Per-event load and capacitor states: `np.random.default_rng(2025 + 1)`.
  - **None of these depend on PMU placement,** so a re-run reproduces the identical 2000 events.
    The old 19-zone `bus_zone` map (defined by the 19 PMU lines) only labels the deprecated `zone` column.
- Fault mix (2000): SLG 500 wet grass (144 ohm) / 500 dry grass (288 ohm) / 400 bolted (0.5 ohm);
  LLG 75 / 75 / 50; LL 300 arc (2 ohm); 3PH 100 arc (2 ohm).
- Load: feeder loads (867, Line.333 subtree, 5.555 MW at L1 = L2 = 1) scaled by L1 ~ U(0.2, 1.1) x
  L2 ~ U(0.8, 1.2). The 71 MW substation lump (39 loads on bus CKT7) is held **fixed**.
- Per event: pre-fault load flow with DG as Generator (controlmode=static), then DG swapped to a
  Vsource behind Z'' = 0.0019 + j0.0180 ohm (480 V side) with EMF computed from the pre-fault solve,
  controlmode=off, fault applied, solve again.
- DER: Cat 3520 (1.6 MW / 2.0 MVA) at buses 181991, 181935, 181980; 0-3 units = 0 / 29 / 58 / 86% of
  feeder peak. Interconnection transformer is **grounded-wye/grounded-wye, 5.75%** (`dgsweep.py`).
  This is a convergence workaround; delta/grounded-wye diverged. The 5.75% is an assumed typical
  value with no source.

### Dataset build: `build_complete_eq16.py`
- `prep()` + `write()`. Its `OUT` is `Final_eq16`, but the shipped folder was renamed to
  `Realistic_Simulation/PMU_dataset_v2/Final data set/{n}PMU/{d}DG/{dp:03d}pct/results.csv`.
- Noise: `fs.apply_noise_to_raw(raw, labels, sm_ids, NOISE_SEED=10000)`. CT error =
  0.3% x (1 - log10 p), p = I/I_rated clamped to [0.1, 1]. TVE 0.3%, VT 0.3%, smart meters ANSI C12.20 0.5%.
  `fs.CT_SAT` must stay `None` (the saturation hook is opt-in and off for all real datasets).
- CT ratings come from `ct_ratings_nodg.csv`, patched into `fs.CT_RATINGS` when
  `build_pmu_2_4_8_11_nodg` is imported.
- Features: `B.compute_features` gives 31 per PMU (phase magnitudes, sequence components, pre/during deltas).
  Analytic: `d_{A}_{B}_km`, `resid_{A}_{B}_km` per pair. Smart meters: 49 protection groups x
  (nrep, ndark, frac) + `sm_fired`.
- Protection (post-hoc from lateral currents): 48 fuses (`fuse_sizing_2level.csv`), TCC melt
  time < 0.5 s clears; 0.16 s on DG-path fuses {175038, 255473}.
- Zones: `zone_equal` = 16 equal-length connected zones (0.495-1.104 km), from `equal_zone_map()`
  (target 20 -> 17 -> merge zones < 0.30 km -> 16). **Independent of PMU placement.** Use this target.
- Smart-meter dropout: 10/20/50/80/100%, `rng = default_rng(dp*1000 + 1)`.

### Model and evaluation (`final_report.py`, `rf_sat_compare.py`)
- Zone and type: `RandomForestClassifier(n_estimators=200, max_features="sqrt", random_state=seed, n_jobs=-1)`.
- Distance: `RandomForestRegressor(n_estimators=200, max_features=0.3, min_samples_leaf=2, random_state=seed)`.
- Seeds (0, 1); 5-fold `StratifiedKFold` (zone, type) / `KFold` (distance), shuffle=True,
  random_state=seed. Out-of-fold predictions, majority vote across seeds for the classifiers.
- NaN/inf -> -999. Exclude META columns: fault_id, fault_type, fault_line, fault_frac, zone,
  impedance_type, r_ground, r_phase, load_L1, cap_*, chain_attach_km, fault_on_chain, converged,
  true_dist_km, lateral_run_km, true_path_km, zone_equal, sm_fired.
- Smart meters use the two-specialist gate: events with sm_fired go to a model WITH meter features,
  silent events to a model WITHOUT.

---


## 5. Traps (read before coding)

1. **Measurement terminal orientation.** `read_state()` measures at terminal 1 / bus1. Baseline chain
   PMUs all have bus1 = upstream, and the two-ended formula relies on it. For **every** electrical
   mount line, check `bus1_is_upstream`. Where it is False (174983 at the junction is one), measure at the
   **upstream terminal** (terminal 2: currents `CurrentsMagAng()[2n:4n]`, voltage at bus2). If a fault
   lands on a mount line, read the split segment touching the upstream bus.
2. **Record extra lines; don't replace `fs.PMU_LINES`.** The fault events (seed 2025 family) do not
   depend on PMU placement, so any re-run reproduces the identical 2000 events. Add the electrical
   mount lines as an extra monitored set. **Validation:** baseline PMU columns in the new raw must equal
   the existing `Fuse2Level` raw exactly.
3. **Labels must not collide.** Extra-PMU labels become column prefixes. `PMU1..PMU19` (baseline) and
   `T1..T7` (topology) are taken, so use **`E1..E7`** for the electrical PMUs.
4. **Noise RNG order.** Keep the baseline `apply_noise_to_raw` call exactly as before (it must
   reproduce the shipped datasets bit-for-bit). Noise the electrical channels in a separate call.
5. **CT rule.** Use the baseline rule (full load list scaled L1 0.2..1.1, all capacitors on, no DG,
   I_peak/0.7 rounded up), not a single L1 = 1.0 solve.
6. **Distance target is deployment-dependent.** `true_dist_km` is measured from the upstream PMU of
   the chain section containing the fault. Also report conductor distance from the substation to the
   fault point (from fault_line + fault_frac), computed identically for all deployments.
7. **Leaf-end PMUs.** Arm-end placements sit on the last line of the arm. They carry only that tail's
   load current pre-fault, so CTs come out small (50:5). Expected; keep them.
8. **Git index.** About 320 deletions plus a `.gitignore` change are staged from an older cleanup.
   Commit only your files, with explicit paths.
9. **Runtime unknown.** Time one DG level with `dgsweep_fault_raw.py 3 50` before launching all four.

## 6. File naming: every result file must say what it is (user requirement)

```
{kind}_{deployment}_{n}PMU_{d}DG_{dp}pct.{ext}
```

- `kind`: `raw`, `lateral_currents`, `results`, `metrics`, `predictions`, `fig_...`
- `deployment`: `baseline`, `topology`, or **`electrical`** (use `all`/`both` for a shared raw run)
- `n` PMU count (`7`); `d` DER units `0..3`; `dp` dropout `10/20/50/80/100` (no zero-padding)
- e.g. `results_electrical_7PMU_3DG_50pct.csv`, `metrics_electrical_7PMU_0DG_10pct.csv`
- Write to a new folder, e.g. `Realistic_Simulation/PMU_dataset_v2/Electrical_Comparison/`. Never
  overwrite `Final data set/`. The shipped file `Final data set/8PMU/0DG/010pct/results.csv` was renamed by
  the user to `results_8PMU_0DG_10pct.csv` (byte-identical); make new scripts read descriptive names.

## 7. Plan for the next chat

1. Confirm the step-size question in section 3 with the user. Record the answer here.
2. Compute the 7 placements (targets, snapped buses, misses), mount lines, `bus1_is_upstream`, CTs
   (baseline rule, via `select_topology_deployment.py`'s CT code) and pairs. Write
   `electrical_deployment.csv` with **at least** `label,mount_line,bus1_is_upstream` (E1..E7), plus a
   feeder figure.
3. Time one level first: `dgsweep_fault_raw.py 3 50` with the env vars below. Then run 0-3 DG:
   ```
   DGSWEEP_OUT       = .../PMU_dataset_v2/Electrical_Comparison/{d}DG      (scratch)
   DGSWEEP_FUSECSV   = C:/EPRI_Ckt7_DER_Project/fuse_sizing_2level.csv
   DGSWEEP_EXTRA_PMUS= C:/EPRI_Ckt7_DER_Project/Electrical_PMU_Deployment/electrical_deployment.csv
   DGSWEEP_RAWNAME   = .../Electrical_Comparison/raw/raw_electrical_{d}DG.csv
   DGSWEEP_LATNAME   = .../Electrical_Comparison/raw/lateral_currents_electrical_{d}DG.csv
   ```
   Check exactly how the topology chat invoked it (its log / build script) and mirror that.
4. **Validate:** fault_id / fault_line / fault_frac / load_L1 / caps identical to `raw_both_{d}DG.csv`,
   and all **baseline PMU columns identical** to `raw_both_{d}DG.csv`. Same for the lateral currents.
5. Build `results_electrical_7PMU_{d}DG_{dp}pct.csv` (4 DER x 5 dropouts) with the copied build script.
   Change only the deployment inputs.
6. Evaluate with the copied eval script against the **existing** baseline datasets: zone and type
   accuracy, distance MAE / median (per-section and substation-referenced), per-zone accuracy (arms
   especially), analytic estimate.
7. Report side by side by DER level and dropout: **baseline vs topology vs electrical**.

## 8. Decisions already confirmed by the user

- Baseline = 7-PMU set (PMU18 dropped).
- All 4 DER levels (0, 1, 2, 3 DG) x all 5 dropouts.
- Placement split: substation 1, junction 1, stem 2 more, arm A 2, arm B 1 (= 7).
- Branch `topology-pmu-deployment`, not `main`.
- Step size = thirds on the stem; arm A at 1/2 + end; arm B at end (confirmed 2026-12-02).
- Smart meters dropped entirely; no dropout dimension (2026-12-02).

## 9. Results already established (for reference)

- Baseline 8 PMU / 3DG / 50% (gated, all features): zone 71.3%, distance MAE 71.4 m (median ~26 m),
  type 96.0%. Analytic two-ended MAE 280 m.
- PMU17 vs PMU18 test (PMU channels only, no analytic/meters, 3DG): base (PMU2,4,5,8,9,11) 66.0% /
  151.5 m; + PMU17 68.2% / 141.0 m; + PMU18 68.2% / 143.0 m; + both 68.9% / 141.2 m.
  **The full-feature 7-PMU baseline has not been computed yet.**

## 10. Feeder facts

- EPRI Ckt7, 12.47 kV. The model is a whole substation (76.56 MW). The study feeder is the Line.333
  subtree: 867 customers, 5.555 MW peak, 203 three-phase MV buses (200 on the feeder), farthest bus
  4.04 km, 9.81 km of MV line. Lines 326 and 335 are 1-bus stubs. All faults (181 distinct lines) and
  all PMU candidates are on the study feeder.
- Source at feeder head (bus CKT7): Z1 = 0.0735 + j0.3106 ohm, 22.6 kA, 487 MVA, X/R 4.2.
- Upside-down-T shape. Junction at bus 181918 (2.35 km), 3-phase split 74/19 (`junction_impedance.py`):

| Section | Length | Z1 (ohm) | abs(Z1) | Z0 (ohm) | Buses on path | Buses in section |
|---|---:|---|---:|---|---:|---:|
| Stem CKT7 -> 181918 | 2.354 km | 0.558 + j0.835 | 1.004 | 1.350 + j2.600 | 36 | 107 |
| Arm A (left; PMU8/5/3) -> 182162 | 1.687 km | 1.004 + j0.780 | 1.271 | 1.627 + j2.445 | 29 | 74 |
| Arm B (right; PMU17) -> 158676 | 1.005 km | 0.100 + j0.368 | 0.382 | 0.381 + j1.217 | 4 | 19 |

- DG fault contribution at its own bus (OpenDSS): 3PH 425 A (4.6x rated), SLG 599 A (6.5x, inflated by
  the wye-wye workaround), falling below rated for faults about 3 km away.

