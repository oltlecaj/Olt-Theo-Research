# Context for the next chat: Topology-based PMU deployment vs. baseline

**Read this whole file before writing any code.** It is the hand-off from a chat that ran out of
context. Project root: `C:/EPRI_Ckt7_DER_Project`. Repo: `github.com/olecaj4-arch/Olt-Theo-Research`.

---

## 1. Goal

Build a second PMU deployment, chosen purely from feeder **topology** (branching buses), run the
**full fault-injection pipeline** on it, extract **exactly the same features**, and compare its
fault-zone, fault-type, and fault-distance performance against the **baseline** deployment.

## 2. THE RULE: the study must run the same and be consistent

The only thing allowed to differ between the two deployments is **where the PMUs are**.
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
Never tune the topology method (including tiebreaks or which 7 buses) after seeing accuracy.
That would bias the baseline you are trying to beat.

---

## 3. The two deployments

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

### Topology-based: 7 PMUs at branching buses

From `topology_deployment.csv` (this folder):

| Label | Branch bus | Mount line | km | Split s0/s1 | I_peak | CT | bus1 upstream? |
|---|---|---|---:|---:|---:|---:|---|
| T4 | 165451 | 157119 | 1.14 | 248/13 | 297.8 A | 600:5 | yes |
| T5 | 165469 | 157142 | 1.25 | 232/11 | 258.0 A | 400:5 | yes |
| T2 | 165504 | 157168 | 1.85 | 178/28 | 223.3 A | 400:5 | yes (same line as baseline PMU5) |
| T3 | 181968 | 175049 | 2.00 | 163/14 | 184.3 A | 400:5 | **NO** |
| T6 | 181942 | 175037 | 2.04 | 145/9 | 168.6 A | 400:5 | **NO** |
| T1 | 181918 | 174983 | 2.35 | 81/38 | 120.2 A | 200:5 | **NO** |
| T7 | 181925 | 174987 | 2.41 | 71/9 | 89.7 A | 200:5 | yes |

- All 7 lie on **one substation-to-leaf path**: T4 -> T5 -> T2 -> T3 -> T6 -> T1 -> T7.
- Analytic pairs (consecutive on the path): (T4,T5) (T5,T2) (T2,T3) (T3,T6) (T6,T1) (T1,T7).
- T labels are ranks by score (T1 = best), not physical order.

### How the topology set was chosen (`score_branch_buses.py`)

1. Candidates: every three-phase MV bus on the feeder with degree >= 3, fed by a three-phase line. That gives **44 buses**:
   1 of degree 5, 7 of degree 4, 36 of degree 3.
2. Score: `sizes = sorted(child subtree sizes, descending); score = sizes[1]`, the size of the
   biggest branch peeling off at that fork. It is not "downstream count", which is biased toward the
   substation. Pass-through forks such as 202181 (279/3) score low.
3. Tiebreak: total downstream bus count, descending (declared in advance).
4. Take the top 7 by rank. The PMU mounts on the line **entering** the branch bus.

Known properties of the topology set (expected, do not "fix" them):

- All 7 sit on the stem, between 1.14 and 2.41 km. **No sensor is on either arm past the junction,**
  and none is in the first 1.1 km. Expect weaker performance on zones 1-7 and 15-16.
- T1 (junction) and T7 are about 60 m apart. That is redundant, like PMU17/PMU18, but the rule picked
  it, so keep it.

---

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

## 5. Traps found while preparing this (read before coding)

1. **Measurement terminal orientation.** `read_state()` measures current and voltage at terminal 1 /
   bus1 of each line. All baseline chain PMUs (PMU2, 4, 5, 8, 9, 11) have **bus1 = upstream**, and the
   two-ended formula relies on that. **T1, T3, T6 have bus1 = downstream.** Measure them at their
   **upstream terminal** (terminal 2: currents `CurrentsMagAng()[2n:4n]`, voltage at bus2). Otherwise
   half the topology pairs get wrong current direction and voltage location. Baseline PMU17 is
   measured at its downstream end; leave the baseline exactly as it is.
   Edge case: if the fault lands **on** a mount line, read the split segment that touches the
   upstream bus.
2. **Record both deployments in ONE re-run.** Add the 6 new T mount lines as an *extra* monitored set
   (do not replace `fs.PMU_LINES`). Then both deployments see identical solves.
   **Validation:** baseline PMU columns in the new raw must equal the existing `Fuse2Level` raw.
   **Coordination:** a parallel study (`Electrical_PMU_Deployment/CONTEXT_NEXT_CHAT.md`) needs the same
   kind of re-run. Separate runs are still consistent (identical seeded events), but one run recording
   baseline + topology + electrical lines saves a full simulation. Check for an existing comparison raw first.
3. **Noise RNG order.** `apply_noise_to_raw` draws sequentially. Appending T labels to the same call
   would shift the smart-meter noise and break baseline reproducibility. Noise the baseline with the
   **identical** call as before (it must reproduce the shipped datasets bit-for-bit; that check has
   already passed once in this project). Noise the T channels in a separate call with the same function.
4. **CT rule.** Baseline I_peak = max over all loads scaled L1 in {0.2, ..., 1.1}, all capacitors ON,
   no DG; CT = I_peak/0.7 rounded up to [50, 100, 200, 400, 600, 800, 1200, 1500, 2000, 3000].
   `select_topology_deployment.py` reproduces `ct_ratings_nodg.csv` for **19/19** baseline lines
   before sizing the T lines. The `amp`/`ct` columns in `branch_bus_candidates.csv` are NOT
   authoritative (they used L1 = 1.0).
5. **Distance target is deployment-dependent.** `true_dist_km` is measured from the upstream PMU of
   the chain section containing the fault. It only exists for faults on that chain (PMU2 -> PMU11 for
   the baseline). Different sensors give different sections, so the two MAEs would not be comparable.
   **Recommend** an added deployment-independent target: conductor distance from the substation to
   the fault point (from fault_line + fault_frac), computed identically for both. Analytic-formula
   coverage also differs by chain.
6. **Naming convention (user's requirement): see section 6a.** The shipped file
   `Final data set/8PMU/0DG/010pct/results.csv` has been renamed by the user to
   `results_8PMU_0DG_10pct.csv` (byte-identical) to follow it. Existing scripts still open
   `results.csv`, so make new scripts read the descriptive names rather than renaming the file back.
7. **Git index.** About 320 deletions plus a `.gitignore` change are staged from an older cleanup
   (RFI / k-run files). They are not part of this work. Commit only the files you change, with
   explicit paths.
8. **Runtime is unknown.** Time one DG level with `dgsweep_fault_raw.py 3 50` (50 events) before
   launching all four. Use background jobs and checkpoint per DG level.

---

## 6a. File naming: every result file must say what it is

The user requires that every output file is named by **what produced it**, so no two configurations
can ever share or overwrite a generic `results.csv`. Name every file with all the dimensions that
define it, in this order:

```
{kind}_{deployment}_{n}PMU_{d}DG_{dp}pct.{ext}
```

| Field | Values |
|---|---|
| `kind` | `raw`, `lateral_currents`, `results` (feature dataset), `metrics`, `predictions`, `fig_...` |
| `deployment` | `baseline` or `topology` |
| `n` | PMU count, e.g. `7` |
| `d` | DER units: `0`, `1`, `2`, `3` (= 0 / 29 / 58 / 86% of feeder peak) |
| `dp` | smart-meter dropout: `10`, `20`, `50`, `80`, `100` (no zero-padding) |

Examples:

- `raw_both_3DG.csv`: one simulation run recording both deployments (no PMU/dropout fields, since
  those are applied later)
- `lateral_currents_3DG.csv`
- `results_topology_7PMU_3DG_50pct.csv`, `results_baseline_7PMU_3DG_50pct.csv`
- `metrics_topology_7PMU_3DG_50pct.csv`
- `fig_zone_accuracy_topology_vs_baseline_7PMU_3DG_50pct.pdf`

Rules:

- Drop a field only when the file genuinely doesn't depend on it, and say so with a word like `both`.
- Write to a **new** output folder (e.g. `Realistic_Simulation/PMU_dataset_v2/Topology_Comparison/`).
  Never write into or overwrite `Final data set/`.
- The shipped `Final data set` follows the user's pattern `results_{n}PMU_{d}DG_{dp}pct.csv`
  (one file renamed so far). New baseline files add the `baseline_` deployment tag.

## 6. Suggested plan for the next chat

1. Re-run `dgsweep_fault_raw.py` for 0-3 DG, recording baseline PMU_LINES (unchanged) plus T mount
   lines at their upstream terminals, same env vars, new output folder.
2. Validate: 2000 events, same fault_id / fault_line / fault_frac / load_L1 / caps as existing raw;
   baseline PMU columns identical.
3. Build the 7-PMU baseline (8-PMU minus PMU18) and the 7-PMU topology datasets, **named per
   section 6a**, with the same
   `prep()`/`write()` logic, same zones, fuses, meters, dropouts. Topology geometry uses its own chain
   and pairs, with measurement points at the upstream bus of each mount line.
4. Sanity check: rebuilt baseline 8PMU/3DG/050pct must equal the shipped file (bit-identical).
5. Evaluate both with identical models, folds, and seeds: zone accuracy, fault-type accuracy,
   distance MAE / median (plus the substation-referenced distance), per-zone accuracy (look at the
   arms), and the analytic estimate for each.
6. Report side by side, by DG level and dropout.

## 7. Decisions (confirmed by the user)

- Baseline = **7-PMU set above (PMU18 dropped)**. Confirmed.
- Topology set = **top 7 as ranked, T1/T7 redundancy kept**. Confirmed; no post-hoc edits.
- Conditions = **all 4 DER levels (0, 1, 2, 3 DG) x all 5 dropouts (10/20/50/80/100%)**, matching
  the baseline. Each DER level is one OpenDSS run; dropout is applied afterward at no extra cost.
- Distance = report **both** the per-section metric and the substation-referenced one (recommended).

---

## 8. Results already established (for reference)

- Baseline 8 PMU / 3DG / 50% (gated, all features): zone 71.3%, distance MAE 71.4 m (median ~26 m),
  type 96.0%. Analytic two-ended MAE 280 m.
- PMU17 vs PMU18 test (PMU channels only, no analytic/meters, 3DG): base (PMU2,4,5,8,9,11) 66.0% /
  151.5 m; + PMU17 68.2% / 141.0 m; + PMU18 68.2% / 143.0 m; + both 68.9% / 141.2 m.
  **The full-feature 7-PMU baseline has not been computed yet.**

## 9. Feeder facts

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

## 10. Files in this folder

| File | What it is |
|---|---|
| `score_branch_buses.py` | ranks the 44 branch buses -> `branch_bus_candidates.csv` |
| `select_topology_deployment.py` | top 7 + baseline-rule CTs + chain/pair + orientation check -> `topology_deployment.csv` |
| `plot_topology_deployment.py` | feeder figure -> `topology_deployment_7pmu.{png,pdf}` |
| `junction_impedance.py` | stem / arm impedance and bus-count table |
| `branch_bus_candidates.csv` | all 44 candidates, split score, rank |
| `topology_deployment.csv` | the 7-PMU topology deployment (authoritative) |
