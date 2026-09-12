# Draft audit — 2026-09-08

Checked against measured pipeline output (`RESULTS.md`), the pre-registered protocol
(`METHODS_RATIONALE.md`), and the dataset itself. Ordered by severity.

---

## 🔴 BLOCKERS — correctness, not polish

### 1. Contribution #4 describes an experiment that was never run

> *"Fourth, sensitivity to instrument transformer saturation is quantified, establishing
> that systematic measurement bias is recoverable by the learned model but not by the
> closed-form estimator."*

**No saturation experiment exists.** No CT saturation sweep was run, no systematic bias was
injected, and nothing in the pipeline tests recoverability of measurement bias. The noise
model applies unbiased Gaussian error at Class 0.3 limits — that is *accuracy-class error*,
not saturation.

This is the same category as the Jacobian placement claim: a methods statement describing
work that does not exist. **Either cut it or run it.** Everything needed is in place —
inject a systematic gain error into the CT channels and re-evaluate learned vs analytic,
under an hour of work — but it must not be claimed until it is.

### 2. Fault detection is listed as a task and cannot be run

The abstract claims a pipeline *"for fault detection, 16-zone location, fault-type
classification and distance estimation."*

The Final data set contains **no no-fault events at any dropout level** — verified across
the whole tree. There is no negative class, so detection cannot be trained or evaluated.
Recorded as a Stage 1 decision. **Three tasks, not four.** The pipeline begins after a
fault has been detected by other means; that is a deployment assumption worth stating
explicitly rather than an omission.

### 3. The PMU deployment does not match the dataset

Paper's CT table lists **seven** PMUs and 4/6/7 deployments:

    PMU16, PMU13, PMU11, PMU8, PMU5, PMU3, PMU17

Dataset contains **eight** PMUs at 4/6/8:

    4PMU -> [2, 4, 8, 11]
    6PMU -> [2, 4, 5, 8, 11, 18]
    8PMU -> [2, 4, 5, 8, 9, 11, 17, 18]

Only {5, 8, 11, 17} appear in both. **Every result in this work is computed on budgets of
1/2/3/4/6/8 PMUs — there is no 7-PMU configuration.**

Either the CT table uses a different numbering scheme, or it documents an earlier
selection. Olt needs to resolve which. Until then the CT ratings cannot be tied to the
PMUs the results actually use.

### 4. Three different sets of headline numbers

| Location | Zone acc (4/6/8) | Distance MAE | What it actually is |
|---|---|---|---|
| Abstract | 78 / 85 / 88 % | 140–190 m | **Prior work** — 19-zone label *with the ≥50-sample cut*. Superseded. |
| Intro | 66.2 / 69.8 / 71.3 % | 95.6 / 82.4 / 71.4 m | **Olt's README** — Final data set **with gated smart meters** |
| **Measured** | **61.6 / 67.9 / 70.1 %** | **92 / 81 / 71 m** | Final data set, **PMU-only**, 5-fold OOF, 3 DG |

The abstract numbers come from a different zone partition whose majority baseline was
27.9 % — one zone held a quarter of all events — against 9.05 % here, plus a reporting cut
that dropped 7 of 19 zones. **Our pipeline reproduces them to within 2.6 points when run on
that old label**, so nothing regressed; the problem became harder and more honest.

The intro numbers are ours *plus smart meters* (worth ~+3.9 pts at 4 PMU, which accounts
for 61.6 → 66.2). Not wrong — a different configuration.

**Decision required:** headline PMU-only or PMU+meters? Recommend **PMU-only**, because the
paper's argument is about sensor budget and E5 shows one extra PMU beats the entire meter
deployment. Meters then become a separate contribution rather than a confound.

---

## 🟠 FACTUAL ERRORS

### 5. The analytic estimator's real/imaginary parts are reversed

> *"The real part describes the distance while the imaginary part is motivated by the DG
> sources, the current drawn by tapped loads, and electrical noise"*

The implementation takes the **imaginary** part:

    Za = (Va - Vb + Zt*Ib) / (Ia + Ib)
    d  = x_to_km(np.imag(Za), ...)          # build_pmu_2_4_8_11_nodg.py:281-282

This is also the physically correct choice: line *reactance* scales with distance, so
Im(Za) is what maps to km. The residual — contaminated by fault resistance, DER infeed and
tapped load — is the real part. The paragraph needs inverting.

### 6. Abstract says 16 zones, then 19

> *"16-zone location"* … *"2.4 candidate zones out of 19"*

Sixteen throughout. The conformal figure is also stale: measured **1.81 zones of 16 at
90 % coverage** (8 PMU), 2.34 at 4 PMU.

### 7. "each PMU served one zone"

Sixteen zones, at most eight PMUs. Zones are equal-length segments of the feeder defined by
geometry, not one per sensor.

### 8. Zone length

> *"16 equal-length zones ranging from 0.4km"*

Measured **0.495–1.104 km**.

### 9. Per-customer load multiplier range

> *"L_2 is the per costumer multiplier drawn independently and randomly between
> 0.2 ≤ L_1 ≤ 1.1"*

Repeats L_1's range and its symbol. The per-load multiplier is **0.8–1.2**.

### 10. Greedy candidate pool

> *"greedy forward selection from a candidate set of 16 monitored line sections"*

The selection was run on a **19-PMU** candidate set. Also worth carrying the caveat already
on record: the ranking was derived on a separate no-DG dataset, so it justifies the
*ordering*, not the magnitudes.

---

## 🟡 NUMBERS TO REPLACE

| Claim in draft | Measured |
|---|---|
| RF beats SVM by "5–15 percentage points" | **4.7–7.1 points** |
| Bolted 92–95 %, grass 53–72 % | **Bolted 90.3 %, wet grass 55.6 %, dry grass 46.3 %** (8 PMU) |
| Analytic estimate "280 m" | **305 / 278 / 254 m** at 4/6/8 PMU |
| Conformal "2.4 zones of 19" | **1.81 zones of 16** at 90 % coverage, 8 PMU |
| Dropout "10 % to 80 %" (abstract) vs "10 % to 100 %" (intro) | Dataset has **10–100 %**; use the intro figure |
| "1,255-code EPRI Ckt7" | **1,255-bus** (2,452 nodes, 867 customer meters) |

**Available and unused — the strongest result in the work.** Under DER penetration the
classical two-ended method degrades **86 %** while the learned model **improves 27 %**
(0 → 3 DER units). The draft gestures at this — *"the learned estimator improving under DER
penetration while the analytic estimate degrades"* — without the numbers. They belong in
the abstract.

---

## ➕ TWO GAPS IN THIS AUDIT — resolved

Raised in review; both were missing from the first pass.

### A. HGB's role — distance estimation only

`HistGradientBoostingRegressor` is a **regressor**, so it cannot perform classification.
The actual model × task matrix, from `frozen_params.json`:

| Task | Type | Models run |
|---|---|---|
| zone | 16-class classification | **RF, SVM** |
| fault type | 10-class classification | **RF, SVM** |
| distance | regression | **RF, HGB, SVR** |

So it is **not** three models mapped to three tasks. It is two classifiers on the two
classification tasks, and three regressors on the one regression task, of which HGB is the
best performer.

The abstract's structure — *"Histogram Gradient Boosting achieves a location MAE"* — is
therefore correct; only the number is stale. Replace **140–190 m** with **92 / 81 / 71 m**
at 4 / 6 / 8 PMU (3 DG, PMU-only).

### B. Fault-type classification accuracy

Not previously reported here. The bolted / wet-grass / dry-grass figures elsewhere in this
audit are **zone accuracy conditioned on fault impedance** — a different quantity, and the
distinction matters.

**10-class** (SLG-A/B/C, LL-AB/BC/CA, LLG-ABG/BCG/ACG, 3φ), mean over DG, majority
baseline **0.234**:

| PMU | RF | SVM | RF macro-F1 |
|---|---|---|---|
| 1 | 0.9525 | 0.9283 | 0.8987 |
| 2 | 0.9585 | 0.9300 | 0.9139 |
| 3 | 0.9607 | 0.9334 | 0.9202 |
| 4 | 0.9631 | 0.9484 | 0.9233 |
| 6 | 0.9660 | 0.9547 | 0.9285 |
| 8 | **0.9661** | 0.9534 | 0.9299 |

**Collapsed to 4 classes** (SLG / DLG / LL / 3φ), RF at 3 DG: **0.9735** at both 4 and 8
PMU — macro-F1 0.9421.

Per-family at 8 PMU:

| Family | n | precision | recall | F1 |
|---|---|---|---|---|
| SLG | 1400 | 1.000 | 1.000 | **1.000** |
| 3φ | 100 | 1.000 | 1.000 | **1.000** |
| LL | 300 | 0.858 | 0.987 | 0.918 |
| DLG (LLG) | 200 | 0.974 | **0.755** | 0.851 |

**The only meaningful confusion is DLG → LL.** DLG recall is 0.755 while LL precision is
0.858, i.e. LL is absorbing misclassified DLG events. This is physically expected: a
double-line-to-ground fault through high ground impedance presents almost identically to a
line-to-line fault, since little current returns through ground. Worth one sentence in the
results — it is a physics result, not a model failure.

**Fault type is effectively saturated.** It gains only 1.4 points from 1 to 8 PMU
(0.9525 → 0.9661), so sensor budget is not the operative variable for this task. That is
precisely why zone and distance carry the paper.

## 🟢 VERIFIED CORRECT

Checked against the dataset, no action needed:

- Fault mix table: wet 575 / dry 575 / bolted 450 / short 400, and SLG 1400 / DLG 200 /
  LL 300 / 3φ 100 ✓
- Fuse counts: 20 lateral + 28 sub-lateral = 48 ✓
- 867 customer meters aggregated into 49 protection groups ✓
- DER penetration 0–91 % of peak demand ✓
- Equation (2) — logarithmic CT interpolation gives 0.3 % at rated, 0.6 % at 10 % ✓
- Equation (5) — correctly derived from (3) and (4) ✓
- Complete structural dropout immunity for PMU-only features ✓ (verified to six decimals)
- SVM C = 100, gamma = scale ✓ — gamma = 0.01 was a grid *candidate*, not the winner

---

## ⚪ EDITORIAL

- **Stray citation fragment** in Previous Research: *"various ap Conference: 2026 2nd
  International Conference on Power Systems, Smart Grid, and Artificial Intelligence
  (PSGAI) approaches"*
- **Duplicate heading** — Section III-B repeats III-A's title. Should be something like
  *"Sensor Placement and Instrumentation."*
- **Placeholder keywords** — "component, formatting, style, styling, insert (key words)"
- **Unresolved cross-reference** — *"Unlike [previous paper up top]"*
- **Duplicated sentence** — *"Each PMU recorded 31 features…"* appears twice in III-D
- **Section III-D ordering** — equation (5) and its discussion appear *before* equations
  (3) and (4) that derive it
- Typos: *sparce, spem, thn, accuraci, bstation, costumer* (multiple), *o the sub-laterals*,
  *(SLG,DLG,LL,3)* → 3φ; ref [7] *"Generor"*; ref [12] *"sign of a generic"* → *"Design"*
- **Verify:** X″d = 0.156 p.u. is quoted as yielding "3.7 times rated (346 A)". The naive
  1/X″d is 6.4×; the reduction presumably comes from transformer and line impedance, but
  the 346 A base should be stated so the figure can be checked.

---

## Feeder identity — no new dataset

867 customers / 49 protection groups / 16 zones **is** EPRI Ckt7: 1,255 buses, 2,452 nodes,
867 customer meters, 48 fuses + 1 unfused group = 49, and the 16 equal-length zones. The
"5,694-customer / 20-zone" description raised in review appears nowhere in either repo; the
nearest match is the **19**-zone stock partition — the same feeder under the older
segmentation. One circuit throughout.
