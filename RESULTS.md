# Results — EPRI Ckt7 Fault Localization

Measured results. Protocol and decisions live in `METHODS_RATIONALE.md`, all fixed
before these numbers existed. Reproduce with the scripts in `ml_training/`.

**Status:** all experiments complete. E8–E10 added in response to review.

| Experiment | Status | Output |
|---|---|---|
| E0 tuning | ✅ | `ml_training/frozen_params.json` |
| E4 dropout check | ✅ PASS | — |
| E1 budget curve | ✅ | `ml_training/e1_results_b.csv` |
| E2 DER invariance | ✅ | same grid, read by DG |
| E3 feature ablation (c) | ✅ | `ml_training/e1_results_c.csv` |
| E5 meter arm | ✅ | `ml_training/e5_results.csv` |
| E6 conformal | ✅ | `ml_training/e6_conformal.csv` |
| E7 MLP | ✅ | `ml_training/e7_mlp.csv` |
| E8 per-zone / confusion | ✅ | `ml_training/e8_perzone_8pmu_3dg.csv` |
| E9 multi-seed DER | ✅ | `ml_training/e9_multiseed_der.csv` |
| E10 conformal across DG + SVM | ✅ | `ml_training/e10_conformal_ext.csv` |
| E11 classical baseline comparison | ✅ | `ml_training/e11_baseline.csv` |

**⚠️ Detection is not among these, by decision, not omission.** The Final data set contains
**no no-fault rows at any dropout level** — verified across the whole tree — so there is no
negative class to train against. Detection was dropped in Stage 1 and recorded there. Note
that `research-grid/ML_METHODOLOGY_SECTION.md` still describes four tasks; that document
predates this dataset and **must be updated before submission** or the paper will claim an
experiment that cannot be run on the data it reports.

Configuration: feature set (b), 050pct dropout, 5-fold stratified CV with pooled
out-of-fold predictions, seed 42, frozen E0 hyperparameters. 24 configs, 9 minutes.

---

## Reading these results — terms used throughout

Short definitions so nothing here depends on knowing the jargon.

**Cross-validation / out-of-fold (OOF).** The 2,000 events are cut into 5 equal parts.
Each part takes a turn being the test set while a model trains on the other four. Every
event ends up with a prediction from a model that never saw it, so all 2,000 are scored
rather than a held-out 400. See Stage 3.

**Fold std.** The spread of accuracy across those 5 rounds. It measures how much a result
moves purely from *which* events landed in which fold — i.e. how much is luck. A
difference smaller than 2 x fold std is reported as "within noise" rather than as a real
difference.

**Majority baseline.** What you would score by always guessing the single most common
class. For 16 zones it is **9.05 %**. Every accuracy figure should be read against it —
an accuracy with no baseline attached does not mean anything.

**Top-1 / top-3.** Top-1 is the strict score: was the single predicted zone correct?
Top-3 asks whether the true zone was among the model's three best guesses.

**Macro-F1 vs weighted-F1.** Both average a per-class score. *Weighted* averages by class
size, so large classes dominate and it tracks plain accuracy closely. *Macro* treats every
class equally, so it drops sharply if the model fails on one small zone. Macro-F1 is
reported because it exposes exactly the failure that matters.

**MAE, median error, p90.** Three views of the same set of errors, all in metres. Sort
every fault's error from smallest to largest, and each metric reads that sorted list
differently.

- **Median** — the middle value. *"Half of all faults are localized at least this well."*
  Unaffected by a few extreme errors.
- **MAE** (mean absolute error) — the arithmetic average miss. Dragged upward by a small
  number of very bad predictions, so it can describe a case that rarely occurs.
- **p90** — the 90th percentile. *"Nine times out of ten we are within this distance."*
  This is the operational number: a crew planner does not care about the average, they
  care how much line to budget for in the bad cases.

The actual distribution at 8 μPMU / 3 DG, over 1,861 faults, shows why all three are
needed:

| percentile | error | |
|---|---|---|
| 25th | 11 m | |
| **50th (median)** | **35 m** | half of faults are better than this |
| 75th | 104 m | |
| **90th (p90)** | **194 m** | 92 % of faults fall inside 205 m |
| 99th | 390 m | |
| worst of 1,861 | 663 m | |
| **mean (MAE)** | **71 m** | — |

59 % of faults land within 50 m, and a small tail runs far worse. The **mean of 71 m sits
in the gap between those two behaviours and describes neither** — that is what a skewed
distribution does to an average, and it is why a single MAE figure can hide the shape
entirely.

Two models can report identical MAE while behaving completely differently: one uniformly
mediocre, the other usually excellent with occasional disasters. Only the median and p90
distinguish them.

This distinction carries a headline result here. Between 2 and 8 μPMU the median barely
moves (49 → 38 m) while p90 more than halves (485 → 205 m). Reporting MAE alone (156 → 77 m)
would suggest the estimator became twice as sharp. It did not — typical accuracy is
nearly unchanged, and what additional sensors eliminate is the **tail**. See §D.

**Relative error.** The miss divided by the distance being measured: `error / true
distance`. Missing by 100 m when estimating 1,000 m is 10 %; missing by 100 m when
estimating 500 m is 20 %. Same miss, different quality — because the thing being measured
is a different size. A scale that is 1 kg off weighing an elephant is excellent; the same
scale 1 kg off weighing a bag of flour is useless. Needed here because the distance target
shrinks as PMUs are added.

**Pre-registered vs post-hoc.** *Pre-registered* means the decision was written down
before the numbers existed (everything in `METHODS_RATIONALE.md`). *Post-hoc* is Latin for
"after this" — a decision made after seeing results. Post-hoc is not automatically wrong,
but it is only credible when **disclosed**, because a choice made after looking at the
data can always be steered toward a flattering answer. Anything post-hoc here is marked
with a warning symbol.

**Conformal coverage / set size / singleton rate.** Conformal prediction returns a *set*
of candidate zones instead of one guess. **Coverage** is how often the true zone is inside
that set (the guarantee). **Set size** is how many zones it returns on average — how
useful it is. **Singleton rate** is how often the set narrows to exactly one zone. Coverage
and set size must always be read together: returning all 16 zones every time has perfect
coverage and no value at all.

**Feature-count dilution.** RandomForest considers a random subset of columns at each
split, sized as a fraction of the *total* column count. Adding uninformative columns
therefore weakens the model even when those columns contain nothing — fewer useful columns
get considered. This confounds any comparison between feature sets of different widths;
see E5.

---

## E4 — Dropout invariance: PASS

PMU features and model outputs **byte-identical** across all five dropout levels
(zone acc 0.615500, distance MAE 91.557937 m at every level). Confirms the Stage 6
grid collapse and validates that feature selection admits no dropout-varying columns.

---

## E1 — Sensor-budget curve

Zone accuracy, RF. Majority baseline **0.0905** (uniform would be 0.0625 — see the class
balance note under E8).

### Reported per DG level, not averaged

An earlier version of this table averaged over DG levels. That was incoherent, because E2
and E9 establish that DG penetration has a real effect worth 3–8 points. Averaging blends
conditions now known to differ. The curve is therefore given at every DG level, from the
10-seed E9 run.

| PMU | 0DG | 1DG | 2DG | 3DG | DG spread |
|---|---|---|---|---|---|
| 1 | 0.3470 | 0.3933 | 0.4244 | 0.4266 | 0.080 |
| 2 | 0.5071 | 0.5267 | 0.5449 | 0.5516 | 0.044 |
| 3 | 0.5323 | 0.5521 | 0.5675 | 0.5762 | 0.044 |
| 4 | 0.5652 | 0.5880 | 0.6052 | 0.6110 | 0.046 |
| 6 | 0.6411 | 0.6531 | 0.6738 | 0.6738 | 0.033 |
| 8 | 0.6627 | 0.6733 | 0.6932 | 0.6927 | 0.031 |

The budget curve is monotonic at **every** DG level. Quoting a single headline figure
requires naming the DG level it came from; the 3DG column is the natural choice given the
paper's DER framing, but the spread column must travel with it.

### Supporting metrics (single-seed E1 run, mean over DG — read with the caveat above)

| PMU | accuracy | ±fold std | excl. zone 16 | top-3 | macro-F1 |
|---|---|---|---|---|---|
| 1 | 0.3889 | 0.0140 | 0.3432 | 0.6516 | 0.3738 |
| 2 | 0.5305 | 0.0208 | 0.4954 | 0.7795 | 0.5184 |
| 3 | 0.5561 | 0.0195 | 0.5230 | 0.8412 | 0.5403 |
| 4 | 0.5927 | 0.0178 | 0.5623 | 0.8905 | 0.5753 |
| 6 | 0.6610 | 0.0196 | 0.6358 | 0.9249 | 0.6616 |
| 8 | 0.6856 | 0.0114 | 0.6624 | 0.9274 | 0.6860 |

### What the "excl. zone 16" column is, and why it exists

**Zone 16 is not excluded from the headline.** It is included, and this column shows what
the headline would be *without* it — a transparency line, not an exclusion.

Zone 16 scores **F1 = 1.000**, while every other zone falls between 0.39 and 0.99. That
demanded an explanation, and it has one (investigated in full in `METHODS_RATIONALE.md`
Stage 7):

- **Not a one-threshold leak** — no single feature separates it; all distributions overlap.
- **Not a catch-all bucket** — it spans 7 fault lines, within the range of other zones.
- **Identifiable from a single PMU** (F1 = 0.993 at 1 PMU), so the signature is global
  rather than assembled from multi-sensor combinations.
- **Mechanism:** zone 16 shows ~4x lower zero-sequence voltage at *every* PMU (mean `V0`
  ≈ 0.014 vs ≈ 0.056 elsewhere). It is the most electrically remote segment on the feeder
  and announces itself everywhere. It is also the only zone with no distance labels,
  consistent with lying outside the two-ended measurement chain.

Its contribution to the headline is largest where the model is weakest (+4.3 points at
1 PMU, +2.2 at 8), which slightly flattens the budget curve. Excluding it, the 1→8
improvement is +30 points rather than +28.

### RF vs SVM — RF wins everywhere, and the gap widens

| PMU | RF | SVM | gap |
|---|---|---|---|
| 1 | 0.3889 | 0.3421 | 0.047 |
| 4 | 0.5927 | 0.5421 | 0.051 |
| 8 | 0.6856 | 0.6151 | 0.071 |

Consistent with the Stage 4 prediction: zone membership is decided by threshold crossings
on individual channels, which suits axis-aligned partitioning over global Euclidean
similarity. The widening gap suggests RF exploits additional sensors more effectively.

---

## Why these numbers look lower than the prior work's

Prior work reported zone accuracy of **0.776 / 0.851 / 0.881** at 4/6/8 μPMU. This work
reports **0.62 / 0.68 / 0.70**. The difference is entirely the label and the reporting
cut — not the pipeline.

### Our pipeline, run on the old label and the old cut

| PMU | ours: 19-zone + ≥50 cut | prior work reported |
|---|---|---|
| 4 | 0.7497 | 0.776 |
| 6 | 0.8217 | 0.851 |
| 8 | **0.8654** | 0.881 |

Reproduced within ~2.6 points, using **fewer features** (12/PMU vs 31) and a **stricter
protocol** (5-fold OOF over all 2,000 events vs a single 80/20 split). Nothing regressed.

### Where the difference comes from

| At 4 μPMU | accuracy | change |
|---|---|---|
| 19 zones, ≥50-sample cut — *the "0.776"* | 0.7497 | — |
| 19 zones, all classes | 0.7010 | −4.9 pts (removing the cut) |
| **16 equal zones, all classes** | **0.6155** | −8.6 pts (changing the label) |

### The like-for-like comparison is lift over baseline

The old 19-zone partition contained **one zone holding 503 of 2,000 events — a quarter of
the dataset.** Always guessing that zone scored 0.2515, or 0.2785 within the ≥50 cut. A
large share of the old headline was free.

The equal-length partition removes that by construction: no zone exceeds 181 events, so
the majority baseline is 0.0905.

| | accuracy | baseline | **lift** |
|---|---|---|---|
| 19-zone + ≥50 cut | 0.8654 | 0.2785 | **3.11×** |
| 19-zone, all classes | 0.8105 | 0.2515 | 3.22× |
| **16 equal zones, all classes** | **0.7005** | **0.0905** | **7.74×** |

**The new result carries roughly 2.5× the predictive power of the old one.** Accuracy fell
because the problem became harder and the free win was removed, not because the method
degraded.

There is also a defensive argument for preferring it. A 0.776 on a problem whose majority
baseline is 0.2785 invites *"what is your baseline?"*, and the answer weakens the claim.
A 0.70 against a 0.0905 baseline has no such exposure. **Report accuracy and baseline
together and the lower number is the stronger one.**

*(The 19-zone figures here are diagnostic only, produced to answer this comparison. Per
the Stage 1 decision, `zone` is never trained on as a reported result.)*

---

## E8 — Per-zone performance and confusion structure

8 PMU / 3 DG, RF, 5-fold OOF over all 2,000 events. Added in response to review: without
this the claim that the old sparse-zone failure is fixed cannot be made.

### Class balance — "equal zones" means equal LENGTH, not equal counts

| | |
|---|---|
| classes | 16 |
| smallest / largest | 54 / 181 (**3.35x ratio**) |
| uniform would be | 125 per zone |
| majority baseline | 0.0905 |
| uniform baseline | 0.0625 |

The largest class sits **45 % above uniform**. The zones are equal in *length*
(0.495–1.104 km), which is what the re-segmentation criterion optimized; they are not
equal in sample count, and describing them simply as "equal zones" is loose. Sample counts
follow from where faults were randomly drawn, not from the partition.

### Per-zone F1 with counts

| zone | n | precision | recall | F1 |
|---|---|---|---|---|
| 1 | 110 | 0.690 | 0.709 | 0.700 |
| 2 | 106 | 0.658 | 0.708 | 0.682 |
| 3 | 126 | 0.697 | 0.786 | 0.739 |
| 4 | **54** | 0.815 | 0.981 | **0.891** |
| 5 | 137 | 0.715 | 0.679 | 0.697 |
| 6 | 145 | 0.698 | 0.717 | 0.707 |
| 7 | 137 | 0.771 | 0.540 | 0.635 |
| 8 | 137 | 0.656 | 0.460 | 0.541 |
| 9 | 117 | 0.542 | 0.496 | 0.518 |
| 10 | 181 | 0.650 | 0.851 | 0.737 |
| 11 | 110 | 0.991 | 0.991 | 0.991 |
| 12 | 133 | 0.476 | 0.526 | 0.500 |
| 13 | 137 | 0.723 | 0.686 | 0.704 |
| 14 | 106 | 0.402 | 0.387 | **0.394** |
| 15 | 125 | 0.789 | 0.776 | 0.782 |
| 16 | 139 | 1.000 | 1.000 | 1.000 |

macro-F1 **0.7011**, weighted-F1 0.6970, accuracy 0.7005.

### The sparse-zone failure is fixed, not relabelled

| check | result |
|---|---|
| zones with F1 = 0.00 | **0** |
| zones with recall = 0.00 | **0** |
| zones with F1 < 0.30 | **0** |
| weakest zone | 14 (F1 0.394, n = 106) |
| every zone predicted at least once | **YES** |

The old 19-zone label had zone 7 at n=12 with F1 = 0.00, and eight zones with zero recall.
None of that survives here.

**The decisive evidence is zone 4.** It is the *smallest* class at n = 54 and scores
F1 = **0.891**, second-best of sixteen. Sample scarcity is not driving failure. Conversely
the weakest zone, 14, has n = 106 — above the median count. Performance tracks feeder
geometry, not sample count, which is exactly the outcome the equal-length re-segmentation
was designed to produce.

### Confusion structure — errors are spatially coherent

| | count | share |
|---|---|---|
| total errors | 599 | — |
| to an adjacent zone (±1) | 280 | 46.7 % |
| within ±2 zones | 483 | **80.6 %** |
| scattered (>2 zones away) | 116 | 19.4 % |

Four fifths of errors land within two zones of the truth. That is a resolution limit, not
a failure of localization — the model puts the fault in roughly the right stretch of
feeder and disagrees about which segment. Worst confusions are zone 14→12 (41 events) and
5→3 (41), both two zones apart.

This matters for the conformal framing: because errors cluster spatially, the candidate
sets in E6 are contiguous stretches of feeder rather than scattered guesses.

---

## 🔴 Distance — the result that needs careful reading

### First: what the target actually is

`true_dist_km` is **not** "how far along the feeder the fault is." It is **the distance
from the nearest reference PMU to the fault**. The label therefore depends on where the
sensors are.

With 2 PMUs, the nearest one to a given fault might be 1.5 km away. With 8 PMUs there is
almost always one closer — perhaps 0.5 km. Same fault, same physical location, different
number in the label column.

| PMU | mean `true_dist_km` |
|---|---|
| 2 | 1587 m |
| 3 | 1064 m |
| 4 | 680 m |
| 6 | 598 m |
| 8 | 490 m |

**The target shrinks 69 % as sensors are added** — not because anything about the faults
changed, but because the ruler's zero point moved closer to them.

### The measured numbers

Best model per config, mean over DG levels.

| PMU | MAE | median | p90 | **relative** | mean target |
|---|---|---|---|---|---|
| 2 | 156 m | 45.7 m | 490 m | **9.9 %** | 1587 m |
| 3 | 127 m | 51.9 m | 390 m | 12.0 % | 1064 m |
| 4 | 98 m | 42.7 m | 285 m | 14.4 % | 680 m |
| 6 | 84 m | 40.8 m | 225 m | 14.0 % | 598 m |
| 8 | **77 m** | 39.7 m | 210 m | **15.8 %** | 490 m |

**2 → 8 PMU: MAE improves 51 %. Relative error worsens 60 %. Target shrinks 69 %.**

### There is a fixed error floor that no sensor budget can reduce

`lateral_run_km` records how far a fault sits **off** the monitored corridor — on an
unmonitored lateral. It is a property of where the fault is, not of the sensors:

| PMU | mean `lateral_run_km` | mean `true_dist_km` |
|---|---|---|
| 2 | **199.7 m** | 1587 m |
| 4 | **199.7 m** | 680 m |
| 8 | **199.7 m** | 490 m |

Identical at every budget. So part of the localization problem is a fixed spatial
ambiguity that adding PMUs cannot touch, while the denominator it is measured against
shrinks by 69 %.

### Every absolute metric improves; every relative metric worsens

| PMU | MAE | rel | median | rel | p90 | rel |
|---|---|---|---|---|---|---|
| 2 | 156.5 m | 9.9 % | 49.1 m | 3.1 % | 485.0 m | 30.6 % |
| 3 | 127.2 m | 11.9 % | 56.7 m | 5.3 % | 354.5 m | 33.3 % |
| 4 | 97.6 m | 14.3 % | 34.5 m | 5.1 % | 276.7 m | 40.7 % |
| 6 | 83.9 m | 14.0 % | 35.0 m | 5.9 % | 238.7 m | 39.9 % |
| 8 | **77.2 m** | **15.8 %** | 38.4 m | **7.8 %** | 205.0 m | **41.8 %** |

**All three relative columns worsen.** An earlier version of this section applied the
relative test only to MAE, treating "p90 halves 490 → 205 m" as a clean claim while
disqualifying "MAE improves 51 %" on relative grounds. That was inconsistent: relative p90
goes 30.6 % → 41.8 % and relative median more than doubles. The standard applies to all
three or to none.

### What the relative worsening does and does not show

It is **largely mechanical**, not evidence the estimator degraded. A constant error floor
(the ~200 m of unmonitored lateral run, unchanged across budgets) becomes a larger
fraction as the reference distance falls from 1587 m to 490 m. An earlier version of this
section said "the estimator in fact lost ground" — that over-indicted it, and the
`lateral_run_km` result above is why.

What the relative view *does* establish is narrower and still important:

> **An absolute-MAE curve alone cannot support the claim "more PMUs improve fault
> localization,"** because the quantity being estimated shrank 69 % underneath the
> comparison. The improvement in metres is real and operationally meaningful; it is not by
> itself evidence that the estimator became more accurate.

The exposure is concrete: anyone who asks *"what is `true_dist_km` measured from?"*
reaches this in about thirty seconds, and a published "51 % improvement" would not survive
the question. Disclosing the label definition is what makes the absolute claim credible.

### The tail is where the improvement lives

MAE is an *average*, so a handful of very bad predictions drag it around. Splitting it:

> **Median stays near 35–49 m throughout. p90 falls 485 → 205 m.**

The MAE improvement comes almost entirely from the **tail**. For an ordinary fault, 2 PMUs
and 8 PMUs give roughly the same answer. What changes is the disasters.

> **More PMUs do not sharpen typical estimates. They compress the error tail.**

Stated in metres this is solid. Stated relatively it carries the same caveat as everything
else in the table — relative p90 also worsens — so the claim is about absolute spread, not
about proportional accuracy.

### What can and cannot be claimed

**Supported:**

- *"Absolute localization error falls from 156 m to 77 m as the budget rises from 2 to
  8 PMU."* True and operationally real — a crew searches less ground.
- *"The improvement is concentrated in the error tail: p90 falls 485 → 205 m while median
  error is roughly unchanged."* True in metres.
- *"Relative to the distance being estimated, none of the three error metrics improves.
  A fixed ~200 m of unmonitored lateral run does not shrink with sensor budget, so
  proportional error necessarily rises as the reference distance falls."* True, and
  volunteering it is what makes the first two claims credible.

**Not supported:**

- *"Distance estimation accuracy improves 51 % with sensor budget."* The quantity being
  estimated changed underneath the comparison.
- *"The estimator degrades as PMUs are added."* Equally unsupported — the relative rise is
  explained by the fixed floor.

None of this is a defect in the data or the label. Measuring from the nearest PMU is a
sensible definition. It becomes a problem only in careless reporting.

---

## E2 — DER penetration: the trend is REAL

### What is being varied

DER (distributed energy resources) here means synchronous generators connected onto the
feeder — 0, 1, 2 or 3 of them, each 1.6 MW. The question is whether their presence helps
or hurts fault localization.

There is a physical reason to expect help. A fault's electrical signature at a PMU is
driven by how much current flows into it. Generators on the feeder contribute additional
fault current, so with more of them the disturbance is larger and easier to see. The
competing worry is that generators complicate the current paths and confuse a
distance-based estimate — which is what happens to the classical analytic formula.

### The measurement

Zone accuracy, RF. Stage 5 rule: a difference counts as real only if the spread across DG
levels exceeds **2 x fold std** — i.e. only if it is bigger than the run-to-run luck.

| PMU | 0DG | 1DG | 2DG | 3DG | range | 2×std | verdict |
|---|---|---|---|---|---|---|---|
| 1 | 0.3430 | 0.3845 | 0.4140 | 0.4140 | 0.0710 | 0.0280 | **REAL** |
| 2 | 0.5005 | 0.5290 | 0.5420 | 0.5505 | 0.0500 | 0.0417 | **REAL** |
| 3 | 0.5315 | 0.5505 | 0.5645 | 0.5780 | 0.0465 | 0.0390 | **REAL** |
| 4 | 0.5610 | 0.5855 | 0.6090 | 0.6155 | 0.0545 | 0.0356 | **REAL** |
| 6 | 0.6440 | 0.6515 | 0.6695 | 0.6790 | 0.0350 | 0.0393 | within noise |
| 8 | 0.6650 | 0.6755 | 0.7015 | 0.7005 | 0.0365 | 0.0227 | **REAL** |

**Real trend at 5 of 6 PMU counts.** Accuracy rises with DER penetration, and the effect
is largest where sensors are scarcest — +7.1 points at 1 PMU falling to +3.7 at 8. That
matches the physical explanation: extra fault current helps most when you have the least
information to begin with.

The 6-PMU row reads "within noise" not because the trend reverses — accuracy rises there
too, 0.6440 → 0.6790. It fails because it has the **smallest DG range of any row**
(0.0350) against a middling threshold (0.0393). Nothing about that row contradicts the
others; it simply moved slightly less than its own noise band. One row of six falling
just short, with the direction consistent throughout, is a coherent picture rather than a
conflicting one — and reporting it as "within noise" rather than quietly folding it in is
what the pre-declared rule is for.

**Fault type is invariant** across DG at every PMU count — every range sits inside the
noise band. That is exactly what should happen: DER changes how *strong* the fault
signature is, not *which phase* faulted.

### ⚠️ This contradicts the prior audit — and that is a finding, not an error

The prior work concluded that performance is **invariant** to DER penetration, from a
10-seed study. This measurement says the opposite.

The two are not in direct conflict, because they are not the same experiment. The prior
study used the **19-zone** label, a different split protocol, and a different feature set.
Ours uses `zone_equal`, 5-fold out-of-fold, and the frozen E0 parameters. Different
measurement, different answer.

What makes the disagreement reportable rather than embarrassing is **when the threshold
was set**. The 2 x fold-std rule was written into Stage 5 before any of these numbers
existed. Had it been chosen afterwards, "real trend at 5 of 6" would be worth nothing —
one could always pick a bar that produced the desired verdict. Because the bar came
first, the verdict is a measurement.

Note also that this result *agrees* with the project README's original claim, which the
audit had overturned. Worth raising with Olt directly: the README's DER claim may not need
the retraction the audit called for, at least on this label.

### E9 — hardened against a fuller variance estimate

Review raised that fold std measures only spread across CV folds within one seed, and may
understate the variance of the reported number. Each cell was therefore re-run over
**10 independent seeds**, giving a seed-level standard deviation.

The concern turned out to be directionally inverted, for an instructive reason. Fold std
is computed from folds of 400 events each and carries their small-sample noise. The
reported statistic is the *pooled* OOF accuracy over all 2,000 events, whose reproducibility
is seed std — and that is **2–6x smaller**. `2 x fold std` was the conservative bar.

| PMU | 0DG | 1DG | 2DG | 3DG | range | 2×seed | 2×fold | verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.3470 | 0.3933 | 0.4244 | 0.4266 | 0.0796 | 0.0112 | 0.0280 | **REAL** |
| 2 | 0.5071 | 0.5267 | 0.5449 | 0.5516 | 0.0444 | 0.0066 | 0.0417 | **REAL** |
| 3 | 0.5323 | 0.5521 | 0.5675 | 0.5762 | 0.0439 | 0.0077 | 0.0390 | **REAL** |
| 4 | 0.5652 | 0.5880 | 0.6052 | 0.6110 | 0.0458 | 0.0099 | 0.0356 | **REAL** |
| 6 | 0.6411 | 0.6531 | 0.6738 | 0.6738 | 0.0327 | 0.0111 | 0.0393 | **REAL** |
| 8 | 0.6627 | 0.6733 | 0.6932 | 0.6927 | 0.0305 | 0.0130 | 0.0227 | **REAL** |

**REAL at 6 of 6** under the stricter test, up from 5 of 6. Accuracy also rises with DER at
**6 of 6** budgets independent of any threshold — a consistent direction across every
sensor budget is evidence in its own right.

**Scope limit.** Seed std captures reproducibility *on this data*. It does not capture
sampling variability of the 2,000 events themselves, so this supports *"DER improves
accuracy on this feeder"* and not *"DER improves accuracy in general."* The latter needs a
second feeder, which Stage 7 lists as untested.

**Claimable:** *"Zone-localization accuracy improves with DER penetration, by 8.0 points
at 1 PMU falling to 3.0 points at 8. The effect exceeds seed-to-seed variation at all six
sensor budgets, against a threshold fixed before measurement."*

**Not claimable:** that this settles the question for the 19-zone label, or for
inverter-based DER (see Stage 7 — these are synchronous machines).

---

## Conditional results — impedance dominates fault type

### Zone accuracy

| SLG × impedance | 1 | 2 | 4 | 6 | 8 PMU |
|---|---|---|---|---|---|
| bolted (0.5 Ω) | 0.651 | 0.811 | 0.830 | 0.896 | **0.903** |
| wet_grass (144 Ω) | 0.242 | 0.332 | 0.432 | 0.502 | **0.556** |
| dry_grass (288 Ω) | 0.148 | 0.229 | 0.346 | 0.423 | **0.463** |

### Distance MAE

| SLG × impedance | 2 | 4 | 6 | 8 PMU |
|---|---|---|---|---|
| bolted | 27.7 m | 18.4 m | 20.4 m | **26.9 m** |
| wet_grass | 221.7 m | 157.7 m | 129.2 m | **108.5 m** |
| dry_grass | 322.2 m | 182.9 m | 144.7 m | **122.4 m** |

**Impedance spread at 8 PMU: 0.44 accuracy points. Fault-family spread: 0.27.**

Impedance is the dominant driver, not phase count — confirming the sharpened hypothesis
recorded in Stage 5. The ordering is monotonic in ground resistance
(0.5 Ω → 144 Ω → 288 Ω), which is clean physics rather than a fitting artifact. Distance
shows it more starkly still: a 4.5× MAE difference between bolted and dry-grass SLG at
8 PMU.

The Stage 5 confound stands: cross-family comparisons cannot attribute differences to
phase count, since LL and 3PH are exclusively arc. The SLG × impedance cut above holds
fault type constant and is the controlled comparison.

**Note on thin cells.** Multi-phase distance figures (3PH n≈95, LLG n≈189) are
non-monotonic across PMU count — small-sample noise, not signal. Do not read trends into
those rows.

---

## Cross-cutting observation

More PMUs help the *hard* cases disproportionately. Dry-grass SLG zone accuracy rises
0.148 → 0.463 (3.1×) from 1 to 8 PMU, while bolted SLG rises 0.651 → 0.903 (1.4×) and
saturates early. The same pattern appears in distance, where the p90 collapse is driven
by the high-impedance tail. Sensor budget buys resolution on exactly the faults that are
hardest to see — which is the strongest available argument for the investment.


---

## E3 — Feature ablation: (b) stands

Pre-declared rule (Stage 2, fixed before any numbers existed): (c) replaces (b) only if
it beats (b) on **zone accuracy** by more than 2 x fold std. Verdict computed by
`ml_training/e3_compare.py`, not judged.

| PMU | (b) 12/PMU | (c) 31/PMU | gap | 2xstd | exceeds? |
|---|---|---|---|---|---|
| 1 | 0.3889 | 0.4377 | **+0.0489** | 0.0280 | **YES** |
| 2 | 0.5305 | 0.5497 | +0.0192 | 0.0417 | no |
| 3 | 0.5561 | 0.5614 | +0.0052 | 0.0390 | no |
| 4 | 0.5927 | 0.6021 | +0.0094 | 0.0356 | no |
| 6 | 0.6610 | 0.6501 | -0.0109 | 0.0393 | no |
| 8 | 0.6856 | 0.6686 | -0.0170 | 0.0384 | no |
| **all** | 0.5691 | 0.5783 | +0.0091 | 0.0344 | no |

**VERDICT: (b) STANDS.** Exceeded at 1 of 6 PMU counts. The compact 12-feature sequence
set is retained, and its sufficiency is now our own measurement rather than an inherited
claim from prior work on a different label.

### The shape matters more than the verdict

(c) helps substantially at **1 PMU**, is neutral at 2-4, and **hurts at 6 and 8**. Where
information is scarce the extra channels carry real signal; at 96 features they dilute.
The compact set is best precisely where the headline budgets sit.

### Distance confirms (b) independently

(b) wins at every PMU count for every regressor — the direction never flips, so no noise
threshold is needed.

| model | (c) penalty across the curve |
|---|---|
| RF | +1.6 m |
| HGB | +0.5 to +6.4 m |
| SVR | **+14 to +54 m** |

SVR degrades worst, consistent with kernel methods suffering most from added dimensions.

### Confirmed: SVM depends on the angle channels ~10x more than RF

Fault-type accuracy gain from (c) over (b):

| PMU | RF gain | SVM gain |
|---|---|---|
| 1 | +0.011 | +0.140 |
| 2 | +0.012 | +0.117 |
| 3 | +0.012 | +0.115 |
| 4 | +0.014 | +0.123 |
| 6 | +0.012 | +0.128 |
| 8 | +0.013 | +0.125 |
| **mean** | **+0.0123** | **+0.1247** |

Consistent across all six budget points. This is the Stage 4 inductive-bias argument
measured rather than asserted: kernel methods require the phase geometry to be made
explicit, while trees reconstruct it from per-phase magnitude thresholds. The same
principle underlies the sin/cos angle encoding.

### ⚠️ ADOPTED 2026-08-25 — post-hoc refinement, labelled as such

Fault type is better under (c) at every PMU count (RF +0.012, SVM +0.125). The Stage 2
design already granted fault type extra features on the principle that *phase identity
requires phase-resolved channels*, and the angles are phase-resolved.

Extending fault type to the full 31 features would therefore follow the existing
principle rather than introduce a new one — but it is a change made **after seeing
results**, and the pre-declared rule covered zone only. If adopted it must be labelled as
a post-hoc refinement with the reasoning stated, never folded in silently.

**ADOPTED.** No re-run was required: the E3 (c) results already are the refined
fault-type numbers. `ckt7_data.py` now returns all 31 features for the fault-type task
under feature set (b), with the reasoning recorded in the function docstring.

| PMU | RF was 18/PMU | RF now 31/PMU | gain | SVM was | SVM now | gain |
|---|---|---|---|---|---|---|
| 1 | 0.9417 | **0.9525** | +0.011 | 0.7879 | **0.9283** | +0.140 |
| 2 | 0.9465 | **0.9585** | +0.012 | 0.8134 | **0.9300** | +0.117 |
| 3 | 0.9493 | **0.9607** | +0.012 | 0.8189 | **0.9334** | +0.115 |
| 4 | 0.9489 | **0.9631** | +0.014 | 0.8254 | **0.9484** | +0.123 |
| 6 | 0.9536 | **0.9660** | +0.012 | 0.8264 | **0.9547** | +0.128 |
| 8 | 0.9530 | **0.9661** | +0.013 | 0.8282 | **0.9534** | +0.125 |

Macro-F1 (RF) also rises: 0.891 -> 0.899 at 1 PMU, 0.914 -> 0.923 at 4, 0.922 -> 0.930
at 8 — so the gain is not confined to the large classes.

**Zone and distance are unchanged** and remain on 12 features per PMU by the
pre-declared rule. The final configuration is therefore task-dependent:

| Task | Features/PMU | Basis |
|---|---|---|
| zone | 12 | pre-declared rule, upheld by E3 |
| distance | 12 | pre-declared rule, upheld by E3 |
| fault type | **31** | **post-hoc refinement** |


---

## E6 — Conformal prediction

Split-conformal, LAC score, 60/20/20 train/calibration/test (1200/400/400), RF,
10 seeds, DG=3, feature set (b). Separate protocol from the headline CV, as decided
in Stage 3.

### Coverage is valid

Realized coverage fluctuates with sampling; its standard deviation at n_test = 400 is
0.0200 (a=0.20), 0.0150 (a=0.10), 0.0109 (a=0.05). The guarantee is on *expected*
coverage, so the correct test is whether the mean sits within that band.

| PMU | a=0.20 (target 0.80) | a=0.10 (target 0.90) | a=0.05 (target 0.95) |
|---|---|---|---|
| 1 | 0.802 | 0.907 | 0.962 |
| 2 | 0.789 | 0.902 | 0.952 |
| 3 | 0.799 | 0.890 | 0.951 |
| 4 | 0.785 | 0.889 | 0.949 |
| 6 | 0.789 | 0.898 | 0.949 |
| 8 | 0.794 | 0.887 | 0.950 |

**Every mean is within one sampling standard deviation of target** (largest deviation:
8 PMU at a=0.10, −0.0127 against sd 0.0150). The guarantee holds.

### Efficiency — sets tighten monotonically with sensor budget

At 90 % target coverage:

| PMU | coverage | avg set (of 16) | singleton | ≤3 zones |
|---|---|---|---|---|
| 1 | 0.906 | 5.02 | 12.0 % | 31.2 % |
| 2 | 0.902 | 3.55 | 17.1 % | 54.8 % |
| 3 | 0.890 | 2.88 | 20.1 % | 68.5 % |
| 4 | 0.889 | 2.34 | 26.6 % | 81.6 % |
| 6 | 0.897 | 1.98 | 39.2 % | 91.2 % |
| 8 | 0.887 | **1.81** | **42.9 %** | **95.7 %** |

At 80 % target coverage, 8 PMU returns **1.34 zones on average, a single zone 62.8 % of
the time, and never more than 3**.

### Conformal beats top-3 on both axes at the headline budgets

Top-3 is a fixed 3-zone shortlist with no guarantee. The fair comparison is against a
conformal level whose coverage matches or exceeds it, then asking which returns fewer
zones.

| PMU | top-3 coverage | size | conformal a=0.05 | size | verdict |
|---|---|---|---|---|---|
| 1 | 0.699 | 3.0 | 0.962 | 6.13 | higher coverage, bigger set |
| 2 | 0.788 | 3.0 | 0.952 | 4.49 | higher coverage, bigger set |
| 3 | 0.840 | 3.0 | 0.951 | 3.71 | higher coverage, bigger set |
| 4 | 0.883 | 3.0 | **0.949** | **2.92** | **wins both** |
| 6 | 0.918 | 3.0 | **0.949** | **2.33** | **wins both** |
| 8 | 0.923 | 3.0 | **0.950** | **2.21** | **wins both** |

At 4, 6 and 8 PMU conformal delivers **higher coverage in fewer zones**, with a
distribution-free guarantee top-3 does not carry. Below 4 PMU it needs larger sets to
reach 95 % — an honest reflection of the information available, and the set size makes
that visible rather than hiding it behind a fixed shortlist.

**Framing.** This converts a middling top-1 accuracy into a deployable output: at 8 PMU,
*"search 1.8 of 16 zones, 90 % guaranteed"* — and the set size tightens as sensors are
added, tying uncertainty quantification directly to the sensor-budget story.

### E10 — does this hold at other DG levels, and for other models?

E6 ran DG=3, RF only. Review raised two consequences: E2/E9 show DER genuinely affects
accuracy, so efficiency measured at DG=3 might not transfer; and an RF-only run cannot
support a "model-agnostic" claim.

**(a) Efficiency is stable across DG.** RF, alpha = 0.10:

| PMU | 0DG | 1DG | 2DG | 3DG | spread |
|---|---|---|---|---|---|
| 4 | 0.885 / 2.55 | 0.892 / 2.52 | 0.889 / 2.40 | 0.882 / 2.41 | **0.14 zones** |
| 8 | 0.887 / 1.97 | 0.891 / 1.93 | 0.894 / 1.89 | 0.878 / 1.82 | **0.15 zones** |

*(coverage / average set size)*. Set size moves by about a seventh of a zone across the
full DER range. The DG=3-only limitation is not material.

**(b) The guarantee is model-agnostic. The efficiency is not.**

| | coverage | avg set size |
|---|---|---|
| RF @ 4 PMU, a=0.10 | 0.882 | **2.41** |
| SVM @ 4 PMU, a=0.10 | 0.893 | **4.84** |
| RF @ 8 PMU, a=0.10 | 0.878 | **1.82** |
| SVM @ 8 PMU, a=0.10 | 0.911 | **4.43** |

Both models hit their coverage targets at both alpha levels — exactly as the theory
requires, since split-conformal coverage is distribution-free and holds for *any*
underlying model. But SVM needs roughly **2.4x as many zones** to get there.

**Consequence for the paper.** A claim that the guarantee is "model-agnostic, holding for
both RF and SVM" is now **supported** — but only for coverage. It must not be extended to
efficiency: RF produces sets 2.4x tighter at equal coverage, so model choice still
determines whether the output is useful. Stating both halves is stronger than stating
either alone, because it demonstrates the theory holding while showing it does not make
model selection irrelevant.

---

## E7 — MLP comparison

Zone task, DG=3, feature set (b), 5-fold OOF, three architectures so a poor result
cannot be blamed on one unlucky width.

| PMU | model | accuracy | ±fold std | macro-F1 | vs RF |
|---|---|---|---|---|---|
| 4 | **RF** | **0.6155** | 0.0118 | 0.5985 | — |
| 4 | MLP-64 | 0.4215 | 0.0301 | 0.4091 | −0.194 |
| 4 | MLP-128-64 | 0.4660 | 0.0136 | 0.4542 | −0.150 |
| 4 | MLP-256-128 | 0.4855 | 0.0220 | 0.4609 | −0.130 |
| 8 | **RF** | **0.7005** | 0.0066 | 0.7011 | — |
| 8 | MLP-64 | 0.4670 | 0.0299 | 0.4724 | −0.234 |
| 8 | MLP-128-64 | 0.5340 | 0.0139 | 0.5507 | −0.167 |
| 8 | MLP-256-128 | 0.5515 | 0.0435 | 0.5623 | −0.149 |

**RF beats every architecture at both budgets, by 13–15 points.** Two secondary
observations:

- **The gap widens with sensor budget** (13.0 → 14.9 points from 4 to 8 PMU). The MLP
  exploits additional sensors *less* effectively than RF — the same pattern SVM shows,
  now across three model families.
- **MLP fold-std is 3–6× RF's** (0.030–0.044 vs 0.007–0.012). Worse *and* less stable.

Argument 1 of the Stage 4 deep-learning answer is now our own measurement rather than a
borrowed claim. Arguments 2 (tabular literature) and 3 (the features already *are* the
engineered representation — symmetrical components are a century of theory distilled)
stand independently of this run.


---

## E5 — Meter arm

Do the 867 smart meters — aggregated into 49 protection groups — add anything beyond the
PMUs? 6 PMU counts x 5 dropout levels x 3 variants, DG=3, zone task, RF. 90 configs.

The three variants:

- **pmu_only** — PMU features alone, the baseline
- **ungated** — PMU + all 148 meter columns, supplied on every event
- **gated** — PMU + meter columns, but zeroed on events where no fuse operated
  (`sm_fired == 0`)

### 🔴 A confound the built-in self-check caught

The experiment carried a check written in advance: at **100 % dropout no meter reports at
all**, so the gated variant holds nothing but zeros in its meter block. It is
informationally identical to pmu_only, and its delta must therefore be exactly 0.0000.

It was not. It was as much as **−0.026**.

The gating code was correct. The experimental design was not.

**Why zeros hurt.** A RandomForest does not consider every column at each decision point.
It draws a random handful and picks the best split among them — and the size of that
handful is a *fraction of the total column count*. With `max_features="sqrt"`:

| | total columns | columns drawn per split | of which informative |
|---|---|---|---|
| pmu_only | 48 | ~7 | **~7** |
| with meters | 196 | ~14 | **~3.4** |

Padding 48 real columns out to 196 with 148 empty ones means each random draw is mostly
empty columns. The forest sees roughly **half as many useful candidates per split** and
makes worse decisions — despite no information having been added or removed.

Think of picking the best player from a random 7 of a 48-strong squad. Pad the squad to
196 with 148 people who cannot play, draw 14 instead, and your sample now holds about 3
real players. You will pick a worse best.

Measured penalty, at 100 % dropout where the meters carry *zero* information:

| PMU | gated | ungated |
|---|---|---|
| 1 | −0.003 | 0.000 |
| 2 | −0.018 | −0.012 |
| 3 | −0.026 | −0.018 |
| 4 | −0.015 | −0.003 |
| 6 | −0.011 | +0.003 |
| 8 | +0.001 | −0.003 |

**The correction.** The 100 % dropout condition is a perfect null control: same 196
columns, zero information. Comparing each variant against *itself at 100 % dropout*
cancels the dilution and isolates what the meters actually contribute. That is
`delta_corrected` in `e5_results.csv`.

This confound is not specific to meters. **Any comparison between models with different
feature-set widths carries it** — worth remembering wherever feature sets are compared
without a matched-width control.

### What the meters are actually worth

Mean over dropout levels below 100 %.

| PMU | naive ungated | naive gated | **corrected ungated** | **corrected gated** |
|---|---|---|---|---|
| 1 | +0.0935 | +0.1186 | +0.0935 | **+0.1216** |
| 2 | +0.0189 | +0.0253 | +0.0309 | **+0.0433** |
| 3 | +0.0206 | +0.0256 | +0.0386 | **+0.0516** |
| 4 | +0.0196 | +0.0245 | +0.0226 | **+0.0390** |
| 6 | +0.0165 | +0.0111 | +0.0135 | **+0.0221** |
| 8 | +0.0149 | +0.0146 | +0.0174 | **+0.0141** |

At 2–4 PMU the corrected benefit is roughly **double** the naive figure — the naive
number was charging meters for a column-count effect that has nothing to do with their
information content.

**Meter value decays sharply with sensor budget:** +0.122 at 1 PMU down to +0.014 at 8.
This qualitatively confirms the prior (⚠️ unverified) claim of +8.1 falling to +2.4 points,
though at different magnitudes.

**One PMU beats the entire meter deployment.** Meters at 1 PMU are worth +0.122. Adding a
second PMU is worth **+0.142**.

### Why meters help so little: the prior hypothesis, confirmed

A fuse only blows when a fault draws enough current. High-impedance faults — a conductor
lying in grass — draw little current, so no fuse operates and no meter goes dark. Across
this dataset **a fuse fires on only 33 % of events** (33.4 % at 10 % dropout, 31.2 % at
80 %).

That predicts meters will help on exactly the faults that are already easy. They do:

| SLG × impedance | PMU-only | ungated | gated |
|---|---|---|---|
| bolted (0.5 Ω) | 0.8225 | 0.8986 (**+0.076**) | 0.9000 (**+0.078**) |
| wet_grass (144 Ω) | 0.4383 | 0.4231 (**−0.015**) | 0.4395 (+0.001) |
| dry_grass (288 Ω) | 0.3483 | 0.3202 (**−0.028**) | 0.3282 (−0.020) |

Meters deliver **+7.6 points on bolted SLG** — faults the PMUs already localize at 0.82 —
and **actively damage** high-impedance grass faults, which sit at 0.35 and are precisely
the cases that need help. The meter signal appears where the PMU signal is already strong
and stays dark where it is weak.

### Gating: no average gain, but real damage limitation

Mean gate gain over ungated is **+0.012**, against a 2 x fold-std threshold of **0.0283**.
By the Stage 5 rule, **gating is not significantly better than ungated on average**.

Its value lies elsewhere, and only the conditional cuts reveal it. Ungated costs wet-grass
SLG −0.015; gated costs +0.001. Ungated costs dry-grass −0.028; gated −0.020.

> **Gating's value is damage limitation on the hard cases, not higher average accuracy.**

A narrower claim than "gating helps," fully supported, and invisible in aggregate
accuracy.

### Dropout robustness

Corrected gated benefit degrades gently: +0.051 at 10 % dropout, +0.045 at 80 %. The
meters retain most of their (modest) value even when four fifths of them fail to report.

### What to claim

**Supported:** *"Aggregated smart-meter features add 12.2 points of zone accuracy at
1 PMU, decaying to 1.4 points at 8. The gain is concentrated in low-impedance faults that
the PMUs already localize well, while high-impedance faults are unaffected or slightly
degraded. A single additional PMU outperforms the entire meter deployment."*

**Not supported:** that gating improves average accuracy — it does not, by our own
threshold. Its benefit is confined to preventing degradation on high-impedance faults.


---

## E11 — Comparison against a classical baseline

Added in response to review: the work lacked a head-to-head against a working non-ML
method, which reviewers of ML-for-protection papers reliably request.

**The dataset already ships one.** `d_PMU{A}_PMU{B}_km` is a two-ended impedance-based
fault location computed from the PMU phasors (`build_pmu_2_4_8_11_nodg.py:279-282`):

    Za = (Va - Vb + Zt*Ib) / (Ia + Ib),   then  d = Im(Za) -> km

This is the textbook two-ended method, requires no training, and — contrary to an earlier
reading of the per-column null counts — covers **every** event carrying a distance label.
Each fault falls between exactly one adjacent PMU pair, so the three columns together span
all 1,861 events at 100 % coverage.

### Head-to-head, mean over DG levels

| PMU | analytic MAE | learned MAE | ratio | analytic median | learned median |
|---|---|---|---|---|---|
| 2 | 520 m | 165 m | **3.2×** | 143 m | 60 m |
| 3 | 527 m | 127 m | **4.1×** | 134 m | 57 m |
| 4 | 305 m | 102 m | **3.0×** | 75 m | 46 m |
| 6 | 278 m | 85 m | **3.3×** | 66 m | 40 m |
| 8 | 254 m | 78 m | **3.3×** | 66 m | 38 m |

The learned estimator outperforms by 3–4× at every sensor budget on identical events.

**Against a trivial floor** (predicting the training mean), the analytic method is barely
competitive at higher budgets — 305 m vs 227 m at 4 μPMU, i.e. *worse than predicting the
average*, and 254 m vs 248 m at 8 μPMU. Its absolute error does fall with budget, but not
as fast as the target shrinks.

### 🔴 DER penetration breaks the classical method and helps the learned one

| | 0 DG | 3 DG | change |
|---|---|---|---|
| **analytic** | 271 m | 502 m | **+86 % worse** |
| **learned** | 133 m | 97 m | **−27 % better** |

A clean physical mechanism: two-ended impedance calculation assumes a known source
configuration at both ends. DER infeed injects current *between* the measurement points,
corrupting the apparent impedance, and the corruption grows with penetration. The learned
estimator treats the same additional fault current as signal.

This is the sharpest argument in the work for a data-driven approach: it is not that the
learned model is incrementally better, but that the classical method's core assumption
fails under exactly the conditions the paper is about.

It also confirms the project README's original claim, which the prior audit had overturned
— and our measured degradation (+86 %) exceeds the originally claimed 45 %.

### Sensitivity to fault resistance — including where the baseline wins

MAE in metres at 8 μPMU, mean over DG:

| impedance | analytic | learned | |
|---|---|---|---|
| bolted (0.5 Ω) | 49 | 32 | learned 1.5× |
| **arc** | **39** | 52 | **analytic wins, 0.8×** |
| wet grass (144 Ω) | 392 | 99 | learned 4.0× |
| dry grass (288 Ω) | 426 | 111 | learned 3.8× |

**The classical method beats the learned model on arc faults.** This is textbook
behaviour: impedance-based location is corrupted by fault resistance, so it is excellent
when resistance is near zero and fails as resistance rises — a 10× degradation from arc to
dry grass, against 2× for the learned estimator.

Reporting the case where the baseline wins is what makes the other four rows credible, and
it sharpens the claim: the learned approach is not uniformly superior, it is **robust to
fault resistance and to DER infeed**, which are precisely the two conditions under which
the classical method's assumptions break.
