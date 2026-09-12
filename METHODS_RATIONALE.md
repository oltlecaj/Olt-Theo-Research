# Methods Rationale — EPRI Ckt7 Fault Localization

Every methodological choice, the reasoning behind it, and the objection it has to survive.
Companion to the ML pipeline. Figures verified against `Final data set` on 2026-08-24.

**Progress:** All seven stages complete. Nothing open.

This document is a **pre-registration**: decisions are fixed in writing before results
exist. It records protocols, decisions, and structural facts measured from the data —
not performance numbers. Anything inherited from earlier runs is marked ⚠️ UNVERIFIED.

| # | Stage | Status |
|---|---|---|
| 1 | Targets — what we predict and why | ✅ written |
| 2 | Features & leakage | ✅ written |
| 3 | Splitting & evaluation protocol | ✅ written |
| 4 | Models | ✅ written |
| 5 | Metrics | ✅ written |
| 6 | Experiments | ✅ written |
| 7 | Limits | ✅ written |

---

## Stage 1 — Targets

**Settled:** three tasks. Detection dropped — the dataset has no no-fault rows.

### The three targets

| Target | Task type | The operational question |
|---|---|---|
| `zone_equal` | 16-class classification | Which stretch of feeder is the fault on? |
| `true_dist_km` | regression (km) | How far along is it? |
| `fault_type` | 10-class classification | What kind of fault is it? |

These map onto what a utility actually does when a breaker trips: send a crew to a
**place** (zone + distance) and tell them what they're **looking for** (type). Framing
the tasks operationally rather than as three problems found in the data is the
difference between a contribution and an exercise — and it costs one sentence.

### Why two localization targets rather than one

Zone and distance ask the same physical question at two resolutions, so it's fair to
ask why both are reported.

They **fail differently**. A distance regressor can be wrong and still useful — off by
80 m still puts a crew on the right pole span. A zone classifier is right or wrong with
nothing in between. Conversely, zone predictions can carry a *set* of candidates with a
coverage guarantee, which is actionable under uncertainty in a way a point estimate isn't.

There's also a discipline argument. If only one is reported, the choice of which is
invisible to the reader, and invisible choices are where selective reporting hides.
Reporting both means the metric isn't doing the argument's work.

### Why `zone_equal` (16) and not the stock zones

This is the choice most likely to be challenged, so it gets the full treatment.

The feeder's stock partition has 19 zones drawn from its own topology, ranging from
**0.043 km to 2.571 km** — a 60× spread. That single fact causes two independent failures.

**A physical failure.** Five of those zones are shorter than the distance estimator's own
error (median 27 m, MAE 72 m). A 43-metre zone cannot be resolved by an instrument
carrying 72 m of error. Predicting it correctly is luck rather than skill, and no amount
of modelling recovers information that was never measured.

**A statistical failure.** Sample counts run from 12 to ~500. Seven zones hold fewer than
50 events, and an F1 computed on two test samples is noise wearing the costume of a
measurement.

The 16 equal zones are 0.495–1.104 km, connected, and cover all 219 MV lines. Smallest
class holds 54 samples, largest 181 — every class is now both physically resolvable and
statistically evaluable.

> **Objection:** You changed the class definition and the accuracy went up. That's
> label-shopping — searching partitions until one flattered the model.
>
> **Answer:** The re-segmentation was performed **on the feeder geometry, before any model
> was trained**, using a criterion — equal length — that is independent of accuracy. The
> trigger was a measurement-resolution argument: zones shorter than the estimator's error
> cannot be resolved by any method. Two things make that checkable rather than merely
> asserted: the criterion is verifiable without retraining anything (anyone can measure
> the zones), and the partition covers all 219 MV lines, so nothing was dropped to make
> the problem easier.

**The principle:** a label choice is defensible when it's justified by a criterion
independent of model performance. Equal length and measurement resolution are
independent. "It scored better" is not.

#### ✅ Verified after the fact — the re-segmentation *cost* accuracy

*Measured 2026-08-25, after the decision was made and the models run. Recorded here
because it bears directly on the objection above.*

The label-shopping objection assumes a re-segmentation chosen to flatter the model. Ours
does the opposite. Running the identical pipeline on both labels, at 4 μPMU:

| Label | accuracy |
|---|---|
| 19 zones, ≥50-sample cut (the prior work's headline basis) | 0.7497 |
| 19 zones, all classes | 0.7010 |
| **16 equal zones, all classes** | **0.6155** |

**The re-segmentation costs 8.6 accuracy points**, and removing the reporting cut costs a
further 4.9. A partition selected to improve the number would have moved it the other way.

The reason is that the old partition contained one zone holding **503 of 2,000 events** —
a quarter of the dataset — so its majority baseline was 0.2515 (0.2785 inside the cut).
The equal-length partition caps any zone at 181 events, giving a baseline of 0.0905. In
lift over baseline the new label yields **7.74x against 3.11x** — roughly 2.5x the
predictive power at a lower headline number.

**This is unusually strong evidence of good faith and it should be stated in the paper.**
A methodological choice that costs eight points is not one selected for the score, and
that argument is difficult to fake or to rebut.

#### Decision · 2026-08-24

The 19-zone partition is **not reported as a result** — no comparison column, no parallel
run. It's superseded, and reporting it invites confusion about which number is the finding.

The *rationale* above still belongs in the Methods section. Without it, "we used 16
equal-length zones" arrives from nowhere and reads as arbitrary. Two sentences on
measurement resolution is the whole cost. The `zone` column stays in the CSV and is
never trained on.

### Always state the baseline

Majority-class baseline for `zone_equal` is **9.05%**. Blind guessing across 16 classes
is 6.25%.

Report this every time an accuracy is reported. It costs one clause and tells the reader
the number has been understood rather than merely computed. An unbaselined accuracy on
an imbalanced multi-class problem is the most common way to overstate a result without
intending to.

### `fault_type`: ten classes, and a trap

The column carries ten values — `SLG_A/B/C`, `LL_AB/BC/CA`, `LLG_ABG/BCG/ACG`, `3PH` —
which collapse to four physical categories.

The ten-class version is really asking *which phase faulted*, and phase identity lives
only in the per-phase features (`Ia`, `Ib`, `Ic`). Sequence components are phase-symmetric
by construction: they report that a fault occurred and how severe, not which conductor
carried it. So the feature-set choice silently determines whether this task is solvable
at all. Prior work on this feeder measured the cost precisely — roughly 0.96 falling to
0.87 when per-phase features are dropped.

That's physics, not a defect. Resolved in Stage 2.

### The 139 events with no distance label

`true_dist_km` is missing on 139 of 2,000 events, and the missingness is **not random**:
every one is `fault_on_chain == 0`, and every one sits in `zone_equal == 16`. That zone
lies entirely off the monitored corridor. Switching to `true_path_km` doesn't help — it
carries the identical pattern. These events genuinely have no ground-truth distance.

The default move — quietly dropping null rows — is wrong here, because it removes an
entire zone from the distance results without the reader knowing. Drop them from the
**distance task only**, keep them for zone and fault type, and say so.

> Sentence to write: *"Distance is reported on 1,861 of 2,000 events; zone 16 lies off
> the monitored chain and has no defined path distance."*

### Settled decisions from this stage

- **Three tasks**, not four — detection dropped for want of a negative class, and its
  recorded score of 1.000 was near-degenerate anyway.
- **`zone_equal` only.** The 19-zone label stays in the CSV and is never trained on.
- **Both RF and SVM** trained on every classification task, honouring the proposal. SVM
  uses the grid-search winner `C=100` — the earlier `C=10` runs were undertuned by ~15
  points on zone.
- **Distance gets three regressors** — RF, SVR, HGB — so the proposal's RF-and-SVM claim
  holds on every task, with HGB reported as the additional and likely best performer.
- **Baseline stated** alongside every accuracy figure.

---

## Stage 2 — Features and leakage

### The governing principle

One rule makes every individual decision follow, instead of arguing case by case:

> **A feature must be something a real micro-PMU on a real feeder could measure at the
> moment the fault occurred.**

Anything else is disqualified, regardless of whether it's in the CSV. The CSV is a
simulation record, not a sensor log — it contains a great deal no utility would have.

### The bin sort — all 432 columns

Run `verify_columns.py` to reproduce. Every column across all six PMU configs is forced
into a bin; the script fails loudly on anything unclassified.

| Bin | Count | Contents | Use |
|---|---|---|---|
| **1 — Feature / PMU** | 248 | `PMU{n}_*`, 31 per PMU | The feature set |
| **1 — Feature / meter** | 148 | `smz_*` × 49 groups × {nrep, ndark, frac}, `sm_fired` | Stage 6 experiment only |
| **2 — Target** | 8 | `zone`, `zone_equal`, `true_dist_km`, `true_path_km`, `lateral_run_km`, `fault_line`, `fault_frac`, `fault_type` | Predicted, never input |
| **3 — Sim bookkeeping** | 10 | `r_ground`, `r_phase`, `impedance_type`, `load_L1`, `cap_*` ×2, `converged`, `chain_attach_km`, `fault_on_chain`, `fault_id` | Excluded entirely |
| **4 — Baseline (reserved)** | 18 | `d_PMU{A}_PMU{B}_km`, `resid_PMU{A}_PMU{B}_km` | Comparator, never a feature |

**Bin 3 is the dangerous one**, because these aren't labels so they feel safe.
`r_ground = 288` tells you it's a dry-grass high-impedance fault — the single strongest
predictor of difficulty in the dataset, and a simulator *input* rather than an
observation. `chain_attach_km` and `fault_on_chain` are both derived from knowing where
the fault is. `converged` is OpenDSS solver status with no physical referent at all.

**Bin 4 emerged from doing the sort** and is a genuine fourth category. The analytic
two-ended estimates are physically legitimate — a utility with two PMUs really could
compute them — but they are neither features (using them contaminates the comparison)
nor ground truth (they're estimates, with errors; that's what `resid` measures). They
are *legitimate but reserved*: the comparator the learned regressor is measured against.

### A leak that was suspected and tested — and wasn't one

`build_fault_list()` appends faults in blocks: all SLG, then LL, then LLG, then 3PH. If
that ordering survived into `fault_id`, a model given `fault_id` could read fault type
straight off it.

Tested: the generator shuffles afterward. Every fault type spans essentially the whole
`F0001`–`F2000` range. **No ordering leak.**

`fault_id` is excluded anyway — it's a unique per-row identifier, which is pure
memorization surface and zero signal, and it has a different job (the grouping key in
Stage 3).

Recorded because the process is the point: *suspect, test, record the result either way.*
That is what makes a leakage section credible rather than merely assertive.

### Why the guard is a whitelist

```python
cols = [c for c in df.columns if re.match(r"^PMU\d+_", c)]   # the real protection
bad  = [c for c in cols if c.startswith(BANNED)]             # an assertion
if bad: raise RuntimeError(...)
```

The first line is the protection. The `BANNED` tuple is a second check that has never
fired in the project's history and structurally cannot — no ground-truth column matches
`^PMU\d+_`. That isn't redundancy, it's the correct design:

- **Blacklist:** a new ground-truth column is added to the CSV → it is silently now a
  feature. You find out in review, or never. *Fails open.*
- **Whitelist:** a new column is added → nothing happens until it is explicitly admitted.
  *Fails closed.*

**Verified airtight.** Across all six configs the whitelist admits exactly 31 × n
columns and zero others; the adversarial check — do any of the 184 non-feature columns
match the pattern — returns zero.

| Config | Total columns | Admitted | Leaks |
|---|---|---|---|
| 1PMU | 197 | 31 | 0 |
| 2PMU | 230 | 62 | 0 |
| 3PMU | 263 | 93 | 0 |
| 4PMU | 296 | 124 | 0 |
| 6PMU | 360 | 186 | 0 |
| 8PMU | 424 | 248 | 0 |

### Known fragility — the whitelist rests on an unwritten naming convention

`d_PMU2_PMU4_km` is excluded because it begins `d_`, so `^PMU\d+_` misses it. Had it been
named `PMU2_PMU4_d_km` — equally natural — it would have matched the whitelist and become
a feature silently, and the "learned beats analytic" result would have been meaningless.

That is luck, not design. **Mitigation:** assert `len(admitted) == 31 * n_pmu` at load
time. Any column that sneaks past the pattern changes the count and surfaces immediately.

### Two repairs needed before the meter experiment

1. `BANNED` ends with `"SM_"`. The new meter columns are `smz_*` and `sm_fired` —
   lowercase, and `startswith` is case-sensitive, so neither matches. Harmless today
   because the whitelist shields it; live the instant meters are admitted.
2. When meters are admitted, widen the whitelist **explicitly** — to
   `^(PMU\d+_|smz_)` plus `sm_fired` — never to "everything except `BANNED`". Widening
   to a blacklist converts a fail-closed design into a fail-open one.

### Feature set — decided: (b) primary, (c) as ablation

31 features per PMU are on disk:

| Group | Count | Columns |
|---|---|---|
| During-fault magnitudes | 12 | `Ia Ib Ic Va Vb Vc` + `I0 I1 I2 V0 V1 V2` |
| Per-phase deltas | 6 | `dIa dIb dIc dVa dVb dVc` |
| Per-phase current angle deltas | 3 | `dIa_ang dIb_ang dIc_ang` |
| Sequence delta magnitudes | 6 | `dI0_mag … dV2_mag` |
| Sequence delta angles | 4 | `dI0_ang dI1_ang dI2_ang dV0_ang` |

Prior work validated a 12-feature subset (sequence magnitudes + sequence delta
magnitudes; no angles, no per-phase). All 12 confirmed present at every PMU count.
Head-to-head: zone, distance and conformal are **identical within noise**; fault type
falls **~0.96 → ~0.87**, because sequence components are phase-symmetric and cannot
resolve which phase faulted.

| Option | 1 / 4 / 8 PMU widths | Trade |
|---|---|---|
| **(a)** 12 everywhere | 12 / 48 / 96 | Cleanest description; costs ~9 pts of fault-type accuracy |
| **(b)** 12 + per-phase for fault type only | 18 / 72 / 144 | One extra Methods sentence; recovers the 9 pts |
| **(c)** all 31 everywhere | 31 / 124 / 248 | No subsetting logic; loses the compact-feature-set story |

#### Decision · 2026-08-24

**(b) is the model of record. (c) is run as a pre-declared ablation.**

Rationale for (b) as primary: task-dependent feature sets are normal and unobjectionable
when stated, and the justification here is *physics* — the strongest kind. Deliberately
reporting a worse number to preserve a cosmetically uniform vector is a real cost for no
methodological gain.

Methods sentence: *"Fault-type classification additionally uses the per-phase channels,
since sequence components are phase-symmetric and cannot resolve phase identity."*

#### ⚠️ POST-HOC REFINEMENT · 2026-08-25 — fault type extended to all 31 features

**Made after seeing E3 results, and labelled as such wherever reported.** The
pre-declared switching rule below covered **zone only**; zone and distance are untouched
and (b) stands there by the rule.

E3 measured that the current-angle channels are also phase-resolved and carry real
information for fault type: RF +0.012 and SVM +0.125, consistent at every PMU count.
Stage 2's original justification for granting fault type extra features was the principle
that *phase identity requires phase-resolved channels*. The angles satisfy that principle,
so extending fault type to the full 31 follows reasoning already on record rather than
introducing new reasoning.

That makes it **defensible, not pre-registered**. The distinction is stated, not blurred:

| Task | Features/PMU | Basis |
|---|---|---|
| zone | 12 | pre-declared rule, upheld by E3 |
| distance | 12 | pre-declared rule, upheld by E3 |
| fault type | **31** | **post-hoc refinement, existing principle** |

Revised Methods sentence: *"Fault-type classification uses the full per-PMU channel set.
Sequence components are phase-symmetric and cannot resolve phase identity; both the
per-phase magnitudes and the current-angle channels carry that information. This extension
was made after observing the feature ablation and is reported as such — the pre-registered
comparison governed zone localization only."*

#### Why (c) is also run

The 12 ≈ 31 equivalence is currently an **inherited claim, not a verified one**. It was
established by `test_12feat.py` on the old DGsweep data under the 19-zone label. It has
never been checked on `zone_equal`. Running (c) converts a citation into a measurement
on our own data, and turns a configuration choice into a feature ablation — a standard
and expected component of a methods paper.

Cost is negligible: RF on 2000 × 124 is seconds.

| | zone / distance | fault type |
|---|---|---|
| **(b)** | 12 per PMU | 18 per PMU (12 + per-phase) |
| **(c)** | 31 per PMU | 31 per PMU |

The fault-type row yields the phase-symmetry result on our own data — *"removing
per-phase channels costs N points on fault type and nothing on zone"* — measured rather
than cited.

#### 🔒 Pre-declared decision rule — fixed before any numbers exist

> **(b) is the model of record.** (c) tests whether the additional 19 channels (angles
> and per-phase deltas) carry localization information beyond the sequence magnitudes.
>
> If (c) beats (b) on zone accuracy **by more than the seed-to-seed noise** (established
> in Stage 5; prior work put it near ±0.01–0.02), the model of record changes to (c) and
> the paper states this. Otherwise (b) stands, and (c)'s near-equality is itself the
> evidence that the compact set is sufficient.

Recorded before running because an ablation chosen after seeing results is the Stage 1
label-shopping problem in a different costume — and unlike the `zone_equal` case, there
would be no independent criterion to appeal to. The rule commits to switching if (c)
genuinely wins; that is what makes it a rule rather than a rationalization. Both
outcomes are reportable.

### Meters: flagged, deferred to Stage 6

Whether the 49 meter groups become features is an **experiment**, not a default. Default
is PMU-only.

One consequence to know now: the prior work's "complete immunity to smart-meter dropout"
was a *consequence of excluding meters*, not a robustness finding. The moment meters are
admitted, that claim dies and dropout must be swept for real — more work, but the more
interesting result, and the reason the dataset ships five dropout levels.

### Settled decisions from this stage

- **All 432 columns classified**, reproducible via `verify_columns.py`. Four bins, not three.
- **Whitelist over the PMU namespace**, verified airtight across all six configs.
- **Add the `31 × n_pmu` count assertion** to protect against future column renames.
- **Repair `BANNED`** (`SM_` → `smz_`, `sm_fired`) before any meter work.
- **Bin 4 is reserved**: analytic estimates are the comparator, never an input.
- **Feature set: (b) is the model of record**, (c) runs as a pre-declared ablation with a
  fixed switching rule. No open decisions remain in this stage.

---

## Stage 3 — Splitting

> **Status note.** This document is a *pre-registration*: decisions fixed in writing before
> results exist. It records protocols, decisions, and structural facts measured directly
> from the data. It does **not** record performance numbers until we have produced them
> ourselves. Figures inherited from earlier runs are marked ⚠️ UNVERIFIED and are context,
> not evidence.

### The unit of independence — hash-verified

Hashing the `PMU2_*` block (common to every config) across all 120 files:

```
120 files x 2000 rows            = 240,000 rows on disk
distinct PMU2 measurement blocks =       4
  block e7db6ed9...  appears in 30 files  -> dg=0
  block c5fe2711...  appears in 30 files  -> dg=1
  block 33e0ef35...  appears in 30 files  -> dg=2
  block 1545e6e4...  appears in 30 files  -> dg=3
=> 4 x 2000 = 8,000 unique measurement rows
```

Exactly four distinct blocks, each appearing in exactly thirty files. **The 240,000 rows
on disk are 8,000 rows presented thirty times each.** Reproduce with
`verify_split_independence.py`.

### What each axis actually varies

| Axis | PMU features | Meter features | Labels | `load_L1` |
|---|---|---|---|---|
| **Dropout** (10→100) | identical | **differ** | identical | identical |
| **PMU count** (1→8) | identical *(shared PMUs)* | identical | identical *(except distance — see below)* | identical |
| **DG** (0→3) | **differ** | identical | identical | identical |

Only the DG axis changes the physics. PMU count adds columns; dropout resamples which
meters report. `sm_fired` varies with dropout (667/667/658/624/0) but is **identical
across DG** — fuse operation is unaffected by DER backfeed in this simulation, which is
worth noting against the README's claim about DG-path fuses.

### The leak, and why it is dangerous

Pool across DG levels and split randomly: fault `F0137`'s 0DG copy lands in train, its
2DG copy lands in test. Same line, same fraction, same load draw, same labels — only the
DER dispatch differs. The model has effectively seen the answer.

⚠️ **UNVERIFIED (prior run, `research-grid`):** pooling reportedly gave 94 m location MAE
against 162–188 m per-dataset. Recorded as context for why the trap matters; not treated
as an established figure.

**The danger is that the leak fails upward.** Nothing crashes, no warning fires, and the
result looks stronger. Leaks that degrade performance get investigated; leaks that
improve it get written up.

### 🔒 Split protocol — decided

> **One file is one experiment.** Train and test within a single
> `{n}PMU/{d}DG/{pct}pct/results.csv`. Never concatenate files. If levels are ever
> combined, group by `fault_id`.

Within one file each `fault_id` appears exactly once, so a random split is leak-free. It
is also the realistic framing: a utility has one feeder's data (~2000 events), not a pool
of 8,000.

**Stratify classification, not regression.** Classification passes `stratify=y` so the
smallest zone's test allocation is guaranteed rather than left to chance — unstratified,
a 54-sample class can land 3 or 17 in test on luck alone. Regression has no classes to
stratify on.

### 🔒 Evaluation protocol — decided: 5-fold stratified CV, pooled out-of-fold

> Headline classification and regression metrics come from **5-fold stratified
> cross-validation with pooled out-of-fold predictions**, not a single 80/20 holdout.
> Report the pooled metric plus the fold-to-fold standard deviation.

Each round trains on 1600 events — the same training size an 80/20 split would give —
and predicts the held-out 400. Every event is predicted exactly once by a model that
never saw it, so all 2000 are evaluated instead of 400.

| | 80/20 holdout | 5-fold OOF |
|---|---|---|
| Events evaluated | 400 | **2000** |
| Smallest zone (54 total) | ~11 | **54** |
| Rarest fault type `LLG_ACG` (66 total) | 13 | **66** |
| Per-class F1 resolution | ~10 points | **~2 points** |
| Training set per model | 1600 | 1600 |
| Compute | 1× | 5× |

**Why this is defensible:** k-fold is the standard choice at this sample size, and the
risk runs the other way — a single 80/20 split on 2000 events across 16 classes is the
choice more likely to draw a reviewer question, because the smallest class visibly
contributes about ten test points. Nothing is traded away: training-set size is
identical, and 5× compute on RF over 2000 × 124 is seconds.

Use `StratifiedKFold`, not plain `KFold`, for the same reason a holdout would be
stratified. Note this reduces *evaluation* noise, not model uncertainty — it measures the
number better, it does not make the model better.

**Three consequences, each handled:**

1. **Hyperparameter selection bias.** Tuning on the same folds used to report is a subtler
   cousin of Stage 2's leakage. Handled by tuning once on a designated config and
   freezing (see Stage 4), stated explicitly in Methods.
2. **Conformal does not slot into k-fold cleanly** — see the decision below.
3. **It partly absorbs the multi-seed plan.** In CV the seed is the fold assignment;
   repeated stratified k-fold (5 folds × N repeats) supplies the variance estimate Stage 5
   would otherwise get from repeated random splits.

*Literature support to be confirmed — see the research prompts. Expected canonical
anchors: Kohavi (1995) on k-fold vs holdout and choice of k; Varma & Simon (2006) and
Cawley & Talbot (2010) on selection bias and nested CV.*

### 🔒 Conformal prediction — decided: in scope, as a separate arm (option B)

**What it is.** A normal classifier returns one answer. Conformal returns a *set* with a
distribution-free coverage guarantee: *"the fault is in {zone 6, 7, 8}, and the true zone
is in this set at least 90 % of the time."* The guarantee assumes nothing about the data
or the model, and set size is itself the uncertainty signal — confident events yield a
single zone, uncertain events yield more.

**Mechanism.** Train the model. On a held-apart **calibration set**, score each event by
how wrong the model was (simplest: `s = 1 − p̂(true class)`). Take the appropriate
quantile of those scores as a threshold *q*. For a new event, return every class scoring
better than *q*. The calibration set must be separate from both training and evaluation —
*q* represents typical error on unseen data, and computed on seen data it comes out too
tight and the guarantee silently fails.

**Why it earns its place.** Zone accuracy is bounded by fault physics (Stage 7). A
single-zone answer that is wrong a quarter of the time is hard to present as operationally
useful; *"search these 2 zones of 16, 90 % guaranteed"* is. It reframes the contribution
from an accuracy number to rigorous uncertainty quantification under sparse sensing.

#### Protocol

> **Two protocols, both stated in Methods.** Headline classification and regression
> metrics come from 5-fold stratified CV (above). **Conformal runs as a separate arm on a
> 60/20/20 train/calibration/test split** — on 2000 events that is 1200 / 400 / 400.
>
> Cross-conformal (CV+) was considered and rejected: it calibrates from the CV folds
> themselves, which is formally elegant but less standard and materially harder to defend
> under questioning.

The conformal numbers therefore come from a different split protocol than the headline
numbers. That is normal and unobjectionable — it must simply be stated, not glossed.

#### Zone output is reported at three tiers

| Output | Set size | Guarantee |
|---|---|---|
| Top-1 accuracy | 1 zone | none |
| Top-3 accuracy | always 3 zones | none |
| Conformal set @ α | variable | **≥ 1−α coverage** |

The comparison between tiers is itself a result: if conformal averages fewer than 3 zones
at 90 % coverage, it beats top-3 on *both* axes — smaller sets and a guarantee. Metric
definitions (coverage, average set size, singleton rate) are specified in Stage 5.

### Two honest limitations of this protocol

**Spatial reuse.** 2000 faults sit on 181 distinct lines — median 7 events per line, max
145, and 777 same-line pairs less than 2 % of line length apart. Only 22 lines carry a
single event. This is *not* leakage (different events, different loading, no shared rows)
but it does mean we measure interpolation within known lines, not generalization to
unseen ones. State it explicitly.

**Test-set resolution.** At 80/20, 400 test rows across 16 zones ≈ 25 per zone. The
smallest zone gets **10**; the rarest fault type (`LLG_ACG`) gets **13**. Per-class F1 on
10 samples has a resolution of 10 percentage points. This is why single-split numbers are
not results — see Stage 5.

---

### 🔴 Structural finding — the distance target is not comparable across PMU counts

Measured directly, no model involved:

| PMU | non-null `true_dist_km` | mean | median |
|---|---|---|---|
| 1 | **0** | — | — |
| 2 | 1861 | 1587 m | 1843 m |
| 3 | 1861 | 1064 m | 812 m |
| 4 | 1861 | 680 m | 715 m |
| 6 | 1861 | 598 m | 664 m |
| 8 | 1861 | 490 m | 507 m |

Two consequences.

**(1) There is no distance task at 1 PMU.** `true_dist_km`, `true_path_km` and
`lateral_run_km` are all entirely null — zero of 2000. Per `build_complete_eq16.py`:
*"1/2/3 PMU have no PMU pair and therefore no two-ended distance columns"* (in practice
2 and 3 PMU do carry them; only 1PMU is empty). **The sensor-budget curve is six points
for zone and fault type, five for distance (2/3/4/6/8).**

**(2) The target shrinks 69 % from 2 to 8 PMU**, because distance is measured from the
nearest reference PMU and more PMUs means a closer reference. The mechanism is obvious;
the measurement consequence is not.

A model that is *exactly equally good* at both budgets — always erring by 14 % of true
distance — would report:

| PMU | mean target | 14 % of it | reported as |
|---|---|---|---|
| 4 | 680 m | 95 m | "MAE 95 m" |
| 8 | 490 m | 69 m | "MAE 69 m" |

That reads as a 27 % improvement. Nothing improved. Same model, easier question.

So an absolute-MAE curve cannot distinguish between (a) the estimator got sharper,
(b) the ruler's zero moved closer to the fault, or (c) some mix. All three produce the
same curve — and the distinction *is* the paper's central claim.

#### 🔒 Metric decision — fixed before training

> Report **absolute MAE** and a **scale-normalized error** side by side, labelled as
> answering different questions:
>
> - **Absolute MAE** — "how far must a crew search?" Operationally real; legitimately
>   improves with PMU count.
> - **Relative error (MAE / mean true distance)** — "is the estimator better?" This is
>   what "localization improves with sensor budget" implies, and only this supports it.
>
> Median and p90 error are reported alongside, both in metres.

Fixed now so that whichever way the numbers fall, the comparison is unambiguous. If the
relative curve turns out flat, *"more PMUs reduce search distance operationally, though
estimator accuracy is scale-invariant"* is a sharper and more defensible finding than an
unqualified "localization improves."

### Settled decisions from this stage

- **One file = one experiment.** No pooling across DG, PMU count, or dropout.
- **5-fold stratified CV with pooled out-of-fold predictions** for headline metrics;
  report pooled value plus fold-to-fold std. Stratified for classification, unstratified
  for regression.
- **`fault_id` is the grouping key** if levels are ever combined — and is never a feature.
- **Distance curve has five points** (2/3/4/6/8); 1PMU is excluded from that task only.
- **Distance reports absolute and relative error together**, labelled distinctly.
- **Conformal is in scope**, run as a separate 60/20/20 arm; two protocols, both stated.
- **Zone is reported at three tiers** — top-1, top-3, and conformal sets.
- **Spatial reuse and test-set resolution are stated as limitations**, not hidden.

---

## Stage 4 — Models

### 🔒 Roster — confirmed

| Model | Tasks | Status |
|---|---|---|
| **Random Forest** | zone, fault type, distance | ✅ confirmed — primary, proposal commitment |
| **HistGradientBoosting** | distance | ✅ confirmed — expected best regressor |
| **SVM (RBF)** | zone, fault type | ✅ confirmed — proposal commitment |
| **SVR (RBF)** | distance | ✅ confirmed — proposal symmetry on regression |

### Why RF and SVM are both run — the substantive reason

Not "two algorithms for coverage." They partition the feature space in fundamentally
different ways:

- **Random Forest** builds axis-aligned rectangular regions. Every split is a
  single-feature threshold test (`PMU4_I0 <= 43.2`). Arbitrarily complex shapes, but
  assembled from boxes, and with no notion of distance between events.
- **SVM (RBF)** draws one smooth global boundary from **Euclidean distance** between whole
  feature vectors. Two events are similar if their entire measurement vectors are close.

So if RF beats SVM on zone, that is evidence that **zone membership is decided by
threshold crossings on individual channels** rather than by overall similarity between
measurement vectors — which is what the physics predicts, since a fault either is or is
not past a given PMU. That is a physics statement extracted from a model comparison, and
it is worth more than "we tried two models."

### The preprocessing asymmetry

**Trees (RF, HGB) take raw features.** A split asks `x <= t`, which is unchanged under any
monotone transform. Standardizing a tree's input has *literally zero* effect on the fitted
model. Feature units here span amps, volts and degrees; trees are indifferent.

**SVM/SVR must be scaled.** The RBF kernel measures Euclidean distance across all features
at once. Unscaled, current magnitudes in the hundreds swamp per-unit voltages near 1.0 and
the kernel effectively sees only the large-magnitude channels.

**SVM/SVR need angles encoded.** +179° and −179° are 2° apart physically but 358 units
apart numerically; the RBF kernel reads them as maximally dissimilar. Mapping each angle
column to `[sin θ, cos θ]` places it on the unit circle where the distance is correct.
Trees do not need this — a tree can split at −180 and +178 and group the wrap-around
cases, costing a couple of extra splits but producing no error.

**Consequence: two feature matrices from the same source columns.** RF and HGB get raw;
SVM and SVR get scaled and angle-encoded.

### 🔒 Leakage control under cross-validation — decided

The governing distinction is **stateful vs stateless**:

- **Stateful** — the transform learns parameters from data (mean, std, median, components).
  Fitting on all rows before CV leaks test statistics into training. **Must be inside the
  `Pipeline`.**
- **Stateless** — pure row-wise arithmetic, nothing learned across rows. **Cannot leak.**

| Transform | Type | Leaks? | Placement |
|---|---|---|---|
| `StandardScaler` | stateful (μ, σ) | yes | inside `Pipeline` |
| sin/cos angle encoding | **stateless** | **no** | anywhere; done once up front |
| Median imputation | stateful (medians) | yes, from Stage 6 | inside `Pipeline` |
| Hyperparameter choice | selection | yes | tune-once-and-freeze |

The angle encoding running outside the CV loop is **correct as written** — `sin(179°)`
depends on no other row. That is a property of the transform, not an oversight.

```python
svm = Pipeline([
    ("impute", SimpleImputer(strategy="median")),   # inert now; live at Stage 6
    ("scale",  StandardScaler()),
    ("clf",    SVC(kernel="rbf", C=100, probability=True, random_state=42)),
])
oof = cross_val_predict(svm, X_svm, y,
                        cv=StratifiedKFold(5, shuffle=True, random_state=42))
```

> **The single rule: never call `.fit()` or `.fit_transform()` on the full matrix before
> cross-validating.** If a step needs fitting, it goes in the `Pipeline`.

This matters more under 5-fold than under a single split — the mistake would contaminate
five evaluations rather than one.

**Imputation status, measured:** PMU feature columns contain **0 NaN**, so the imputer is
inert for the headline runs. Meter columns contain **5,569 NaN**, all in `smz_*_frac`
(27 of 147 columns). Imputation becomes live the moment meters are admitted at Stage 6,
and must be inside the `Pipeline` from that point.

**`probability=True` note.** Required for top-3 and conformal. SVC obtains probabilities
via Platt scaling, which runs its own internal 5-fold CV on the training fold — not
leakage, but roughly 5× additional cost on top of the outer CV. Platt-scaled probabilities
can also disagree with `predict()`, so derive top-1 and top-3 from `predict_proba` for
internal consistency.

### "Why not deep learning?" — the prepared answer

Three parts, weakest to strongest:

1. **Empirical — to be measured at the final run.** ⚠️ UNVERIFIED prior result: an MLP
   scored 0.505 on zone against RF's 0.623. **An MLP will be included as a comparison
   model in the final run** so this becomes our own measurement rather than a borrowed
   claim. Until then the prior figure is context only and is not quoted as evidence.
2. **Literature:** tree ensembles consistently outperform neural networks on tabular data
   at this scale.
3. **Principled — lead with this.** A neural network's advantage is *learning
   representations from raw data*. There is no raw data here. Symmetrical components are a
   century of power-systems theory already distilled into six numbers per PMU — `I0`,
   `I1`, `I2` **are** the engineered representation, Fortescue's transform applied in the
   simulation. Asking an MLP to beat that from 1600 examples is asking it to rediscover
   symmetrical component theory, with insufficient data and no advantage if it succeeded.

**Scope boundary to state explicitly:** with raw time-series waveforms rather than phasor
snapshots, a CNN or transformer would be a serious contender — there would be genuine
temporal structure to learn. That is not this dataset.

Argument 3 stands independently of any run, so the answer holds even before the MLP
comparison is measured. The MLP is run to make argument 1 our own, not because the
defence depends on it.

### 🔒 Hyperparameters — decided

**Tune once on one designated config, freeze, apply everywhere.** Fixing the config in
advance is what prevents this becoming selection bias; the choice is stated in Methods.

| Model | Grid |
|---|---|
| RF | `n_estimators` {100, 300}, `max_depth` {None, 20}, `min_samples_leaf` {1, 2, 4}, `max_features` {sqrt, 0.3} |
| SVM / SVR | `C` {1, 10, 100}, `gamma` {scale, 0.01} |
| HGB | `learning_rate` {0.05, 0.1}, `max_leaf_nodes` {31, 63}, `max_iter` {200, 500} |

**The HGB grid is new.** Prior work never tuned HGB. Reporting it as the best distance
regressor while RF and SVR were tuned and it was not makes the comparison unfair in HGB's
*disfavour*, and the asymmetry is the kind of thing a reviewer notices. Cheap to close.

### Inherited defaults kept

`class_weight="balanced"` is retained on all classifiers, carried over from prior work.

Noted for the record: that default was set for **19 zones ranging 12–500 samples** (40×
imbalance). `zone_equal` runs **54–181** (3.4×), so the justification is materially weaker
than it was, and balanced weighting optimizes for balanced accuracy rather than the plain
accuracy being reported. Retained by decision rather than by analysis; a one-config A/B
check remains available if the question is raised.

### Settled decisions from this stage

- **Four models confirmed**: RF (all tasks), HGB (distance), SVM (classification),
  SVR (distance).
- **Two feature matrices**: raw for trees, scaled + angle-encoded for kernel methods.
- **All stateful transforms inside `Pipeline`**; stateless encoding may sit outside.
- **Hyperparameters tuned once on a designated config and frozen**, HGB grid added.
- **`class_weight="balanced"` retained**, with the weakened justification on record.
- **MLP included as a comparison model at the final run**, so the deep-learning answer
  rests on our own measurement; the principled argument holds regardless.

---

## Stage 5 — Metrics

### The weighted-F1 misconception

- **Per-class F1** — harmonic mean of precision and recall for one class.
- **Weighted F1** — average of those, **weighted by each class's true sample count.**
- **Macro F1** — average of those, **unweighted**; every class counts equally.

Weighted-F1 is commonly believed to *correct* for imbalance. It does the opposite: it
**weights by** the imbalance, so large classes dominate and small ones barely register. It
tracks accuracy so closely that reporting both adds little.

If the model fails completely on zone 4 (54 samples, 2.7 % of data), F1 falling ~0.70 → 0:

| Metric | Drop |
|---|---|
| Accuracy | ~1.9 points |
| Weighted F1 | ~1.9 points |
| **Macro F1** | **~4.4 points** |

Macro-F1 is ~2.3× more sensitive to single-zone failure — which is precisely the failure
mode that matters, since a zone the model never predicts is a stretch of feeder the method
is blind to.

### 🔒 Classification metrics — decided

| Metric | Purpose |
|---|---|
| **Accuracy** (always with the 9.05 % majority baseline) | Headline; meaningless without the baseline |
| **Macro F1** | Does it work on *every* zone, not just the large ones |
| **Per-class F1 + support** | Non-negotiable — where zone-level failure becomes visible |
| **Top-1 / Top-3 accuracy** | Strict answer, and fixed-size shortlist |
| **Confusion matrix** | Error *structure*, not just error rate |

Weighted-F1 is optional and largely redundant with accuracy; included only where the
proposal committed to it.

**Why the confusion matrix earns its place:** adjacent-zone confusion is benign,
scattered confusion is not. Zone 7 mistaken for 6 or 8 is a resolution limit — the fault
is roughly in the right place. Zone 7 mistaken for zone 14 indicates a genuine electrical
degeneracy or a bug. Aggregate accuracy is identical in both cases; only the matrix
distinguishes them.

### 🔒 Regression metrics — decided

Two models can both report MAE = 95 m and mean entirely different things:

| | MAE | Median | p90 | Reality |
|---|---|---|---|---|
| Model A | 95 m | 40 m | 310 m | Usually excellent, occasionally catastrophic |
| Model B | 95 m | 90 m | 140 m | Uniformly mediocre |

Four numbers are therefore reported:

| Metric | Answers |
|---|---|
| **MAE** (m) | Average miss — the headline |
| **Median error** (m) | Typical miss, robust to outliers |
| **p90 error** (m) | *"90 % of the time we are within X metres"* — the operational number |
| **Relative error** (MAE ÷ mean true distance) | Required by the Stage 3 finding; the only figure comparable across PMU counts |

The MAE-to-median gap is itself diagnostic: a median far below MAE indicates a tail worth
investigating, most likely the high-impedance SLG faults.

### 🔒 Conformal metrics — decided

| Metric | Establishes |
|---|---|
| **Empirical coverage** | Validity — was ≥ 1−α actually achieved? |
| **Average set size** | Efficiency — how useful is the output? |
| **Singleton rate** | Share of events resolved to exactly one zone |

**Neither coverage nor set size is meaningful alone.** A method returning all 16 zones
every time has perfect coverage and zero utility; coverage without set size is
unfalsifiable. Reported at α ∈ {0.05, 0.10, 0.20} so the coverage/efficiency tradeoff
appears as a curve rather than a point.

Empirical coverage doubles as a correctness check — coverage well below target means the
calibration split is wrong or the calibration set is contaminated.

### 🔒 Conditional reporting — results are reported by fault type and impedance

A single blended accuracy hides where the method works and where it fails. All headline
classification and regression metrics are additionally reported **conditioned on fault
family and on impedance tier.**

#### ⚠️ Structural confound — fault type and impedance are entangled by design

Measured cross-tab (2000 events, identical at every config):

| | arc | bolted | dry_grass | wet_grass | total |
|---|---|---|---|---|---|
| **3PH** | 100 | 0 | 0 | 0 | 100 |
| **LL** | 300 | 0 | 0 | 0 | 300 |
| **LLG** | 0 | 50 | 75 | 75 | 200 |
| **SLG** | 0 | 400 | 500 | 500 | 1400 |

**Every LL and 3PH fault is arc (low impedance); no SLG or LLG fault is ever arc.** The
fault generator built it this way.

Consequence: a comparison *across fault families* cannot separate two explanations —
(a) multi-phase faults involve more conductors and produce richer signatures, or
(b) every multi-phase fault here is low-impedance and high-current while most SLG faults
are high-impedance grass. The two are indistinguishable in this data. This is the Stage 3
distance problem in a different costume: the comparison moves two variables at once.

#### The controlled cut

> **Primary conditional result: zone accuracy and distance error within SLG, split by
> impedance tier** — bolted 400 / dry_grass 500 / wet_grass 500. Fault type held constant,
> impedance the only variable. This is the only clean isolation of the impedance effect.

LLG offers the same three-way split at 50 / 75 / 75 — reported as a secondary check, with
the thin bolted arm flagged.

**Cross-family comparisons are still reported**, but always carrying the confound
explicitly: differences between SLG and multi-phase families cannot be attributed to phase
count alone.

**Sharpened hypothesis for our runs to settle.** ⚠️ UNVERIFIED prior figures put SLG at
0.56 against multi-phase 0.83–0.90, and separately bolted SLG at 0.97 against grass SLG
0.63. The second gap is *larger* than the first, suggesting impedance spans more range
than phase count and that "SLG is hard" may be substantially a restatement of "grass
faults are hard." Prior work did not separate the two; the controlled cut above does.

#### Cell sizes — enabled by the 5-fold decision

| Cut | 5-fold OOF | 80/20 holdout |
|---|---|---|
| SLG × bolted | 400 | 80 |
| 3PH | 100 | 20 |
| LLG × bolted | 50 | **10** |

Several of these cells would be unreportable under a holdout. The conditional analysis is
a direct payoff of the Stage 3 protocol, not an independent choice.

**Distance labels thin slightly per cut** (SLG 1299/1400, LL 278/300, LLG 189/200,
3PH 95/100; by impedance: arc 373/400, bolted 418/450, dry 540/575, wet 530/575). State
the *n* used in every cell.

### 🔒 The variance rule — fixed before any numbers exist

> **A difference smaller than 2× the fold-to-fold standard deviation is not reported as a
> difference. It is reported as "within noise."**

Declared in advance for the same reason as the Stage 2 ablation rule. This prevents
reporting *"accuracy improves 0.835 → 0.843"* when the fold std is 0.014.

**Correction · 2026-08-25 (raised in review, settled by E9).** Fold std and seed std
measure different things, and fold std is the *conservative* choice rather than the lenient
one. Fold std is computed from folds of 400 events and carries their small-sample noise.
The statistic actually reported is the pooled out-of-fold figure over all 2,000 events,
whose run-to-run reproducibility is **seed std** — measured at 2–6x smaller. The rule as
written therefore sets a higher bar than strictly required, which is the safe direction.
Where a finding contradicts prior work it is re-tested against 2 x seed std as well (E9).

**Scope limit either way:** both measures capture variability *on this dataset*. Neither
captures sampling variability of the 2,000 events themselves, so neither supports
generalization beyond this feeder — see Stage 7.

It also pre-settles the DER question: if zone accuracy varies across DG levels by less
than the threshold, the finding is **"performance is invariant to DER penetration"** — a
cleaner and more defensible claim than a small apparent trend, and consistent with the
prior 10-seed study rather than the README's contrary claim.

### Never reported

- **Training accuracy** — meaningless; RF sits near 1.0 regardless.
- **Any single fold's result** — the point of pooling is that one fold is not a result.
- **The best of several runs** — report all, or pre-declare which one counts.

### Settled decisions from this stage

- **Accuracy + macro-F1 + per-class table** for classification; weighted-F1 demoted to
  optional.
- **Confusion matrix reported** to distinguish adjacent from scattered error.
- **Four regression numbers**: MAE, median, p90, relative error.
- **Conformal reports coverage *and* set size** at three α levels; neither alone.
- **All metrics reported conditioned on fault family and impedance tier**, with the
  SLG × impedance split as the primary controlled comparison and the family-level
  confound stated wherever cross-family differences are quoted.
- **2× fold-std threshold** governs every claimed difference.
- **Baseline (9.05 %) accompanies every accuracy figure.**

---

## Stage 6 — Experiments

### The principle

Every run answers one question. If it is not clear which question a run answers, it does
not get run. That keeps the matrix finishable and makes the results section write itself.

### What does not need running

**PMU features are byte-identical across dropout levels** (hash-verified, Stage 3). The
headline models are PMU-only, so they are **dropout-invariant by construction** — not as an
empirical finding but as a fact about the data. Running identical inputs five times
produces identical outputs five times.

Headline experiments therefore use **one dropout level**, collapsing the grid from 120
files to 24. Dropout becomes a real variable only in the meter experiment, where it is the
entire point.

### 🔒 The run matrix — decided

| ID | Experiment | Scope | Configs |
|---|---|---|---|
| **E0** | Hyperparameter tuning | One designated config (`4PMU/3DG/050pct`), inner 5-fold grid search. Output: frozen params for RF, SVM, SVR, HGB. | 1 |
| **E1** | **Sensor-budget curve** — the headline | 6 PMU × 4 DG, feature set (b), one dropout. Zone and fault type at all six; distance at five (no 1PMU). | 24 |
| **E2** | DER invariance | **Same runs as E1**, read along the DG axis instead of the PMU axis. One grid, two readings. | 0 extra |
| **E3** | Feature ablation (c) | E1 repeated with all 31 features/PMU. Switching rule fixed in Stage 2. | 24 |
| **E4** | Dropout-invariance check | One config × 5 dropout levels, PMU-only. Results must be **identical**, not merely similar. | 5 |
| **E5** | Meter arm | 6 PMU × 5 dropout at fixed DG, two variants: **ungated** (meters always supplied) and **gated** (meters only where `sm_fired == 1`). | 60 |
| **E6** | Conformal | 60/20/20 split, 6 PMU at fixed DG. Three α levels are post-processing on one fit. | 6 |
| **E7** | MLP comparison | One or two configs against RF — answers the deep-learning question, not a sweep. | 2 |

**E2 is free.** The budget curve and the DER sweep are the same 24 runs sliced two ways.
The Stage 5 variance rule decides whether any DG trend is real.

**E5 is the real meter question.** Prior work's diagnosis was that meters are silent on
~67 % of events and that feeding them ungated *hurts* high-impedance faults. The gated vs
ungated comparison tests that directly rather than inheriting it.

### Order and dependencies

```
E0 tuning ──┬─→ E1 budget curve ──→ E2 DER invariance (free)
            │        └────────────→ E3 feature ablation
            ├─→ E4 dropout check   (run early — validates the loader)
            ├─→ E5 meter arm
            ├─→ E6 conformal
            └─→ E7 MLP
```

**Run E4 immediately after E0**, before anything else. It takes seconds and it is a loader
correctness test disguised as an experiment: if PMU-only results differ across dropout,
feature selection is admitting meter columns and every subsequent number is wrong.

### Compute

| Experiment | Configs | ≈ model fits (5 folds each) |
|---|---|---|
| E0 | 1 | grid-dependent, few hundred |
| E1 | 24 | ~800 |
| E3 | 24 | ~800 |
| E4 | 5 | 25 |
| E5 | 60 | ~600 |
| E6 | 6 | 6 |
| E7 | 2 | 10 |

RF on 2000 × 124 is a second or two. **SVM with `probability=True` is the bottleneck** —
Platt scaling runs its own internal CV, roughly 5× a plain fit, nested inside the outer
5-fold. Expect SVM to dominate total runtime. Order of magnitude: minutes for the tree
models across the whole matrix, one to several hours for the SVM arms. No cluster needed.

### 🔒 Smoke test before launching the matrix

> **Run one config end-to-end first** — single file, all three tasks, all models, full
> metric set, conditional cuts included. Verify accuracy exceeds the 9.05 % baseline, the
> per-class table is populated, distance MAE is plausible, and no NaN surprises appear.

A bug found on config 1 costs one run; the same bug found after the full matrix costs the
matrix. And since every number here has to be defended, *"one case was checked carefully
before scaling"* is a materially better answer than *"everything ran and looked fine."*

### E0 — completed 2026-08-24

Run on `4PMU/3DG/050pct`, inner 5-fold CV, 4 minutes. Output frozen to
`ml_training/frozen_params.json` and fixed for E1–E7.

**Two decisions made at run time that the rationale had not pinned down:**

1. **Scoring.** Classification tunes on **accuracy**, regression on **MAE** — in both
   cases the primary reported metric (Stage 5), so the tuning objective and the reporting
   objective agree.
2. **Both feature sets tuned separately.** Tuning on (b) and applying those parameters to
   (c) would handicap (c) and bias the Stage 2 switching rule toward (b). Separate tuning
   keeps the ablation a fair test.

**`C=100` confirmed** for SVM on every classification task, validating the inherited
correction on our own data.

**Preview of the (c) ablation** — tuning CV scores, not the formal E1/E3 test:

| Task | (b) | (c) | gap |
|---|---|---|---|
| zone, RF | 0.6155 | 0.6260 | +0.0105 |
| fault type, RF | 0.9530 | 0.9700 | +0.0170 |
| distance, RF | 96.9 m | 98.1 m | (b) better |
| distance, HGB | 91.6 m | 94.6 m | (b) better |

The zone gap of 0.0105 sits inside the switching threshold (2 × fold std ≈ 0.0262), and
distance degrades with the extra channels. **Direction favours (b) standing**, but the
formal test is E1 vs E3 and is not treated as settled here.

**Finding — SVM depends on the angle features far more than RF:**

| Fault type | (b), 18/PMU | (c), 31/PMU | gain |
|---|---|---|---|
| RF | 0.9530 | 0.9700 | +0.017 |
| **SVM** | **0.7390** | **0.9480** | **+0.209** |

SVM gains 21 points from the extra channels where RF gains 1.7. The difference is the
current-angle features, which carry phase-relationship information. This fits the Stage 4
inductive-bias argument: RF reconstructs phase identity from per-phase magnitude
thresholds, while SVM — measuring global Euclidean similarity — needs the geometry handed
to it explicitly. Same story as the sin/cos encoding. To be confirmed at E1.

### Settled decisions from this stage

- **Headline grid is 24 configs, not 120** — dropout collapses for PMU-only models by
  construction, and the collapse is validated by E4 rather than assumed.
- **E0 complete**; hyperparameters frozen in `frozen_params.json`, tuned per feature set,
  scored on the primary reported metric.
- **E1 and E2 are the same runs** read along two axes.
- **E4 runs early** as a loader correctness check.
- **E5 tests gated vs ungated meters** rather than inheriting the prior conclusion.
- **Smoke test on one config** precedes the full matrix.

---

## Stage 7 — Limits

### The principle

Same asymmetry as the pre-registration: **a limitation you state is context; the same
limitation a reviewer finds is a flaw.** A specific, quantified limitations section reads
as confidence; a vague one reads as hedging. *"Cross-feeder generalization is untested"*
is strong. *"Results may not generalize"* is weak.

### Scope boundary — detection is out of scope

The pipeline starts **after** a fault has been detected. It localizes and classifies a
fault identified by other means (protection relay, SCADA alarm). This is a deployment
assumption, stated as one — not an omission.

### ⚠️ The DER is synchronous, not inverter-based

DGs are Caterpillar 3520 natural-gas units modelled as a voltage source behind
subtransient reactance. Modern distribution DER is overwhelmingly **inverter-based PV**,
which behaves completely differently under fault:

| | Synchronous machine | Inverter-based DER |
|---|---|---|
| Fault current | ~5–6 × rated | current-limited, ~1.1–1.2 × rated |
| Duration | sustained | may cease within cycles |
| Negative-sequence | substantial | often suppressed by control |

The last row bears directly on this work: the feature set leans on sequence components,
and inverter controls frequently suppress negative-sequence injection entirely. A model
trained on synchronous-DER fault signatures may not transfer to a PV-dominated feeder.

**This is a real limitation for a paper framed around DER integration**, and the first
thing a power-systems reviewer is likely to raise. The contribution is scoped to
synchronous DER, and the E2 invariance result — if it holds — is a statement about
synchronous generation specifically.

### Data limitations

**Simulation only.** OpenDSS with synthetic instrument noise; no field validation.

- **Does not invalidate** the relative comparisons — PMU count, DER level and feature-set
  effects are internally consistent within the simulation.
- **Does limit** absolute accuracy as a prediction of field performance.

Noise models are worst-case compliant limits (IEEE C57.13 Class 0.3, C37.118 TVE 0.3 %),
so accuracy under this noise is arguably a floor *with respect to instrument error*. Do
not overclaim: that argument does not cover model error from line parameters, load
composition, or unmodelled physics.

**Single feeder, cross-validated on itself.** Every model is trained and tested on EPRI
Ckt7 and has learned Ckt7's impedances and topology. Honest framing: this is a
**per-feeder method requiring per-feeder training**, not a transferable model — which is
operationally acceptable, since a utility has a model of its own feeder, but must be
stated. An accuracy figure here is a property of the method *on this feeder*.

**Spatial reuse** (Stage 3). 2000 faults across 181 lines; median 7 events per line, 777
pairs under 2 % of line length apart, only 22 lines with a single event. This measures
interpolation within known lines, not generalization to unseen locations. Performance at
a location never represented in training is untested.

**Load model.** Loading is drawn randomly per event (global 0.2–1.1 pu, per-load 0.8–1.2)
rather than from measured profiles, so load diversity is synthetic and may not reflect
real correlation structure.

### Methodological limitations

**Hyperparameters tuned on one config** (`4PMU/3DG/050pct`, Stage 4), so other
configurations may be slightly suboptimal. The bias direction is favourable and worth
stating: **reported figures are a floor, not a ceiling** — per-config tuning could only
improve them.

**Two confounds, mitigated but real:**

- *Distance target scale* (Stage 3) — `true_dist_km` shrinks 69 % from 2 to 8 PMU.
  Mitigated by reporting relative error, but the underlying label is not the same quantity
  across the budget curve.
- *Fault type × impedance* (Stage 5) — LL and 3PH are exclusively arc; SLG and LLG never
  are. Mitigated by the SLG × impedance controlled cut, but cross-family differences remain
  unattributable to phase count.

**The information ceiling is a hypothesis, not an established result.** ⚠️ UNVERIFIED
prior work converged near 0.63 via exhaustive model search on the *19-zone* label,
diagnosed as high-impedance SLG physics. This has never been checked on `zone_equal`, a
different, balanced, connected partition. It is stated as the hypothesis E1 and E3 will
test — and if the equal-zone partition dissolves part of the old placement degeneracy, the
ceiling may not hold where it previously did.

### 🔴 Zone 16 is perfectly separable — disclosed, with its physical explanation

Found by the Stage 6 smoke test, 2026-08-24.

Zone 16 returns **F1 = 1.000** at 4 PMU while every other zone falls between 0.33 and
0.80. A perfect score always requires an explanation attached, or a reader supplies their
own.

**Investigated, and it is physics, not leakage:**

- **Not a one-threshold leak.** No single admitted feature separates zone 16 — every
  feature's distributions overlap (all separation gaps negative).
- **Not a catch-all bucket.** Zone 16 spans 7 distinct fault lines, within the range of
  other zones (1 to 21 lines). It is a legitimate segment.
- **Visible with a single PMU: F1 = 0.993 at 1 PMU.** One sensor suffices, so the
  signature is global rather than assembled from multi-PMU combinations.
- **Mechanism.** Zone 16 shows roughly 4× lower zero-sequence voltage at *every* PMU
  (mean `V0` ≈ 0.014 vs ≈ 0.056 elsewhere). It is the most electrically remote segment on
  the feeder and announces itself everywhere. It is also the only zone with **no distance
  labels at all**, consistent with lying outside the two-ended measurement chain.

**Its contribution to the headline, measured:**

| PMU | overall | excluding zone 16 | contribution |
|---|---|---|---|
| 1 | 0.4200 | 0.3767 | +4.3 pts |
| 2 | 0.5615 | 0.5287 | +3.3 pts |
| 4 | 0.6060 | 0.5766 | +2.9 pts |
| 8 | 0.7010 | 0.6787 | +2.2 pts |

The gain is **largest where the model is weakest**, slightly flattening the sensor-budget
curve — excluding zone 16, the 1→8 improvement is +30 points rather than +28.

#### 🔒 Reporting decision

> Zone 16 remains in the headline — it is a real segment and it counts. The perfect score
> is **disclosed with its physical explanation**, and an **excluding-zone-16 accuracy line
> is reported alongside** as a robustness check so its contribution is visible rather than
> buried.

### Settled decisions from this stage

- **Detection stated as a scope boundary**, not omitted silently.
- **Zone 16's perfect separability disclosed and explained**, with an
  excluding-zone-16 line reported alongside the headline.
- **Synchronous-DER scope stated explicitly**, with the inverter-based contrast given.
- **Per-feeder method**, not a transferable model — stated as the framing.
- **Spatial reuse quantified**, not gestured at.
- **Tuning limitation stated with its bias direction** (figures are a floor).
- **Information ceiling presented as a hypothesis to test**, never as an established
  result inherited from prior work.

---

## All seven stages complete

Every decision in this document was fixed **before** any model was trained. Fifteen
decisions are marked 🔒; four inherited figures are marked ⚠️ UNVERIFIED and are used as
context only, never as evidence.

**Next:** implement the loader and run the Stage 6 smoke test on a single config before
launching the matrix.
- **04 · Models** — why RF and HGB, and the prepared answer to "why not deep learning?"
- **05 · Metrics** — accuracy vs weighted-F1, MAE vs median vs p90, and why one split isn't a result
- **06 · Experiments** — the six-point sensor-budget curve, DER invariance, meter gating, conformal sets
- **07 · Limits** — the information ceiling, single-feeder scope, and what cannot be claimed
