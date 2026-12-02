# IV–VI. Results, Discussion, Conclusion — draft

*Drafted 2026-11-19 to follow Sec. III-D of `PAPER_DRAFT_2026-09-08.md`. Every number
is from `CANONICAL_NUMBERS.md` (E12: 10 seeds, 42–51, 5-fold out-of-fold CV, mean ±
seed std). Items in [brackets] are open for the authors. Sec. IV-E is waiting on E13.
Updated 2026-12-01: DER mechanism (E14, `ml_training/e14_der_mechanism.py`) replaces the
untested explanation in Sec. V; HIF-by-DER added to IV-B; replacement abstract below.
Setup facts for Sec. III are in `SETUP_REFERENCE.md`.*

## Replacement abstract (draft)

Distributed energy resources (DER) change the fault currents that feeder fault-location
methods rely on. We evaluate a PMU-only machine-learning pipeline for fault-zone
identification, distance estimation and fault-type classification on the EPRI Ckt7 feeder
(12.47 kV) with 0–3 synchronous generators (0–91 % of peak load), 1–8 PMUs, stochastic
load and instrument noise per IEEE C57.13 and IEC/IEEE 60255-118-1, over 2,000 faults per
configuration and 10 random seeds. With 6 PMUs at the highest DER level, a Random Forest
identifies the faulted zone among 16 in 67.5 % of events (93.4 % top-3, 9.0 % majority
baseline), and gradient boosting estimates fault distance with a 80 m mean absolute error,
3.3× lower than a classical two-ended impedance estimator on the same events. Fault
resistance is the main limit: bolted faults are located correctly in about 90 % of cases,
288 Ω faults in 44 %. Adding DER improves the learned models, mostly on high-impedance
faults, and degrades the two-ended estimator by 86 %; both effects are concentrated in
faults upstream of the DER, where DER back-feed raises the current at intermediate PMUs.
Because the models use PMU channels only, results are unaffected by smart-meter
communication loss.

[≈150 words. Check: "80 m" assumes nearest-PMU distance framing is kept (Sec. IV-C).]

## IV. Results

All results are 5-fold out-of-fold predictions repeated over 10 random seeds and
reported as mean ± seed standard deviation. The headline configuration is 3 DG
(91 % of peak load). Because the models use PMU channels only, every result is
unchanged across the 10–80 % smart-meter dropout sweep.

### A. Zone Identification

Table [III] gives 16-zone accuracy for the Random Forest (RF) classifier against the
SVM baseline. With a single substation PMU the RF identifies the faulted zone in
42.0 ± 0.6 % of events, already 4.6× the 9.0 % majority baseline. Accuracy rises to
60.6 ± 0.4 %, 67.5 ± 0.6 % and 69.0 ± 0.5 % at 4, 6 and 8 PMUs. The gain flattens
after 6 PMUs (+1.5 points from 6 to 8, against +6.9 from 4 to 6). Top-3 accuracy
reaches 93.4 ± 0.3 % at 6 PMUs: when the RF's first choice is wrong, the true zone is
usually an adjacent one, which still narrows a crew's patrol to a few zones. The RF
outperforms the SVM at every PMU count, and its margin grows with sensor count (+8.0
points at 1 PMU, +14.0 at 8).

| PMU | RF accuracy | top-3 | macro-F1 | SVM accuracy |
|---|---|---|---|---|
| 1 | 42.0 ± 0.6 % | 70.5 ± 0.4 % | 40.8 ± 0.7 % | 34.0 ± 0.4 % |
| 2 | 55.2 ± 0.6 % | 79.8 ± 0.5 % | 54.4 ± 0.6 % | 49.3 ± 0.2 % |
| 3 | 57.5 ± 0.5 % | 85.6 ± 0.7 % | 56.2 ± 0.6 % | 50.2 ± 0.3 % |
| 4 | 60.6 ± 0.4 % | 89.5 ± 0.6 % | 59.5 ± 0.4 % | 51.0 ± 0.4 % |
| 6 | 67.5 ± 0.6 % | 93.4 ± 0.3 % | 68.1 ± 0.7 % | 54.1 ± 0.3 % |
| 8 | 69.0 ± 0.5 % | 93.8 ± 0.4 % | 69.5 ± 0.5 % | 55.0 ± 0.3 % |

Table [III]. 16-zone identification, 3 DG (10 seeds).

Zone 16 contains the 139 faults that lie outside the two-ended PMU chain, and the RF
classifies it almost perfectly. Excluding it, 6-PMU accuracy is 65.0 ± 0.7 % (8 PMU:
66.7 ± 0.5 %); the ordering across PMU counts is unchanged.

**Effect of DER.** Zone accuracy *increases* with DER penetration at every PMU count:
from 63.2 % (0 DG) to 67.5 % (3 DG) at 6 PMUs, and by +2.8 to +7.7 points across all
deployments. Each increase exceeds twice the seed standard deviation. The largest gain
is at 1 PMU (+7.7 points), where the substation measurement alone has the least
information to begin with. The gain is almost entirely on high-impedance faults (Sec.
IV-B); bolted-fault accuracy changes by at most 1.2 points at 2 PMUs or more.

### B. Dependence on Fault Resistance

Fault resistance dominates zone accuracy. For single-line-to-ground faults at 6 PMUs,
accuracy is 89.6 ± 0.9 % for bolted faults (0.5 Ω), 52.3 ± 0.5 % for wet-grass faults
(144 Ω) and 44.3 ± 1.8 % for dry-grass faults (288 Ω). The same ordering holds at every
PMU count. Adding sensors helps the high-impedance classes most: from 4 to 8 PMUs,
dry-grass accuracy rises by 11.6 points, bolted by 7.4 points.

DER also helps the high-impedance classes most. At 6 PMUs, going from 0 to 3 DG raises
wet-grass accuracy from 44.6 ± 1.0 % to 52.3 ± 0.5 % and dry-grass from 39.0 ± 1.4 % to
44.3 ± 1.8 %, while bolted moves from 88.4 % to 89.6 %. With a single substation PMU the
wet-grass gain is 17.5 points (14.2 → 31.7 %). High-impedance faults are also the hardest
to locate in distance: at 6 PMUs and 3 DG the HGB MAE is 229 m (wet grass) and 242 m (dry
grass) against 43 m for bolted faults. Fewer PMUs hurt these classes disproportionately:
below 4 PMUs their MAE exceeds 500 m.

### C. Distance Estimation

The Histogram Gradient Boosting (HGB) regressor estimates distance from the nearest
upstream reference PMU. At 3 DG the mean absolute error (MAE) is 93 ± 2 m, 80 ± 1 m and
73 ± 1 m at 4, 6 and 8 PMUs, with medians of 43, 38 and 36 m (Fig. [X]). Because the
target is measured from the nearest PMU, it shrinks as PMUs are added, so relative MAE
(13.4–14.9 %) does not fall the way absolute MAE does. [Decide which framing leads.]

**Learned versus analytic.** On identical events, the classical two-ended impedance
estimator (Sec. III-D) has an MAE 3.0–4.1× that of HGB at every PMU count (e.g. 278 m
vs 85 m at 6 PMUs, averaged over DG levels). DER widens the gap. From 0 to 3 DG, the
analytic MAE rises by 86 % (271 → 502 m), while HGB's falls by 27 % (135 → 98 m).

The advantage is not uniform. On bolted faults the learned model is 1.5× better (33 vs
49 m at 8 PMUs). On arc faults the analytic estimator is better (39 vs 52 m). On wet-
and dry-grass faults the learned model is 3.9× better (100 vs 392 m and 110 vs 426 m).

### D. Fault-Type Classification

Fault type is the easiest task: RF accuracy is 95.4–96.7 % across all deployments
(10 classes, 23.4 % majority baseline), and 4-family accuracy (SLG/LLG/LL/3φ) is
95.8–97.2 %. A single PMU is nearly sufficient, since phase identity is visible
feeder-wide. Fault type uses all 31 features per PMU. This choice was made after the
first experiments and is disclosed as such.

### E. Sensitivity to PMU Placement

[Pending E13. Fifteen 6-PMU placements drawn from the 8-PMU site pool, with the
substation and trunk-end PMUs fixed. Report: range of zone accuracy across placements vs
seed std; baseline rank; distance MAE spread. Full topology / electrical-distance /
DER-aware comparison planned once raw simulation data is regenerated — see future work.]

## V. Discussion

**What limits accuracy.** The fault-resistance results (Sec. IV-B) indicate that the
limit is mostly in the measurements, not the model. A 288 Ω ground fault on a
12.47 kV feeder draws a few tens of amperes, comparable to load-current variation, so
its signature at a distant PMU is small next to CT and PT noise. Bolted faults on the
same feeder are located correctly in about 90 % of cases. Adding PMUs, which moves a
sensor electrically closer to more faults, helps the high-impedance classes most. This
points to signal strength at the sensors as the main factor. We do not claim the classifier is irrelevant: the RF leads the SVM by 8–14
points on identical features.

**Where the DER effects arise.** Because the same 2,000 faults are simulated at every DER
level, the effect of DER can be read event by event. All three DGs join the trunk between
PMU5 and PMU8 (1.48–1.90 km from PMU2). We split faults into those upstream of PMU5,
between PMU5 and PMU8, and downstream of PMU8 (E14).

*Downstream of the DGs, DER changes nothing.* At 6 PMUs the PMU8–PMU11 section has the
same analytic MAE at 0 and 3 DG (420 vs 423 m) and the same learned MAE (60 vs 58 m), and
the fault current measured at PMU8 and beyond changes by under 5 %.

*Upstream of the DGs, DER back-feeds the fault.* From 0 to 3 DG, the median fault-current
change seen at PMU4 and PMU5 rises by a factor of 4.0–5.3 in positive sequence and 4.6–8.6
in zero sequence. These faults carry most of the zone-accuracy gain (+7.2 points, against
+3.3 in the DG section and +2.1 downstream; 3 seeds, paired events), and within them
wet-grass faults gain most (+18.3 points). This is consistent with DER lifting a weak
high-impedance signal at the intermediate PMUs above the instrument noise floor. We have
not shown that this is the cause.

*The two-ended estimator degrades in the same regions.* Its MAE rises from 152 to 329 m
in PMU2–PMU4 and from 136 to 216 m in PMU5–PMU8. In PMU5–PMU8 the DGs inject current
inside the section that neither PMU measures, which violates the estimator's assumption
directly. In PMU2–PMU4 that explanation does not apply: the back-feed passes through, and
is measured by, PMU4. Yet even bolted faults on the trunk there degrade (median 32 → 95 m).
Candidate causes are measurement error in the now-large far-end current and the tapped
laterals and loads that the formula neglects; the far-end current share alone does not
explain the pattern. Separating them requires rerunning the estimator on noise-free
phasors [pending raw simulation data].

These results are for synchronous machines. Inverter-based DER limits fault current to
roughly 1.1–1.5 p.u. and would supply a much weaker back-feed; we expect the benefit to
the learned model to shrink for inverter-dominated feeders [cite].

**Where the analytic method still wins.** On arc faults (2 Ω, LL and 3φ) the
estimator's assumptions hold: the fault is low-impedance and balanced enough that both
ends see a clean signal. Its 39 m MAE beats HGB's 52 m. A practical scheme could
therefore use the analytic estimate for low-impedance phase faults, which the fault-type
classifier identifies at over 95 % accuracy, and the learned estimate otherwise.

**Limitations.** (i) One feeder, simulated in OpenDSS steady-state phasor solutions;
transients, arcing dynamics and CT saturation are not modelled. (ii) DER is synchronous
only, at three fixed sites. (iii) Zones are 16 equal-length, connected segments; other
zone definitions (e.g. by protection device) may change absolute accuracy. (iv) PMU
sites are a fixed nested set; placement sensitivity is examined only within the 8-site
pool (Sec. IV-E).

## VI. Conclusion

This paper evaluated a PMU-only machine-learning pipeline for fault zone identification,
distance estimation and fault-type classification on the EPRI Ckt7 feeder across 0–3
synchronous DG units, with measurement noise matched to instrument standards and
results repeated over 10 seeds. With 6 PMUs at 3 DG, the RF identifies the faulted zone
among 16 in 67.5 % of events (93.4 % top-3), and HGB locates faults with an 80 m MAE.
Because it uses PMU channels only, the pipeline is unaffected by smart-meter
communication loss. Fault resistance, rather than sensor count beyond about 6 PMUs, is
the main limit on accuracy. Synchronous DER improves the learned estimators while
degrading the classical two-ended estimator by 86 %, so learned methods are most
valuable on feeders with high DER penetration.

Future work will (i) compare PMU placement strategies based on feeder topology,
electrical distance and DER proximity at a fixed sensor budget, (ii) model inverter-based
DER, and (iii) validate on a second feeder.
