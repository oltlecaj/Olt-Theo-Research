# Robustness of Machine-Learning Fault Localization in DER-Rich Distribution Feeders Under Sparse PMU Sensing

Olt Lecaj (Student Member IEEE), Theodore Lodge (Student Member IEEE)
School of Engineering, Manhattan University, Bronx, New York

*Working draft for 2026-12-07 (action plan step 5). Merges `PAPER_DRAFT_2026-09-08.md`
(Secs. I–III) with `RESULTS_DISCUSSION_DRAFT.md` (Secs. IV–VI). Setup facts follow
`SETUP_REFERENCE.md`; every result number is from `CANONICAL_NUMBERS.md` (E12) or
E13/E14/E15 (`ml_training/e1*_summary.csv`).
Items in [brackets] are open for the authors. Title is a placeholder matching the
11-19 framing.*

## Abstract

Distributed energy resources (DER) change the fault currents that feeder fault-location
methods rely on. We evaluate how robust machine-learning fault localization is to DER
penetration, sparse PMU sensing and high-impedance faults on the EPRI Ckt7 feeder
(12.47 kV), with 0–3 synchronous generators (0–86 % of peak load), 1–8 PMUs, stochastic
load and instrument noise per IEEE C57.13 and IEC/IEEE 60255-118-1, over 2,000 faults per
configuration and 10 random seeds. With 6 PMUs at the highest DER level, a Random Forest
identifies the faulted zone among 16 in 67.5 % of events (93.4 % top-3, 9.0 % majority
baseline), and gradient boosting estimates fault distance with an 80 m mean absolute
error, 3.3× lower than a classical two-ended impedance estimator on the same events.
Fault resistance is the main limit: bolted faults are located correctly in about 90 % of
cases, 288 Ω faults in 44 %. Adding DER improves the learned models, mostly on
high-impedance faults, and degrades the two-ended estimator by 86 %; both effects are
concentrated in faults upstream of the DER, where DER back-feed raises the current at
intermediate PMUs. At a fixed budget of seven PMUs, no placement is best on every task:
the baseline identifies the zone best, a placement at equal electrical-distance steps
estimates distance best, and a placement by branching density does worst.

Keywords—fault location, distributed energy resources, phasor measurement units, machine
learning, high-impedance faults

## I. Introduction

[Amin's 11-18 email reviewed a *revised* introduction from Olt that is not in this repo.
If that version exists, it replaces this section; keep only the contributions paragraph
below, whose numbers are current.]

DER integration has grown rapidly with rising demand from data centers and
electrification, since new transmission and distribution capacity is costly and slow to
build. DER offers decarbonization, generation close to load, lower customer bills and
greater resilience [1], and the global DER market is projected to grow at a compound
annual rate of 12.4 % through 2035 [2]. This growth places generation throughout
distribution networks whose protection was designed on the assumption that no generation
exists downstream of the substation.

Distribution protection is coordinated for unidirectional power flow: during a fault,
current flows from the substation toward the fault, and interrupting devices are graded
to isolate it. DER introduces bidirectional current that can desensitize relays or cause
fuses and breakers to operate out of sequence [3]. The amount of DER a feeder can
accommodate without such effects is its hosting capacity [4]. As penetration rises, both
fault localization and time-overcurrent coordination become harder, and some faults may be
left uncleared [5]. Accurate fault localization under high DER penetration would shorten
service restoration and is of direct value to utilities.

Much prior work considers inverter-based DER, whose fault current is limited to about
1.0–1.2 p.u. of rating [6]. This study instead models natural-gas synchronous generators,
whose fault current is limited only by their subtransient reactance. The Caterpillar 3520
modelled here has X"d = 0.156 p.u. [7], within the 0.15–0.25 p.u. range typical of
salient-pole machines [8], and supplies about 3.7 times rated current (346 A) at its point
of connection [OpenDSS gives 425 A, 4.6× rated, for a three-phase fault at the DG bus —
reconcile], roughly three times the contribution of an inverter of equal rating. Such
contributions alter the currents that both protection and fault location depend on.

Machine-learning fault location studies commonly report accuracy above 95 % under fixed
load, noise-free measurement and dense sensing; [15], for example, reports about 96 % on
a small test feeder with micro-PMUs [add 1–2 more; see candidates at the end of Sec. II]. Under those conditions localization is nearly deterministic, and high accuracy
reflects the tractability of the problem more than the quality of the method. A deployed
feeder instead presents stochastic load, instrument error, few sensors and
high-impedance faults. This paper characterizes machine-learning fault zone
identification, distance estimation and fault-type classification under such conditions.
Realism is imposed along five dimensions: stochastic load variation through a
two-layer customer model; instrument error compliant with IEEE C57.13 and IEC/IEEE
60255-118-1; sparse sensor deployment at 1 to 8 PMUs rather than full observability; DER
penetration from 0 to 86%; and time-based protective device operation using published TCC
melting characteristics. The study is conducted on the EPRI Ckt7 feeder (12.47 kV, 867
customers) in OpenDSS across 2,000 simulated fault events per configuration.

The research question is how robust machine-learning fault localization is, in a feeder
with high DER penetration, to sparse PMU sensing and high-impedance faults, and how it
compares with conventional two-ended impedance-based fault location under the same
conditions. The contributions are as follows.

1. Fault zone identification is quantified across PMU budgets of 1 to 8, reaching 60.6 %,
   67.5 % and 69.0 % at 4, 6 and 8 PMUs against a 9.0 % majority baseline, with a
   breakdown by fault resistance that identifies high-impedance faults as the main limit.
2. Learned distance estimation is compared with the two-ended impedance method on
   identical events (80 m vs 278 m mean absolute error at 6 PMUs). The two respond to DER
   in opposite directions, and both responses are traced to faults upstream of the DER.
3. Sensitivity to PMU placement is measured at a fixed sensor budget, across subsets of
   the existing sites and against topology-based and electrical-distance-based
   placements, showing that the placement best for zone identification is not the best
   for distance estimation.

Because these results are obtained under degraded conditions, they are not directly
comparable to accuracies reported under idealized simulation; they are intended to
characterize achievable performance rather than to maximize a benchmark score.

The remainder of this paper is organized as follows. Section II reviews prior work.
Section III presents the feeder model, measurements, fault scenarios, analytic baseline
and learning setup. Section IV presents the results, Section V discusses them, and
Section VI concludes.

## II. Previous Research

Prior studies have explored various approaches for fault detection and classification in
distribution systems. [9] proposes a machine-learning-based method, specifically an
EMD-SVM/SVR approach for fault detection, classification, and localization in
renewable-integrated distribution systems using single-end substation measurements. [10]
proposes a fault detection scheme in dc distribution networks using adaptive boosting,
while also addressing the distributed generation problem; the method is not applied to ac
networks. [11] proposes a traveling-wave-based fault location approach on the IEEE 34-node
system, feeding Karrenbauer- and discrete-wavelet-transformed current and voltage
measurements into a Random Forest. Traveling-wave approaches require transient,
high-sample-rate data and do not apply to steady-state phasor measurements. [12] uses the
IEEE 34-bus feeder to locate faults and classify fault types with an SVM, using per-phase
voltage and current magnitudes, voltage phase angles, and fault impedances from
time-domain simulations at multiple nodes. Unlike [11], the approach is data-driven rather
than wave-based, but both rely on time-domain simulation. Phase-angle variations between
buses were most informative for zone localization, and voltage magnitude imbalance and
fault impedance for fault identification. [13] uses CTs across the feeder to locate faults
by comparing pre- and post-fault current magnitudes in each section, and a discrete
Fourier transform to classify the fault type, again from time-domain simulations. [14]
locates faults from smart-meter voltage deviations and short-circuit theory, with and
without outage mapping, and shows that localization is possible without synchronized
phasor measurements; it does not use machine learning. [15] extracts frequency harmonics
from micro-PMUs on the IEEE 11-node feeder with DGs and locates faults from voltage data
alone with an SVM, at about 96 % accuracy.

Impedance-based fault location assumes a radial feeder with a single source, and DER
violates that assumption: generator infeed between the measurement point and the fault
biases the apparent impedance [16], [C1]. Extensions use synchrophasors from several
points along the feeder to account for DER contributions [C2], or combine impedance
estimates with machine learning [C3]. Our two-ended baseline [16] is the simplest member of
this family and serves as a reference for how much a learned model gains under DER.

PMU placement in distribution networks is usually posed as an observability or
state-estimation problem, solved by integer programming or greedy information-based
selection [C4], [C5]; placement for fault location specifically has received less
attention [C6]. These methods typically assume that every bus can host a sensor and that
the objective is observability rather than localization accuracy. We do not optimize
placement; instead we measure how sensitive learned localization is to placement at a
fixed sensor budget, comparing the deployment used throughout with placements derived
from feeder topology and from electrical distance (Sec. IV-E).

Two gaps follow. First, most learned fault-location results are reported without
instrument noise, load variation or sparse sensing, and rarely against a conventional
method on identical events. Second, little is known about how DER penetration and sensor
placement interact with learned localization on a realistic feeder. This paper addresses
both.

[CANDIDATE REFERENCES from a web search, 2026-12-02. Verify authors, venue and details on
IEEE Xplore / the publisher page before citing; I have only abstracts or snippets for these.
- C1: review of DER impact on impedance-based fault location (infeed error downstream of
  DG); also "Fault Location in Distribution Feeders with Distributed Generation using
  Positive Sequence Apparent Impedance" (academia.edu PDF).
- C2: Chandran et al., "An extended impedance-based fault location algorithm in power
  distribution system with distributed generation using synchrophasors," IET Gener.
  Transm. Distrib., 2024, doi:10.1049/gtd2.13086.
- C3: "A hybrid approach for fault location in power distributed networks: Impedance-based
  and machine learning technique," Electric Power Systems Research, 2022 (ScienceDirect
  S0378779622002978).
- C4: "Optimal Micro-PMU Placement Using Mutual Information Theory in Distribution
  Networks," Energies, vol. 11, 2018, doi:10.3390/en11071917.
- C5: Abdolahi et al., "A reliability-based optimal μ-PMU placement scheme ...," IET Sci.
  Meas. Technol., 2021, doi:10.1049/smt2.12067.
- C6: "Fault Detection and Localization in Active Distribution Networks using Optimally
  Placed Phasor Measurements Units," arXiv:2204.05690 (check for a published version).
- For the >95 % claim: e.g. Liu et al., XGBoost + SVM fault location, IET Cyber-Phys.
  Syst., 2021, doi:10.1049/cps2.12022 (check the accuracy it reports).]

## III. Methodology

### A. Test Feeder, Load Model, and DER

The test feeder is the EPRI Ckt7 distribution system (12.47 kV, 1,255 buses, 867
customers). Unlike the common IEEE test feeders, it includes real-world geometry and load
allocation. Customer load demand is given by (1).

    Load_i = base_i x L_1 x L_2,i                                    (1)

base_i is the customer's base demand, L_1 is a global multiplier representing time of day,
drawn per event from U(0.2, 1.1), and L_2,i is a per-customer multiplier drawn
independently from U(0.8, 1.2).

The DER is a 1.6 MW / 2.0 MVA natural gas synchronous generator (Caterpillar 3520)
connected through a grounded-wye/grounded-wye step-up transformer with an assumed 5.75 %
impedance; a delta/grounded-wye connection did not converge. It is modelled as a voltage source with
EMF = V_1 + I_1 · Z", where V_1 and I_1 are the pre-fault terminal voltage and current and
Z" = 0.0019 + j0.0180 Ω is the subtransient impedance; the EMF is recomputed per event from
the pre-fault operating point. Up to three generators are connected at buses 181991,
181935 and 181980, giving 0, 29, 58 and 86 % of the 5.56 MW feeder peak. All three join the
trunk between PMU5 and PMU8, 1.48–1.90 km from PMU2. Fig. 1 shows the feeder, the 16
fault zones, the PMU sites and the DG sites.

[Fig. 1: `Feeder_Map/ckt7_final_setup.png`, left panel. EPRI Ckt7 with 16 fault zones,
8 PMU sites and 3 DG sites.]

### B. Measurement Units

PMUs are placed on 8 of 19 recorded line sections (Table I). Deployments are nested:
1 PMU = {PMU2}; 2 = {2, 11}; 3 = {2, 8, 11}; 4 = {2, 4, 8, 11}; 6 = {2, 4, 5, 8, 11, 18};
8 = {2, 4, 5, 8, 9, 11, 17, 18}. The candidate sites come from an earlier sensor study on
this feeder; of its 20 monitored locations, two coincided, leaving 19 distinct sites.
The PMU sets were built by greedy forward selection: starting from the substation PMU,
sensors were added one at a time, each time choosing the site that most increased zone
accuracy. The 4-, 6- and 8-PMU cases are therefore stages of a single build-out, not
independently optimized designs, and greedy selection does not guarantee the best set
of any size. Sensitivity to this choice is examined in Sec. IV-E.

| PMU | Line | On trunk | km from PMU2 (trunk join) | Peak current | CT ratio | Deployments |
|---|---|---|---|---|---|---|
| PMU2 | 298366 | yes | 0.159 | 298 A | 600:5 | 1, 2, 3, 4, 6, 8 |
| PMU4 | 157152 | yes | 0.887 | 234 A | 400:5 | 4, 6, 8 |
| PMU5 | 157168 | yes | 1.336 | 223 A | 400:5 | 6, 8 |
| PMU8 | 175060 | yes | 2.025 | 56 A | 100:5 | 3, 4, 6, 8 |
| PMU9 | 175064 | yes | 2.449 | 29 A | 50:5 | 8 |
| PMU11 | 175087 | yes | 2.773 | 23 A | 50:5 | 2, 3, 4, 6, 8 |
| PMU17 | 262345 | no | 1.843 | 35 A | 50:5 | 8 |
| PMU18 | 174952 | no | 1.843 | 29 A | 50:5 | 6, 8 |

Table I. PMU sites and CT ratings. [Column "km": trunk-join distance. Check whether to
measure from substation or PMU2.]

CT ratios were set to I_peak/0.7, rounded up to standard ratios. Each PMU reports voltage
and current magnitudes and angles from current and voltage transformers on every phase
with a GPS time reference. Instrument transformers are modelled to IEEE C57.13-2016 Class
0.3, and synchrophasor reporting to IEC/IEEE 60255-118-1-2018.

- Total vector error (TVE): 0.3 %, split equally between magnitude and angle
- Voltage transformer accuracy: ±0.3 %
- Current transformer magnitude accuracy: Equation (2)

    Error = 0.3% x (1 - log_10(p))                                   (2)

where p = I_PMU / I_rated. IEEE C57.13-2016 specifies Class 0.3 accuracy at two loading
points: ±0.3 % at rated current and ±0.6 % at 10 % of rating. Equation (2) interpolates
logarithmically between them, since ratio error grows as measured current falls relative
to the transformer's rating. Values of p are clamped at 0.1, so error below 10 % of rated
current is held at the 10 % value rather than extrapolated; this is mildly optimistic at
low loading, and approximately 8 % of readings fall in this range.

Smart meters (ANSI C12.20 Class 0.5) are simulated at all 867 customers, aggregated into 49
fuse-protection groups. They are not used by the models reported here. In a separate test,
aggregated meter features added 12 points of zone accuracy at 1 PMU but only 1–2 points at
6–8 PMUs, almost entirely on bolted faults; on high-impedance faults, where no fuse
operates and no meter goes dark, they added nothing or slightly reduced accuracy. A single
additional PMU was worth more than the entire meter deployment. [Report this test in the
paper, or keep it as one sentence?]

### C. Protection and Fault Scenarios

The feeder is protected with 20 fuses on laterals of the main trunk and 28 fuses on
sub-laterals, sized at 2.5× lateral peak current and rounded up to standard EEI-NEMA
T-links. Each lateral fuse is sized at 2× its sub-lateral fuse so that the sub-lateral fuse
blows first.

A fuse blows when its TCC melt time is shorter than the clearing time, set to a constant
0.5 s. IEEE 1547 requires the DER to disconnect within 0.16 s, preventing DERs from
blowing fuses downstream of the fault.

The same 2,000 fault events (location, type and resistance) are simulated in every PMU ×
DER configuration, so all comparisons across DER level and PMU count are paired. 29.7 % of
faults lie on the trunk, the rest on laterals.

| Fault class | Resistance | Families | Events |
|---|---|---|---|
| Bolted | 0.5 Ω to ground | SLG, LLG | 450 |
| Arc | 2 Ω phase-phase | LL, 3φ | 400 |
| Wet grass | 144 Ω to ground | SLG, LLG | 575 |
| Dry grass | 288 Ω to ground | SLG, LLG | 575 |

Table II. Fault classes. By family: SLG 1,400 (≈467 per phase), LL 300, LLG 200, 3φ 100;
10 fault-type classes in total.

### D. Zones and the Analytic Baseline

The feeder is divided into 16 connected zones of approximately equal length (0.50–1.10
km, 54–181 events each; majority baseline 9.0 %). Zone 16 holds the 139 faults on lines
outside the two-ended PMU chain, which have no bounding PMU pair and hence no distance
label. [Amin: justify equal-length zones; a relabeling sensitivity check needs no new
simulation.]

A two-ended impedance estimator [16] serves as the conventional baseline. For a fault
between PMU_A and PMU_B on a section of length L and per-unit-length impedance Z_L, the
voltage at the fault seen from each end is

    V_f = V_1 - I_1 · Z_L · d                                        (3)
    V_f = V_2 - I_2 · Z_L · (L - d)                                  (4)

Equating (3) and (4) gives the apparent impedance from PMU_A to the fault,

    Z_AF = Z_L · d = [V_1 - V_2 + I_2 · Z_L · L] / (I_1 + I_2)       (5)

using positive-sequence phasors. Distance is obtained from the reactance X_AF = Im(Z_AF),
mapped to kilometres through the cumulative reactance of the path from PMU_A, which
allows for conductor changes along the section. Fault resistance adds mainly to the real
part of Z_AF, so the reactance is the less biased of the two for resistive faults. The
residual Im(Z_AF / z̄), with z̄ the section's average impedance per km, measures how far the
apparent impedance departs from the line model; it reflects DER injection, tapped loads
and noise that (3)–(4) neglect. Neither the analytic estimate nor its residual is given to
the learned models, so the two methods are compared on independent inputs. Bounding pairs are 2-4, 4-8, 8-11 (4 PMU); 2-4, 4-5, 5-8, 8-11
(6 PMU); 2-4, 4-5, 5-8, 8-9, 9-11 (8 PMU).

### E. Learning Models and Evaluation

Zone identification uses 12 sequence-component features per PMU (pre-fault and during-
fault magnitudes and angle changes); fault-type classification uses all 31 recorded
features per PMU. A Random Forest (RF) classifies zone and fault type, with an SVM as
baseline; a Histogram Gradient Boosting (HGB) regressor estimates distance from the near
PMU of the bounding pair. Hyperparameters were tuned once on a designated configuration
and frozen for all others. All results are 5-fold out-of-fold predictions (stratified for
classification), repeated over seeds 42–51 and reported as mean ± seed standard deviation.
Metrics: zone accuracy, top-3 accuracy, macro-F1; distance MAE, median and relative MAE.

## IV. Results

The headline configuration is 3 DG (86 % of peak load). Because the models use PMU
channels only, every result is unchanged across the 10–80 % smart-meter dropout sweep.

### A. Zone Identification

Table III gives 16-zone accuracy for the RF classifier against the SVM baseline. With a
single substation PMU the RF identifies the faulted zone in 42.0 ± 0.6 % of events,
already 4.6× the 9.0 % majority baseline. Accuracy rises to 60.6 ± 0.4 %, 67.5 ± 0.6 % and
69.0 ± 0.5 % at 4, 6 and 8 PMUs. The gain flattens after 6 PMUs (+1.5 points from 6 to 8,
against +6.9 from 4 to 6). Top-3 accuracy reaches 93.4 ± 0.3 % at 6 PMUs: when the RF's
first choice is wrong, the true zone is usually an adjacent one, which still narrows a
crew's patrol to a few zones. The RF outperforms the SVM at every PMU count, and its margin
grows with sensor count (+8.0 points at 1 PMU, +14.0 at 8).

| PMU | RF accuracy | top-3 | macro-F1 | SVM accuracy |
|---|---|---|---|---|
| 1 | 42.0 ± 0.6 % | 70.5 ± 0.4 % | 40.8 ± 0.7 % | 34.0 ± 0.4 % |
| 2 | 55.2 ± 0.6 % | 79.8 ± 0.5 % | 54.4 ± 0.6 % | 49.3 ± 0.2 % |
| 3 | 57.5 ± 0.5 % | 85.6 ± 0.7 % | 56.2 ± 0.6 % | 50.2 ± 0.3 % |
| 4 | 60.6 ± 0.4 % | 89.5 ± 0.6 % | 59.5 ± 0.4 % | 51.0 ± 0.4 % |
| 6 | 67.5 ± 0.6 % | 93.4 ± 0.3 % | 68.1 ± 0.7 % | 54.1 ± 0.3 % |
| 8 | 69.0 ± 0.5 % | 93.8 ± 0.4 % | 69.5 ± 0.5 % | 55.0 ± 0.3 % |

Table III. 16-zone identification, 3 DG (10 seeds).

The RF classifies zone 16 almost perfectly. Excluding it, 6-PMU accuracy is 65.0 ± 0.7 %
(8 PMU: 66.7 ± 0.5 %); the ordering across PMU counts is unchanged.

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

The HGB regressor estimates distance from the nearest upstream reference PMU. At 3 DG the
mean absolute error (MAE) is 93 ± 2 m, 80 ± 1 m and 73 ± 1 m at 4, 6 and 8 PMUs, with
medians of 43, 38 and 36 m (Fig. [X], `fig_distance_cdf.pdf`). Because distance is
measured from the nearest PMU, sections shorten as PMUs are added, and the relative MAE
stays at 13.4–14.9 % across PMU counts.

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

To test how much the results depend on where the six PMUs sit, we retrained the zone and
distance models on all 15 six-PMU subsets of the 8-PMU site pool that keep the substation
PMU (PMU2) and the trunk-end PMU (PMU11), with the same events, features, frozen
hyperparameters and 10-seed protocol. For this comparison, distance is measured along the
path from PMU2 rather than from the nearest PMU, so that the target is the same for every
placement; its MAE is not comparable to Sec. IV-C.

Placement matters more than seed variation, but less than fault resistance or DER. At 3 DG,
zone accuracy ranges from 62.6 % to 67.9 % across placements (5.3 points, against a
0.6-point seed standard deviation). The deployment used in Secs. IV-A to IV-D (67.5 %)
ranks second of 15 and is within 0.4 points of the best placement, which replaces PMU18
with PMU17; it ranks between second and fourth at every DER level. The weakest placement
(PMU2, 8, 9, 11, 17, 18) omits both upstream trunk PMUs, PMU4 and PMU5, and the five strongest
all include PMU4. The DER trend of Sec. IV-A holds for every placement: zone accuracy rises
by 2.9 to 4.7 points from 0 to 3 DG.

Distance favours a different placement. At 3 DG the path MAE ranges from 140 m to 161 m;
the best placement (PMU2, 4, 5, 9, 11, 17) moves two sensors further downstream, and the
baseline ranks eleventh (154 m). A placement chosen for zone identification is therefore
not necessarily the best for distance estimation.

**Topology- and electrical-distance-based placements.** We compared the baseline, reduced
to seven PMUs (A: PMU2, 4, 5, 8, 9, 11, 17; PMU18 is dropped because it sits 80 m from
PMU17), with two placements built by fixed rules from sites outside the original pool,
each declared before any model was trained (Fig. [2]):

- **B, topology.** Every three-phase bus with three or more branches (44 candidates) is
  scored by the size of the largest branch leaving it; the seven highest-scoring buses
  receive a PMU on their incoming line.
- **C, electrical distance.** The feeder is an inverted T: a stem from the substation to a
  junction, then two arms. PMUs are placed at equal steps of cumulative positive-sequence
  impedance |Z1|: at the substation, at one and two thirds of the stem, at the junction,
  at the midpoint and end of the longer arm, and at the end of the shorter arm, taking arm
  ends on branches that carry load.

All three deployments were recorded in the same simulation run, so they see identical
faults, loads and DER states; only the sensor sites differ. Fault distance is measured
from the substation for all three, over all 2,000 events.

| DG | Zone acc. A / B / C | top-3 A / B / C | Distance MAE A / B / C |
|---|---|---|---|
| 0 | **65.7** / 62.5 / 60.8 % | 92.1 / 92.4 / 91.0 % | 166 / 186 / **151** m |
| 1 | **67.2** / 64.9 / 62.6 % | 92.7 / 92.6 / 91.6 % | 157 / 175 / **135** m |
| 2 | **68.9** / 65.0 / 63.9 % | 93.5 / 92.6 / 92.2 % | 138 / 168 / **131** m |
| 3 | **68.9** / 65.2 / 64.5 % | 93.8 / 92.6 / 92.4 % | 140 / 166 / **132** m |

Table [IV]. Baseline (A), topology-based (B) and electrical-distance-based (C) placement,
7 PMUs each (10 seeds; seed std ≤ 0.8 points for zone, ≤ 3 m for distance). Distance is
measured from the substation and is not comparable to Sec. IV-C.

No placement is best on every task. The baseline identifies the zone best at every DER
level, by 2.3–3.9 points over B and 4.4–5.0 points over C. The electrical placement
estimates distance best, 7–22 m (5–14 %) below the baseline, and classifies fault type
best (97.3–98.0 % against 95.2–96.8 %). The topology placement has the largest distance
error and is best on no task.

The differences are spatial. All seven topology sites lie on the stem between 1.1 and
2.4 km, where branching is densest, and none lies near the substation or on either arm.
At 3 DG, B gains up to 37 points on the stem zones around its sensors (9, 10, 13, 14) and
loses 19–35 points on the longer arm (zones 1–3, 5) and 59 points at the end of the
shorter arm (zone 4, covered by PMU17 in A). The electrical placement reaches both arm ends
and the substation, which is where its distance advantage comes from, but has no sensor on the
stem between 1.14 and 1.56 km from the substation, where A has PMU4. Zone 11 lies there: A
identifies it in every event, C in 44 %. C also does worse on high-impedance faults (dry
grass 37.7 % against 46.1 % at 3 DG), with bolted-fault accuracy equal.
Placing sensors evenly by impedance thus helps estimate how far away a fault is, while
closely spaced sensors along the stem help decide which zone it is in. DER improves all three placements by 2.7–3.7 points (0 to 3 DG), so the DER trend of
Sec. IV-A does not depend on placement.

A first version of C, with the shorter-arm sensor at the end of an unloaded 575 m stub,
did better than the loaded version on both tasks (zone 63.6–67.0 %, distance 124–143 m),
mainly because that sensor sits on zone 6 and identifies it perfectly. The loaded version
is reported as C because its site was chosen on physical grounds before training. With
either version, A identifies the zone best and C estimates distance best; only the zone
ordering of B and C changes.

[Fig. 2: (a) `Topology_PMU_Deployment/topology_deployment_7pmu.png`, (b)
`Electrical_PMU_Deployment/electrical_loaded_deployment_7pmu.png`. Topology-based and
electrical-distance-based 7-PMU deployments.]

## V. Discussion

**What limits accuracy.** The fault-resistance results (Sec. IV-B) indicate that the
limit is mostly in the measurements, not the model. A 288 Ω ground fault on a
12.47 kV feeder draws a few tens of amperes, comparable to load-current variation, so
its signature at a distant PMU is small next to CT and PT noise. Bolted faults on the
same feeder are located correctly in about 90 % of cases. Adding PMUs, which moves a
sensor electrically closer to more faults, helps the high-impedance classes most. This
points to signal strength at the sensors as the main factor. We do not claim the
classifier is irrelevant: the RF leads the SVM by 8–14 points on identical features.

**Where the DER effects arise.** Because the same 2,000 faults are simulated at every DER
level, the effect of DER can be read event by event. All three DGs join the trunk between
PMU5 and PMU8 (1.48–1.90 km from PMU2). We split faults into those upstream of PMU5,
between PMU5 and PMU8, and downstream of PMU8.

*Downstream of the DGs, DER changes nothing.* At 6 PMUs the PMU8–PMU11 section has the
same analytic MAE at 0 and 3 DG (420 vs 423 m) and the same learned MAE (60 vs 58 m), and
the fault current measured at PMU8 and beyond changes by under 5 %.

*Upstream of the DGs, DER back-feeds the fault.* From 0 to 3 DG, the median fault-current
change seen at PMU4 and PMU5 rises by a factor of 4.0–5.3 in positive sequence and 4.6–8.6
in zero sequence. These faults carry most of the zone-accuracy gain (+7.2 points, against
+3.3 in the DG section and +2.1 downstream; 3 seeds, paired events), and within them
wet-grass faults gain most (+18.3 points). This is consistent with DER lifting a weak
high-impedance signal at the intermediate PMUs above the instrument noise floor. We have
not shown that this is the cause. The zero-sequence figure is likely an upper bound: the
grounded-wye/grounded-wye interconnection (Sec. III-A) gives each DG a zero-sequence path,
raising its single-line-to-ground contribution to about 6.5× rated, which a delta-connected
interconnection would block.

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
the learned model to shrink for inverter-dominated feeders [6].

**Where the analytic method still wins.** On arc faults (2 Ω, LL and 3φ) the
estimator's assumptions hold: the fault is low-impedance and balanced enough that both
ends see a clean signal. Its 39 m MAE beats HGB's 52 m. A practical scheme could
therefore use the analytic estimate for low-impedance phase faults, which the fault-type
classifier identifies at over 95 % accuracy, and the learned estimate otherwise.

**Limitations.** (i) One feeder, simulated in OpenDSS steady-state phasor solutions;
transients, arcing dynamics and CT saturation are not modelled. (ii) DER is synchronous
only, at three fixed sites, behind a grounded-wye/grounded-wye transformer with an assumed
impedance; this overstates the DG ground-fault contribution relative to a delta-connected
interconnection. (iii) Zones are 16 equal-length, connected segments; other
zone definitions (e.g. by protection device) may change absolute accuracy. (iv) PMU
sites are a fixed nested set; placement is compared within the 8-site pool and against
topology- and electrical-distance-based alternatives (Sec. IV-E), not optimized.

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
valuable on feeders with high DER penetration. At a fixed budget of six PMUs, placement
within the existing site pool shifts zone accuracy by up to 5 points, and the placements
that serve zone identification and distance estimation best differ. Against rule-based alternatives at seven PMUs, the
baseline identifies the zone best, a placement at equal electrical-distance steps
estimates distance best, and a placement by branching density does worst, because it
leaves the feeder's extremities unobserved.

Future work will (i) study DER-aware placement and a formal placement optimization that
weighs zone and distance accuracy at a fixed sensor budget, (ii) model inverter-based
DER, and (iii) validate on a second feeder.

## References

[1] T. B. Nadeem, M. Siddiqui, M. Khalid, and M. Asif, "Distributed energy systems: A review of classification, technologies, applications, and policies," Energy Strategy Reviews, vol. 48, Art. no. 101096, Jul. 2023.
[2] Global Market Insights, "Distributed Energy Resources (DER) Market Size & Share," GMI Insights, 2026. [Online]. Available: https://www.gminsights.com/industry-analysis/distributed-energy-resources-der-market. [Accessed: Aug. 23, 2026].
[3] R. A. Walling, R. Saint, R. C. Dugan, J. Burke, and L. A. Kojovic, "Summary of distributed resources impact on power delivery systems," IEEE Trans. Power Del., vol. 23, no. 3, pp. 1636-1644, Jul. 2008.
[4] M. Rylander, J. Smith, and W. Sunderman, "Streamlined method for determining distribution system hosting capacity," IEEE Trans. Ind. Appl., vol. 52, no. 1, pp. 105-111, Jan./Feb. 2016.
[5] T. E. McDermott et al., "Protection of distribution circuits with high penetration of photovoltaic generation," Pacific Northwest National Laboratory, Richland, WA, USA, Tech. Rep. PNNL-32230, Oct. 2021.
[6] Electric Power Research Institute, "Short-circuit phasor models of inverter-based resources for fault studies: Model validation case studies," EPRI, Palo Alto, CA, Tech. Rep. 3002013634.
[7] Caterpillar, "Generator data sheet, arrangement 1586422 (3520, 1.6 MW / 2.0 MVA, 480 V, 60 Hz, SR4B frame 868)."
[8] IEEE Power System Relaying Committee, "IEEE Tutorial on the Protection of Synchronous Generators," 2nd ed., 2011.
[9] D. N., E. K. Varadharaj, M. R. M., and K. J., "Noise-resilient fault and power quality event detection, classification, and localization in renewable-integrated distribution networks using EMD-SVM," Electric Power Systems Research, vol. 255, Art. no. 112774, 2026.
[10] B. Li, K. Liao, J. Yang, and Z. He, "A data-driven fault detection scheme for DC distribution networks based on the adaptive boosting technique," Applied Energy, vol. 374, Art. no. 123949, 2024.
[11] M. Jimenez-Aparicio, J. Hernandez-Alvidrez, A. Y. Montoya, and M. J. Reno, "Micro random forest: A local, high-speed implementation of a machine-learning fault location method for distribution power systems," in 2023 IEEE Power & Energy Society General Meeting (PESGM), Orlando, FL, USA, 2023.
[12] J. Catucuamba and A. Aguila Tellez, "Design of a generic fault diagnosis model for electrical distribution networks using a support vector machine (SVM) algorithm," IEEE Access, vol. 13, pp. 160175-160192, 2025.
[13] V. N. Gohokar and M. K. Khedkar, "Faults locations in automated distribution system," Electric Power Systems Research, vol. 75, no. 1, pp. 51-55, 2005.
[14] F. C. L. Trindade, W. Freitas, and J. C. M. Vieira, "Fault location in distribution systems based on smart feeder meters," IEEE Trans. Power Del., vol. 29, no. 1, pp. 251-260, Feb. 2014.
[15] H. Mirshekali, R. Dashti, A. Keshavarz, and H. R. Shaker, "Machine learning-based fault location for smart distribution networks equipped with micro-PMU," Sensors, vol. 22, no. 3, Art. no. 945, 2022.
[16] A. A. Girgis, D. G. Hart, and W. L. Peterson, "A new fault location technique for two- and three-terminal lines," IEEE Trans. Power Del., vol. 7, no. 1, pp. 98-107, Jan. 1992.
