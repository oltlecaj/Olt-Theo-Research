# Fault Localization and Classification In Distribution Systems Using Machine Learning Methods

Olt Lecaj (Student Member IEEE), Theodore Lodge (Student Member IEEE)
School of Engineering, Manhattan University, Bronx, New York

*Saved 2026-09-08. Most recent draft. Audit against measured pipeline output in
`paper/DRAFT_AUDIT.md`.*

## Abstract

Distributed energy resource (DER) integration alters short-circuit current dynamics in
distribution networks, causing bidirectional flow, relay desensitization, and protection
miscoordination. While machine learning (ML) provides feeder-wide pattern recognition for
fault location, isolation, and service restoration (FLISR), classifier resilience under
combined instrument transformer noise, sparse sensing, and edge telemetry remains
unexplored. This paper evaluated a sparce, PMU-based ML pipeline for fault detection,
16-zone location, fault-type classification (SLG,DLG,LL,3), and distance estimation on the
1,255-code EPRI Ckt7 feeder (12.47kV) across 0 to 3 der penetration levels and various
smart meter drop out rates. To protect FLISR decision spem edge communication failures,
the feature matrix explicitly isolated PMU channels from customer smart meter telemetry
(SM_*). Under measurement noise compliant with IEEE C57.13, ANSI C12.20, and IEC-IEEE
60255-118-1, the Random Forest (RF) classifier achieves 78%, 85%, and 88% fault-zone
accuracy across 4, 6, and 7 PMU allocations, outperforming an optimized Support Vector
Machine (C=100, gamma=scale) baseline by 5-15 percentage points. Histogram Gradient
Boosting achieves a location mean absolute error (MAE) of 140-190 m. Conformal Prediction
guarantees a 90% coverage probability while reducing spatial uncertainty to 2.4 candidate
zones out of 19. Sweeping edge smart meter dropout from 10% to 80% confirms complete
structural dropout immunity (0% performance degradation) due to the PMU-only feature
architecture. Error analysis demonstrates that performance is limited and governed by
fault physics; reaching 92-95% accuracy on bolted faults versus 53-72% on high-impedance
grass faults, rather thn model capacity. These results validate PMU-only ML architecture
as robust, real-time decision-support layers for distribution grid restoration

Keywords—component, formatting, style, styling, insert (key words)

## I. Introduction

DER integration has grown rapidly due to the increase of power demand from data center
infrastructure and electrification. Traditional T&D methods are unable to meet the power
demands due to the capital-heavy costs and prolonged time consumption to build it.
Decarbonization, nearby power supply, lower costumer bills, and resilience to the grid are
all made possible through DERs [1]. Additionally, The global DER market is projected to
grow at a compound annual rate of 12.4% through 2035 [2]. This growth places generation
sources throughout the distribution network, in locations where protection schemes were
designed assuming no generation exists at all.

Present protection schemes are coordinated according to unidirectional power flow. During
a short circuit fault the power from the bstation will flow towards the fault where
interruption devices are expected to isolate this fault. DERs introduce bidirectional
current flow that can compromise the coordination of the interruption devices by
desensitizing or tripping relays, fuses, and circuit breakers [3]. The amount of DER a
feeder can accommodate at once without adverse effects, is known as hosting capacity [4].
The data in this research ranges from 0% to 91% DER penetration of feeder peak demand,
where localization and time overcurrent schemes becomes more challenging with increasing
penetration, where interruption devices can leave faults uncleared entirely [5]. A fix for
the fault localization and classification challenge is highly desirable by utilities, where
the restoration to service of power timeline will be shortened.

Previous research takes on inverter-based DERs which are low in magnitude of current,
approximately 1.0 to 1.2 p.u. of device specification [6]. The DER simulated in this
research is the Natural Gas Synchronous Generators. Unlike inverter-based DERs,
synchronous generators are limited only by their sub transient reactance. The Caterpillar
3520 modelled here has X"d = 0.156 p.u. [7], within the 0.15-0.25 p.u. range typical of
salient-pole synchronous machines [8]. This yields approximately 3.7 times rated (346 A) at
the point of connection to the feeder, which is three times the contribution of an
equivalent rated inverter. A high current signature will make time coordination of
interruption devices difficult, where devices will trip unexpectedly.

Literature reports accuracy over 95%, obtained under fixed load, noise-free measurement,
and full observability. Under such conditions, localization and classification becomes
nearly deterministic, and a high accuracy reflects the tractability of the problem rather
than the quality of the method. Under realistic conditions, measurement units would face
stochastic loads, electrical noise, minimal observability, sparse data, and discrepancies
in measurement unit accuraci This paper characterizes machine learning performance for
fault zone identification, type classification, and distance estimation under conditions
representative of a deployed feeder. Realism is imposed along six dimensions: stochastic
load variation through a two-layer customer model; instrument error compliant with IEEE
C57.13, IEC/IEEE 60255-118-1, and ANSI C12.20; sparse sensor deployment at 4, 6, and 8
PMUs rather than full observability; DER penetration from 0 to 91%; time-based protective
device operation using published TCC melting characteristics; and smart-meter telemetry
loss from 10% to 100%. The study is conducted on the EPRI Ckt7 feeder (12.47 kV, 867
customers) in OpenDSS across 2,000 simulated fault events per configuration.

The contributions are as follows. First, fault zone identification accuracy is quantified
across sparse PMU budgets, reaching 66.2%, 69.8%, and 71.3% for 4, 6, and 7 PMUs against a
9.0% majority baseline. Second, learned distance estimation is compared directly against
the classical two-ended impedance formulation, achieving 95.6 m, 82.4 m, and 71.4 m mean
absolute error versus 280 m for the analytic estimate, with the learned estimator improving
under DER penetration while the analytic estimate degrades. Third, the value of
smart-meter telemetry is measured as a function of sensor density and dropout rate. Fourth,
sensitivity to instrument transformer saturation is quantified, establishing that
systematic measurement bias is recoverable by the learned model but not by the closed-form
estimator. Because these results are obtained under degraded conditions, they are not
directly comparable to accuracies reported under idealized simulation; they are intended to
characterize achievable performance rather than to maximize a benchmark score.

The remainder of this paper is organized as follows. Section II reviews prior work in fault
localization and classification. Section III presents the methodology, covering the feeder
model, measurement units, fault types, and standards applied. Section IV details the
machine learning methods. Section V presents the results and section VI concludes the
findings.

## II. Previous Research

Prior studies have explored various ap Conference: 2026 2nd International Conference on
Power Systems, Smart Grid, and Artificial Intelligence (PSGAI) approaches for fault
detection and classification in distribution systems. [9] proposes a machine-learning-based
method, specifically EMD-SVM/SVR based approach for fault detection, classification, and
localization in renewable-integrated distribution systems using single-end substation
measurements. [10] Proposes a fault detection scheme in dc distribution networks using a
machine learning method called adaptive boosting technique, while also addressing the
Distributed Generation problem. The paper also discusses the challenge of fault
identification in DC networks due to the properties of protective devices, but they do not
implement the adaptive boosting technique to AC networks. [11] proposes a traveling
wave-base fault location approach utilizing the IEEE 34 node system. They input current and
voltage measurements within Karrenbauer Transform and decompose it through the Discrete
Wavelet Transform to then feed into a Random Forest algorithm. It's important to note that
a traveling wave-based approach does not work within steady state systems and only in
dynamic systems. [12] Utilizes the IEEE 34-bus feeder, aiming to locate faults and classify
the fault types using the SVM algorithm. They extracted features such as per phase voltage
and current magnitudes, voltage phase angles, and fault impedances measured at multiple
nodes and extracted from time-domain simulations. Unlike [previous paper up top] they did
not use a wave-based approach but rather a data-driven approach, but they both utilized the
time domain simulation rather than the steady state one. The results showed that the most
significant features were phase angle variations between buses were best for zone
localization, and voltage magnitude imbalance a fault impedance were best for fault
identification. [13] V.N. Gohokar and M.K. Khedkar utilize CTs across the feeder to
determine fault location by comparing the magnitude of the current signal before and after
the fault in all of the sections. Additionally, they use a Discrete Fourier Transform which
is a powerful tool at decomposing harmonic signals to thus classify the fault type. This
too, like the many previous papers, is possible through time of domain simulations. [14]
Proposes a fault location method dependent through the monitoring of smart meters to record
voltage deviation before and after fault, and short circuit theory. The method proposes two
scenarios, with and without outage mapping, and shows that fault localization is possible
with no synchronized phasor measurements. Although Trindade et al. does not use a Machine
Learning approach, the contribution includes its insight into how to utilize smart meters.
[15] Discusses a Machine Learning based approach where frequency harmonics are extracted
out of PMUs. The IEEE 11 node test feeder is equipped with DGs, and micro-PMUs and its main
goal is to determine fault location through only using voltage data. Lastly, this paper
uses an SVM algorithm and achieved an accuracy of ~96%.

## III. Data Extraction Methodology

### A. Test Feeder, Load Model, and DER

The test feeder simulated in this study is the EPRI circuit 7 distribution system. Unlike
the common IEEE distribution systems, this feeder includes real world geometry and load
allocation. The costumer load demand can be described by equation (1).

    Load_i = base_i x L_1 x L_2,i                                    (1)

base_i is the base load demand customers draw, L_1 is the global multiplier, used to
describe the time of day and is randomly drawn between 0.2 <= L_1 <= 1.1 and L_2 is the per
costumer multiplier drawn independently and randomly between 0.2 <= L_1 <= 1.1.

The DER used in this study is a 1.6 MW natural gas generator. The generator was simulated
as a voltage source (Vsource) with an EMF = V_1 + I_1 x Z", where V_1 and I_1 are the pre
fault voltage and current at the terminal, behind an impedance of Z" = 0.0019 + j0.0180 ohm
is the sub-transient impedance. The natural gas generators were placed at the highest load
customers, and the EMF was recomputed per event from the pre-fault operating point. The
penetration was taken from the peak feeder demand, simulating 0, 1, 2 and 3 DERs in the
feeder.

### B. Test Feeder, Load Model, and DER   [DUPLICATE HEADING]

PMU locations were selected by greedy forward selection from a candidate set of 16
monitored line sections. Starting from the substation-adjacent location, sensors were added
one at a time, at each step choosing the location that maximized zone-identification
accuracy. The resulting deployments are nested, so the 4-, 6-, and 7-PMU cases represent
successive stages of a single incremental build-out rather than three independently
optimized designs.

Current Transformer Sizing was determined by I_peak/0.7, rounded up to standard ratios.
Phasor measurement units report voltage and current magnitudes and angles. Each comprises
current and voltage transformers on every phase together with a GPS time reference.
Instrument transformers are modelled to IEEE C57.13-2016 Class 0.3, and synchro phasors
reporting to IEC/IEEE 60255-118-1-2018.

- Total vector error (TVE): 0.3%
- Voltage transformer accuracy: +/-0.3%
- Current transformer accuracy: Equation (2)

    Error = 0.3% x (1 - log_10(p))                                   (2)

Where p = I_PMU / I_rated.

IEEE C57.13-2016 specifies Class 0.3 accuracy at two loading points — +/-0.3% at rated
current and +/-0.6% at 10% of rating. Equation (2) interpolates logarithmically between
them, since ratio error grows as measured current falls relative to the transformer's
rating. Values of p are clamped to 0.1; CT ratings are given in Figure 1. Measurement error
below 10% of rated current is held at the 10% value rather than extrapolated, which is
mildly optimistic at low loading; approximately 8% of readings fall in this range.

| PMU | Monitored Line | Peak current | CT ratio | I_rated | Deployment |
|---|---|---|---|---|---|
| PMU16 | 298366 | 298 A | 600:5 | 600 A | 4, 6, 7 |
| PMU13 | 157152 | 234 A | 400:5 | 400 A | 4, 6, 7 |
| PMU11 | 157168 | 223 A | 400:5 | 400 A | 6, 7 |
| PMU8 | 175060 | 56 A | 100:5 | 100 A | 4, 6, 7 |
| PMU5 | 175064 | 29 A | 50:5 | 50 A | 7 |
| PMU3 | 175087 | 23 A | 50:5 | 50 A | 4, 6, 7 |
| PMU17 | 262345 | 35 A | 50:5 | 50 A | 7 |

Figure 1. Chosen specification of CT's

Smart meters follow the ANSI C.12.20 accuracy class 0.5, a discrepancy of +/-0.5%. They are
placed at costumer loads, 867 of them aggregated into 49 protection zones because every
meter behind a fuse goes dark together. During a power outage, smart meters will report
"last gasp" signals in binary.

### C. Protection and Fault Scenarios

The feeder is protected with 20 fuses placed at laterals of the main trunk and 28 fuses o
the sub-laterals, sized at 2.5x lateral peak current and rounded up to standard EEI-NEMA
T-links. The lateral fuse is sized at 2x of the sub lateral fuse for realistic and optimal
coordination, where the sub-lateral fuse will blow first.

Time based over-current schemes are implemented where a fuse will blow when the TCC melt
time is shorter than the clearing time. The clearing time chosen was a constant 0.5 seconds.
IEEE 1547 standard for interconnection of DERs states that the DER must disconnect after
0.16 seconds, preventing DERs from blowing fuses downstream of the fault.

A total of 2000 fault scenarios were simulated, varying in impedance, commonality and type.

| Fault Type | SLG | DLG | LL | 3phi | Total |
|---|---|---|---|---|---|
| Wet grass | 144 ohm | 144 ohm | -- | -- | 575 |
| Dry grass | 288 ohm | 288 ohm | -- | -- | 575 |
| Bolted | 0.5 ohm | 0.5 ohm | -- | -- | 450 |
| Short | NA | 2 ohm | 2 ohm | 2 ohm | 400 |
| Total | 1400 | 200 | 300 | 100 | 2000 |

Figure 2. Fault Type and Resistance

### D. Zones, Features, and the Analytic Baseline

The circuit was divided among 16 equal-length zones ranging from 0.4km, where each PMU
served one zone. Each PMU recorded 31 features including phase magnitudes, sequence
components, before and during fault deltas in magnitudes and angles.

Setting the two equations equal allows you to solve for distance (5).

    d = [V_1 - V_2 + (I_2 . Z_L . L)] / [Z_L (I_1 + I_2)]            (5)

- V_1 and V_2 represent the line voltage
- (I_1 . Z_L . d) and [I_2 . Z_L . (L - d)] represent the voltage drop.
- d is the distance from PMU_A to the fault where the resultant is a complex number. The
  real part describes the distance while the imaginary part is motivated by the DG sources,
  the current drawn by tapped loads, and electrical noise

The distance resultant is a complex number, where the imaginary part measures how far the
apparent impedance departs from the line and is also retained as a feature.

An analytical two-ended impedance estimator was constructed as a feature [16]. The voltage
at fault from PMU_A can be described by equation (3) and PMU_B by equation (4). The voltage
at the fault will be the same from both PMU perspectives.

    V_f = V_1 - (I_1 . Z_L . d)                                      (3)
    V_f = V_2 - [I_2 . Z_L . (L - d)]                                (4)

Each PMU recorded 31 features including phase magnitudes, sequence components, before and
during fault deltas in magnitudes and angles.

## References

[1] T. B. Nadeem, M. Siddiqui, M. Khalid, and M. Asif, "Distributed energy systems: A review of classification, technologies, applications, and policies," Energy Strategy Reviews, vol. 48, Art. no. 101096, Jul. 2023.
[2] Global Market Insights, "Distributed Energy Resources (DER) Market Size & Share," GMI Insights, 2026. [Online]. Available: https://www.gminsights.com/industry-analysis/distributed-energy-resources-der-market. [Accessed: Aug. 23, 2026].
[3] R. A. Walling, R. Saint, R. C. Dugan, J. Burke, and L. A. Kojovic, "Summary of distributed resources impact on power delivery systems," IEEE Trans. Power Del., vol. 23, no. 3, pp. 1636-1644, Jul. 2008.
[4] M. Rylander, J. Smith, and W. Sunderman, "Streamlined method for determining distribution system hosting capacity," IEEE Trans. Ind. Appl., vol. 52, no. 1, pp. 105-111, Jan./Feb. 2016.
[5] T. E. McDermott et al., "Protection of distribution circuits with high penetration of photovoltaic generation," Pacific Northwest National Laboratory, Richland, WA, USA, Tech. Rep. PNNL-32230, Oct. 2021.
[6] Electric Power Research Institute, "Short-circuit phasor models of inverter-based resources for fault studies: Model validation case studies," EPRI, Palo Alto, CA, Tech. Rep. 3002013634.
[7] Caterpillar, "Generor data sheet, arrangement 1586422 (3520, 1.6 MW / 2.0 MVA, 480 V, 60 Hz, SR4B frame 868)."
[8] IEEE Power System Relaying Committee, "IEEE Tutorial on the Protection of Synchronous Generators," 2nd ed., 2011.
[9] D. N., E. K. Varadharaj, M. R. M., and K. J., "Noise-resilient fault and power quality event detection, classification, and localization in renewable-integrated distribution networks using EMD-SVM," Electric Power Systems Research, vol. 255, Art. no. 112774, 2026.
[10] B. Li, K. Liao, J. Yang, and Z. He, "A data-driven fault detection scheme for DC distribution networks based on the adaptive boosting technique," Applied Energy, vol. 374, Art. no. 123949, 2024.
[11] M. Jimenez-Aparicio, J. Hernandez-Alvidrez, A. Y. Montoya, and M. J. Reno, "Micro random forest: A local, high-speed implementation of a machine-learning fault location method for distribution power systems," in 2023 IEEE Power & Energy Society General Meeting (PESGM), Orlando, FL, USA, 2023.
[12] J. Catucuamba and A. Aguila Tellez, "sign of a generic fault diagnosis model for electrical distribution networks using a support vector machine (SVM) algorithm," IEEE Access, vol. 13, pp. 160175-160192, 2025.
[13] V. N. Gohokar and M. K. Khedkar, "Faults locations in automated distribution system," Electric Power Systems Research, vol. 75, no. 1, pp. 51-55, 2005.
[14] F. C. L. Trindade, W. Freitas, and J. C. M. Vieira, "Fault location in distribution systems based on smart feeder meters," IEEE Trans. Power Del., vol. 29, no. 1, pp. 251-260, Feb. 2014.
[15] H. Mirshekali, R. Dashti, A. Keshavarz, and H. R. Shaker, "Machine learning-based fault location for smart distribution networks equipped with micro-PMU," Sensors, vol. 22, no. 3, Art. no. 945, 2022.
[16] A. A. Girgis, D. G. Hart, and W. L. Peterson, "A new fault location technique for two- and three-terminal lines," IEEE Trans. Power Del., vol. 7, no. 1, pp. 98-107, Jan. 1992.
