# Figures

Regenerate all with `python ml_training/make_figures.py`. Each figure is written as
**PNG (300 dpi)** for drafts and **PDF (vector)** for the paper — use the PDF in LaTeX.

Colours are the Wong colourblind-safe palette throughout, and every figure carries its own
one-line caption at the foot so it stands alone if a reader skips the text.

## Core figures

| File | Shows | Source |
|---|---|---|
| `fig1_sensor_budget` | Zone accuracy vs μPMU budget, RF vs SVM, with the 9.05 % majority baseline. Line is 3 DG; band spans 0–3 DG. **Anchor figure.** | `e1_results_b.csv` |
| `fig2_perzone_f1` | Per-zone F1 with sample counts inside each bar. Zone 4 (n=54, F1 0.891) against zone 14 (n=106, F1 0.394). | `e8_perzone_8pmu_3dg.csv` |
| `fig3_confusion` | Row-normalised confusion matrix at 8 μPMU, with ±2-zone bands marked. 80.6 % of errors fall inside them. | `e8_confusion_8pmu_3dg.csv` |
| `fig4_distance_decomposition` | Two panels: absolute MAE / median / p90 with the fixed 199.7 m lateral-run reference, and the same three metrics expressed relatively against a shrinking target. | `e1_results_b.csv` |
| `fig5_conformal_setsize` | Conformal set size at 90 % coverage, RF vs SVM, against the fixed top-3 shortlist. Achieved coverage annotated. | `e6_conformal.csv`, `e10_conformal_ext.csv` |
| `fig6_slg_impedance` | SLG zone accuracy split by fault impedance (0.5 / 144 / 288 Ω), fault type held constant. 0.44 spread from impedance alone. | `e1_conditional_b.csv` |

## Supporting figures

| File | Shows | Source |
|---|---|---|
| `fig7_der_trend` | Zone accuracy vs DER penetration, one line per budget, ±2 seed std over 10 seeds. Trend is real at 6 of 6. | `e9_multiseed_der.csv` |
| `fig8_feature_ablation` | 31-feature minus 12-feature gap across budgets, against the significance threshold. Helps at 1 μPMU, hurts at 6–8. | `e1_results_b.csv`, `e1_results_c.csv` |
| `fig9_reporting_tiers` | Top-1 vs top-3 vs conformal coverage, plus how many zones each returns. Explains why top-1 at ~70 % is not the number to lead with. | `e1_results_b.csv`, `e6_conformal.csv` |

## Poster subset

Three figures, chosen to read fast without captions:

1. **`fig1_sensor_budget`** — the headline claim.
2. **`fig6_slg_impedance`** — where the method works and where it doesn't.
3. **`fig2_perzone_f1`** — the strongest single piece of evidence; a small-n bar scoring
   high beside a large-n bar scoring low lands without explanation.

If a fourth slot exists, use **`fig9_reporting_tiers`** — it pre-empts the *"only 70 %?"*
question that the anchor figure invites.
