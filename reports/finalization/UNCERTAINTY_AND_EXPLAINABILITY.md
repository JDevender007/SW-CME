# Phase 11 — Uncertainty & Explainability Audit (2026-12-09)

Artefact-based audit (exp_06) plus stage-52 modality ablation as branch-contribution
evidence. No model was retrained; SHAP/permutation numbers are the committed ones.

## Conformal prediction (split-conformal, validation-calibrated)
Window = ±q around the point forecast; levels 50/80/90 % in `conformal.csv` (80 rows),
plus a rolling variant. Test coverage at nominal 90 %:

- Range across the 20 cells: **0.791 – 0.894** (nominal 0.90)
- **12 of 20 cells flagged `under_covered=True`** in the artefact itself
- Worst: Vsw cells (0.851 @ +1 h … 0.886 @ +24 h); best: Np +1/+3 h (0.893/0.892)
- Rolling conformal does not cure it (second-half coverage 0.84–0.90)

**Classification: WARNING.** Intervals under-cover on the test regime (cycle-25 rise
vs cycle-24 decline calibration) and must not be described as reliable 90 % intervals
on future data — the report (§2.4) states this plainly. Widths scale with horizon/param
as expected (Vsw q: 15.6 km/s @1h → 91.7 @24h).

## Probability calibration (occurrence)
Validation-fitted calibrator vs raw probabilities, test ECE:

| Label/window | Raw ECE (logistic) | Calibrated ECE |
|---|---:|---:|
| halo 6h/12h/24h | 0.008 / 0.011 / 0.014 | 0.108 / 0.194 / 0.312 |
| any 6h/12h/24h | 0.099 / 0.074 / 0.034 | 0.276 / 0.256 / 0.137 |

The calibrator **hurts everywhere on test** (it maps onto minimum-phase validation base
rates). Honest conclusion already in the report: use raw logistic probabilities
uncorrected; the training-OOF calibrator partially separates regime shift from error.
Status: **WARNING** (method evaluated; negative result preserved).

## Quantile regression / ensemble uncertainty
Not implemented as committed arms (no quantile-loss models in the stage-14 pool).
Ensemble spread exists implicitly across the candidate pool (stage-14 candidates,
stage-32 deep seeds) but was never calibrated as an uncertainty method → **NOT TESTED**
as an uncertainty estimator. This is a documented absence, not a silent gap.

## Explainability
- **SHAP (computed, committed):** `exp_06_uncertainty/shap_vsw_1h.csv` for the Vsw +1 h
  selected model — top mean-|SHAP|: current Vsw (1.64), σ|B| (1.26), Vsw lag-1h (1.25),
  plasma beta (0.83), proton temperature (0.81). Tree feature importance agrees in kind
  (fig11). Permutation importance: not separately committed → NOT TESTED as its own artefact.
- **Deep models:** Integrated Gradients / Grad-CAM NOT TESTED (no committed attributions);
  transformer attention weights were not persisted as explanation artefacts.
- **Multimodal branch contribution (stage 52):** modality ablation is the branch-importance
  evidence — image-only arms trail OMNI by ~1.1 MAE units, adding images to OMNI hurts
  20/20, CME features are ~neutral (3 tiny LightGBM helps vs 10–11 hurts). No branch
  contribution is positive at usable magnitude.
- Interpretation guardrail (stated in report): feature importance is associational
  (persistence/lag dominance), not causal evidence about solar physics drivers.

## Verdict
Uncertainty methods are implemented and honestly evaluated; calibration and conformal
coverage limitations are real, measured, and disclosed (**WARNING**, not PASS).
Explainability exists for trees (SHAP) and, by ablation, for modalities; deep-model
attribution remains **NOT TESTED**.
