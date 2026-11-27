# Model Evaluation — v2

This document describes how every v2 number is produced and what it is allowed to mean.
All values live in artefacts under `results/exp_*/` and are summarised in
`docs/CLAIM_LEDGER.md` Part D and `reports/RESEARCH_REPORT.md`.

## 1. Metrics

| Quantity | Definition | Where |
|---|---|---|
| MAE, RMSE, R², bias | computed per split on the released prediction parquets | `results/exp_03_trees/` |
| 95 % CI on test MAE | paired moving-block bootstrap (block = 24 h) on the test period | `results/exp_03_trees/selected_models.csv` |
| Skill vs persistence | `1 − MAE_model / MAE_persistence` on the same test rows | `selected_models.csv` |
| Skill vs best non-learned baseline | same formula against the better of persistence / recurrence / climatology | `selected_models.csv` |

R² is used as the "accuracy" proxy for regression because the 98 % instruction is read as
98 % of test-period variance. Accuracy is never used for the classification tasks.

## 2. Baselines

* **Persistence** — `ŷ(t+h) = y(t)`. The physically meaningful reference for L1 state.
* **27-day recurrence** — `ŷ(t+h) = y(t+h−27 d)`. Included because rotation-based arguments are
  common in the literature; it is *worse* than persistence at every horizon here, and that
  negative result is reported rather than dropped.
* **Monthly–diurnal climatology** — `ŷ(t+h) = f(month, hour)`. Strongest at long horizons.
* **Ridge and SVR** — linear / kernel references fitted on the same 64 features.

A learned model is only reported as useful if it beats the **best** non-learned baseline at
that task, not merely persistence.

## 3. Selection protocol

* Model family, target form (level vs residual) and hyperparameters are chosen on the
  **validation** block only (2017–2019).
* The test block (2020-01-01 → 2026-01-10) is evaluated once per finalised model.
* No test row is used to choose a model, a threshold, a calibrator, or an interval width.
* Two target forms are always fitted: `y(t+h)` and `y(t+h) − y(t)`. The residual form is the
  better one nearly everywhere because it starts from persistence instead of re-learning it
  (DEC-021).

## 4. Leakage controls

* Chronological splits declared in `configs/splits.yaml`.
* `max(horizon)` rows purged at every split boundary, so no target window crosses a boundary
  (DEC-004).
* Warnings are raised if any feature is a forward-looking quantity.
* 12 automated checks pass (`results/exp_01_dataset/leakage_checks_stage12.json`):
  monotone timestamps, no centred windows, target strictly in the future of every feature,
  no target column in the feature list, split disjointness, embargo honoured, and so on.
* Geomagnetic indices (Kp, Dst, Ap, Ae) are excluded from the default feature set because they
  are measured responses to the solar wind, not drivers (DEC-005). They are allowed only in the
  documented ablation, which shows they change relative MAE by ≤ 1.4 %.

## 5. Classification: CME occurrence

Imbalanced, so accuracy and PR-AUC alone are not enough.

* Reported: PR-AUC against the climatological base rate, ROC-AUC, Brier score,
  precision/recall/F1 at a threshold chosen on validation by maximum F1, and the reliability
  curve.
* Two labels: **halo** (primary, Earth-directed candidates, base rate 0.12–0.36) and **any**
  (diagnostic, base rate 0.63–0.95, base-rate dominated).
* Calibration is measured with expected calibration error (ECE) under two calibrators, neither
  of which sees a test label: a validation-fit isotonic map and a training-period out-of-fold
  isotonic map (DEC-026).
* Interpretation limit: the measured ROC-AUC of 0.54–0.56 (chance 0.5) shows that L1 state
  does not contain launch information. The task is causally ill-posed from in-situ data and is
  published as a negative result (DEC-022).

## 6. CME parameters

Speed, width and position angle are regressed from the pre-event L1 state and the previous
day's AIA disc summary. The result is an **attribution baseline**, not an operational nowcast:
the coronagraph that actually measures these quantities is not held (`[NOT-AVAILABLE]`).
Negative test R² is reported as measured (DEC-017).

## 7. Uncertainty

* **Split conformal**, 90 % and 80 % levels, quantile from validation residuals.
* **Rolling recalibration** — quantile from the first half of the test period, coverage on the
  second half. This separates slow drift from a wrong method without using future data.
* Coverage is reported as measured. It is below nominal for all 20 regression tasks because
  the residual scale changes across the solar-cycle boundary; the intervals are not widened
  post hoc (DEC-024).
* Intervals are finite-sample statements, not physical bounds or guarantees.

## 8. Multimodal gate (AIA)

Three arms on identical rows: OMNI-only, OMNI + absolute AIA statistics, OMNI + cycle-removed
AIA statistics (`x − trailing 27-image median`, shifted by one image).

* AIA is aligned with the propagation delay `τ = 1 AU / v` using a backward as-of join, so only
  the latest image at or before `t − τ` is used.
* Significance is a paired moving-block bootstrap of the MAE difference.
* The headline is re-tested over three LightGBM seeds before it is reported (DEC-025).
* Decision rule: keep daily cadence if AIA significantly improves ≥ 2 of 4 horizons; reject if
  it significantly degrades ≥ 2 of 4; otherwise no significant gain (DEC-023).

## 9. CME transit time

The only causally well-posed CME timing task: the CME has already been observed, so the
question is how long it takes to reach Earth.

* Labels: `transit_hours` on the Richardson–Cane matches. **Primary** = documented
  `catalog_association` (79 train / 9 validation / 89 test); the geometric
  `nearest_in_window` matches are a sensitivity set only (DEC-008).
* Because 9 validation events cannot support a model choice, the four forms are fixed a
  priori and all four are reported on test: climatological median, constant-speed physics
  (`τ = 1 AU / v`), ridge and LightGBM (DEC-027).
* Leakage exclusion: `v_icme`, `v_max`, `b_max_nt`, `dst_min` and `quality` are measured at
  or after the ICME passage and never enter the feature matrix.
* Reported: MAE with a 1000-sample bootstrap CI, R², bias, and the fraction of events
  predicted within ±6/12/24 h. Skill is stated against **both** constant-speed physics and
  the train-median climatology, because "beating physics" alone flatters the model.

## 10. CME-aware solar wind

Adds five causal in-transit CME features to the 64 L1 features: number of CMEs in transit,
number of halo CMEs in transit, and the time, speed and width of the next halo CME.

* A CME becomes visible after a fixed 6 h reporting lag; its arrival is the stage-22
  prediction, so neither the eventual arrival nor any post-eruption measurement is used.
* The comparison is paired on identical rows: OMNI-only vs OMNI+CME, same LightGBM family,
  same residual target, seeds 42/7/2024 for Vsw and seed 42 for Np, |B| and Bz.
* Significance is a paired moving-block bootstrap of the MAE difference, 24 h blocks.
* ΔMAE is defined as `MAE(+CME) − MAE(OMNI)`, so **positive means the CME features hurt**.
  That sign convention is stated wherever the number appears.

## 11. Seed robustness and regime analysis

* The 20 validation-selected models are re-fitted at seeds 7 and 2024 with the selected
  family, target form and hyperparameters held fixed; the seed-42 predictions are read from
  the released artefacts rather than refitted (DEC-028). Reported: MAE per seed, spread,
  and whether the sign of skill is stable.
* Forecast skill is also split by the **observed** target speed (quiet < 400, disturbed
  400–600, storm ≥ 600 km/s). The regime is an evaluation-only partition; it never enters a
  model. This exists because an aggregate MAE hides the fact that the model loses to
  persistence in quiet conditions.

## 11b. Feature-family attribution

* `results/exp_15_feature_ablation/` — leave-one-family-out ablation for Vsw at +1/+3/+6/
  +12/+24 h with one fixed learner (LightGBM, residual target) and seeds 42/7/2024
  (DEC-035). The four default families are `instantaneous`, `lag`, `rolling` and
  `calendar`; geomagnetic indices are not part of the default set, so they are not arms.
* The statistic is paired `dMAE = MAE(without family) − MAE(all)`; positive means the
  removed block was carrying skill. A family is called *used* only when the 95 %
  moving-block bootstrap interval excludes zero at all three seeds and the sign is stable.
  Both splits are scored and reported: test is the quoted number, validation is what any
  feature-set change would have to be decided on.
* This is attribution *relative to a fixed learner*, not an explanation of the selected
  model's internals, and the families overlap in information, so a small `instantaneous`
  dMAE would mean "the lag/rolling block already encodes it", not "the measurement is
  useless". Calendar features are harmful on test at the long horizons but do not clear
  the validation gate, so no calendar-free feature set is adopted.

## 11c. Model-choice sensitivity

* `results/exp_16_selection_sensitivity/` — re-ranks the six stage-14 candidates by
  validation MAE **on the rows all six cover**, takes the strongest alternative, and
  compares the two on the test split with a paired moving-block bootstrap (DEC-036).
* A task is *decisive* only if the 95 % CI of `dMAE = MAE(runner-up) − MAE(selected)`
  excludes zero. Measured: **10 of 20** tasks decisive, mean `|dMAE|` 0.029, largest
  effect 1.87 % of the selected model's MAE, selected model test-best on shared rows in
  10 of 20 and better than its runner-up by point estimate in 13 of 20.
* Against the margin each model already holds over persistence the worst case is
  **0.170× the margin**, so **0 of 20** tasks could have flipped from "beats persistence"
  to "loses to persistence"; the runner-up also beats persistence in all 20.
* This never re-selects anything — it is a caveat attached to DEC-006. Recomputing the
  validation ranking on shared rows changes the winner in 1 of 20 tasks (Vsw +24 h), where
  the stage-14 choice is still test-best; that is recorded as COR-05 rather than corrected
  by re-running stage 14 and churning every downstream artefact for a nil impact.

## 12. Artefact provenance

* `data/manifests/dataset_manifest_core.json` — row counts, split boundaries and hashes of
  the model input tables. Paths are project-relative (DEC-033).
* `data/manifests/omni_quality_report.json` — per-column missingness and physical-range
  flags (extreme values are flagged, never deleted).
* `data/manifests/model_manifest.json` — sha256, size and mtime of every model and released
  prediction file (DEC-030), because binaries are excluded from version control.
* `results/exp_14_claim_verification/claim_verification.json` — the stage-27 rebuild/diff of
  the claim ledger: rows checked, matched, drifted, missing (DEC-034).

Figure paths in `results/exp_09_figures/figure_index.json` are project-relative too, so the
release can be moved to another drive or machine without rewriting any provenance record.

## 13. What is deliberately not claimed

* No single aggregate score across tasks. Every task is reported separately, because a mean
  would hide the tasks where skill is zero or negative.
* No claim that AIA fusion helps in general — only at the cadences and horizons measured.
* No claim of operational readiness, and no comparison with operational CME arrival forecasts.
* No claim that an interval is a guarantee.
* No claim that knowing a CME is in transit improves the forecast — that arm was tested and
  it did not.

## 14. Legacy-metric invalidation

The legacy metrics files (e.g. `random_forest_1h_metrics.json`, written 2026-10-30 00:43)
**pre-date** the feature CSVs they claim to evaluate (2026-10-30 23:22) and the model binaries
(23:39). Independent retraining on the current CSVs — including with the legacy authors' exact
RF hyperparameters — yields test MAE ≈ 8.50 km/s ≈ persistence (8.48 km/s on the v1 row set).
The legacy headline (MAE 3.98, R² 0.994) is therefore irreproducible and superseded.

The v1 persistence MAE (8.483 km/s) and the v2 value (8.617 km/s) come from different row
populations and must never be quoted in the same comparison (DEC-019).
