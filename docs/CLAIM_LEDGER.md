# CLAIM LEDGER

Every scientific claim in any report, figure caption or paper draft must have a row here.
A claim without a row must not appear in the paper (§0.3).

**Evidence labels:** `[VERIFIED-CODE]` `[VERIFIED-DATA]` `[VERIFIED-MODEL]` `[VERIFIED-RESULT]` `[LITERATURE]` `[INFERRED]` `[ASSUMED]` `[NOT-AVAILABLE]`

**Status values:** `AUDITED` (re-verified in Phase 1) · `PENDING` (experiment not run) · `SUPERSEDED` · `REJECTED`

---

## Part A — claims inherited from the pre-v2 pipeline, re-verified in Phase 1

| ID | Claim | Evidence file | Metric and value | Test period | Label | Status |
|---|---|---|---|---|---|---|
| C-001 | LightGBM forecasts Vsw at +1 h with MAE 8.397 km/s | `results/predictions/lightgbm_1h_test.parquet`, `results/metrics/lightgbm_1h_metrics.json` | MAE 8.397196, R² 0.98003, n=47,747 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | AUDITED |
| C-002 | LightGBM +3 h MAE | same family | 14.758250 km/s, R² 0.9436 | as above | `[VERIFIED-RESULT]` | AUDITED |
| C-003 | LightGBM +6 h MAE | same family | 21.236132 km/s, R² 0.8882 | as above | `[VERIFIED-RESULT]` | AUDITED |
| C-004 | Persistence +1 h baseline | `results/metrics/persistence_1h_metrics.json` | MAE 8.483423, R² 0.98124 | as above | `[VERIFIED-RESULT]` | AUDITED |
| C-005 | Best tree model beats persistence at +1 h | C-001 vs C-004 | 100×(8.483−8.397)/8.483 = **+1.0 %** | as above | `[VERIFIED-RESULT]` | AUDITED |
| C-006 | AIA-only features (193+211) cannot predict Vsw | `B_random_forest_1h_metrics.json` | MAE 77.367, **R² −0.133** | as above | `[VERIFIED-RESULT]` | AUDITED |
| C-007 | Fusing AIA statistics does not beat OMNI-only | `dataset_comparison.json`, common rows | 1 h: A 8.483 vs C 9.014; 6 h: A 21.524 vs C 25.228 | n=46,339 common | `[VERIFIED-RESULT]` | AUDITED |
| C-008 | Dataset B and Dataset C parquet files are byte-identical | SHA-256 of `dataset_{B,C}_{train,val,test}.parquet` | 3/3 identical | — | `[VERIFIED-DATA]` | AUDITED |
| C-009 | Dataset C contains no CME columns | `data/processed/dataset_C_feature_cols.json` | 0 of 106 columns match CME/event/arrival | — | `[VERIFIED-DATA]` | AUDITED |
| C-010 | CME transit time is predictable but weakly, with a small test set | `cme_summary.json` | RF MAE 24.98 h, R² 0.172, **n=21** | 2015-08 → 2017-08 | `[VERIFIED-RESULT]` | AUDITED |
| C-011 | Conformal intervals are slightly under-covered | `uncertainty_conformal.json` | nominal 0.90 → observed 0.853–0.894 | as above | `[VERIFIED-RESULT]` | AUDITED |
| C-012 | The verification harness reproduces all saved metrics | `results/logs/all_verification.json` | 121 checks, 0 failed | — | `[VERIFIED-RESULT]` | AUDITED |

## Part B — claims that are NOT allowed yet

| ID | Would-be claim | Why blocked | Status |
|---|---|---|---|
| X-001 | "CME information improves solar-wind forecasting" | **Tested in `results/exp_11_cme_aware/`**: the five in-transit CME features make the test MAE worse at every Vsw horizon and significantly worse at +12 h and +24 h (Part D rows citing that file). | TESTED — REJECTED |
| X-002 | "Multimodal AIA fusion improves +6 h MAE" | A/B/C naming is misleading; B≡C (C-008) | REJECTED |
| X-003 | "The model reaches 98 % accuracy on all targets" | Physically unattainable for Np/|B|/Bz/CME without leakage (DEC-010) | REJECTED |
| X-004 | "CME arrival prediction is operationally useful" | **Tested in `results/exp_10_cme_arrival/`**: n=89 test events with CIs, but only 56 % of transits land within ±12 h and the learned model does not beat the train-median climatology (13.47 h vs 13.74 h). Not operationally useful at that skill level. | TESTED — REJECTED |
| X-005 | "Feature importance shows Bz drives the forecast" | **Importance now exists** (`results/exp_06_uncertainty/feature_importance_*`), but importance is association inside a fitted model, not a causal statement. Only the descriptive ranking may be quoted (Part D rows citing that file). | TESTED — CAUSAL READING REJECTED |

## Part C — dispositions of the blocked claims

| ID | Question asked | Experiment | Answer | Evidence file |
|---|---|---|---|---|
| X-001 | Do in-transit CME features improve a 6–24 h L1 forecast? | Stage 23, paired moving-block bootstrap, 3 seeds for Vsw | **No.** ΔMAE = MAE(+CME) − MAE(OMNI) is positive (worse) in every Vsw cell: mean +0.084/+0.245/+0.505 km/s at +6/+12/+24 h, significant in 1/3, 3/3 and 2/3 seeds respectively. | `results/exp_11_cme_aware/cme_aware.json` |
| X-004 | Is CME transit time predictable enough to be useful? | Stage 22, four a-priori models, primary = documented associations | **Weakly.** LightGBM 13.47 h [11.37, 15.72] vs constant-speed physics 29.01 h, but the train-median climatology already gives 13.74 h, so the learned model adds almost nothing over a constant. | `results/exp_10_cme_arrival/arrival.json` |
| X-005 | Is the reported feature ranking causal? | Stage 17 gain/SHAP importance | **No causal reading.** The ranking is descriptive of the fitted model only. | `results/exp_06_uncertainty/` |

## Part D — v2 results (auto-generated by stage 21)

Every row below is traceable to a file in `results/`. Rows are regenerated from those files by `scripts/21_reports_v2.py`, so the ledger cannot drift from the artefacts. Nothing in this table may be quoted in a paper or presentation unless it appears here.

| ID | Claim | Evidence file | Metric and value | Test period | Label | Status |
|---|---|---|---|---|---|---|
| C-100 | Vsw 1h selected model lightgbm_res | `results/exp_03_trees/selected_models.csv` | MAE 8.401, 95% CI [8.230, 8.566], skill +2.5%, n=52,018 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-101 | Vsw 3h selected model lightgbm_res | `results/exp_03_trees/selected_models.csv` | MAE 14.892, 95% CI [14.601, 15.213], skill +4.1%, n=51,910 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-102 | Vsw 6h selected model lightgbm_res | `results/exp_03_trees/selected_models.csv` | MAE 21.473, 95% CI [20.997, 21.994], skill +6.0%, n=51,793 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-103 | Vsw 12h selected model lightgbm_res | `results/exp_03_trees/selected_models.csv` | MAE 31.613, 95% CI [30.828, 32.331], skill +8.8%, n=51,624 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-104 | Vsw 24h selected model random_forest_res | `results/exp_03_trees/selected_models.csv` | MAE 46.727, 95% CI [45.530, 47.954], skill +10.6%, n=51,477 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-105 | Np 1h selected model lightgbm_res | `results/exp_03_trees/selected_models.csv` | MAE 0.860, 95% CI [0.823, 0.897], skill +2.4%, n=51,984 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-106 | Np 3h selected model lightgbm_res | `results/exp_03_trees/selected_models.csv` | MAE 1.554, 95% CI [1.489, 1.621], skill +7.3%, n=51,871 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-107 | Np 6h selected model lightgbm_res | `results/exp_03_trees/selected_models.csv` | MAE 2.015, 95% CI [1.941, 2.101], skill +13.3%, n=51,748 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-108 | Np 12h selected model lightgbm | `results/exp_03_trees/selected_models.csv` | MAE 2.449, 95% CI [2.364, 2.532], skill +19.4%, n=52,104 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-109 | Np 24h selected model lightgbm_res | `results/exp_03_trees/selected_models.csv` | MAE 2.721, 95% CI [2.626, 2.820], skill +28.2%, n=51,423 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-110 | \|B\| 1h selected model xgboost_res | `results/exp_03_trees/selected_models.csv` | MAE 0.480, 95% CI [0.466, 0.493], skill +3.8%, n=52,464 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-111 | \|B\| 3h selected model lightgbm_res | `results/exp_03_trees/selected_models.csv` | MAE 0.884, 95% CI [0.857, 0.913], skill +5.6%, n=52,404 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-112 | \|B\| 6h selected model xgboost_res | `results/exp_03_trees/selected_models.csv` | MAE 1.226, 95% CI [1.183, 1.267], skill +7.2%, n=52,329 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-113 | \|B\| 12h selected model xgboost_res | `results/exp_03_trees/selected_models.csv` | MAE 1.644, 95% CI [1.587, 1.703], skill +9.9%, n=52,233 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-114 | \|B\| 24h selected model xgboost_res | `results/exp_03_trees/selected_models.csv` | MAE 2.018, 95% CI [1.942, 2.091], skill +16.6%, n=52,145 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-115 | Bz 1h selected model random_forest_res | `results/exp_03_trees/selected_models.csv` | MAE 1.456, 95% CI [1.425, 1.486], skill +4.4%, n=52,464 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-116 | Bz 3h selected model lightgbm_res | `results/exp_03_trees/selected_models.csv` | MAE 1.981, 95% CI [1.937, 2.028], skill +13.2%, n=52,404 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-117 | Bz 6h selected model random_forest | `results/exp_03_trees/selected_models.csv` | MAE 2.145, 95% CI [2.087, 2.198], skill +19.7%, n=52,497 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-118 | Bz 12h selected model random_forest | `results/exp_03_trees/selected_models.csv` | MAE 2.241, 95% CI [2.181, 2.300], skill +25.1%, n=52,491 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-119 | Bz 24h selected model random_forest_res | `results/exp_03_trees/selected_models.csv` | MAE 2.271, 95% CI [2.205, 2.334], skill +27.6%, n=52,145 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-120 | Learned trees beat persistence at every horizon of every parameter | `results/exp_03_trees/selected_models.csv` | skill > 0 for 20 of 20 tasks (minimum +2.4 %) | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-121 | 27-day recurrence is a worse baseline than persistence for L1 speed | `results/exp_02_baselines/baselines_test.csv` | recurrence MAE exceeds persistence at all 5 horizons | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-122 | CME occurrence (halo) 6h lightgbm | `results/exp_04_cme_occurrence/occurrence.json` | PR-AUC 0.1314, 95% CI [0.1206, 0.1435], Brier 0.1057, ROC-AUC 0.5365, base rate 0.1175 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-123 | CME occurrence (halo) 6h logistic | `results/exp_04_cme_occurrence/occurrence.json` | PR-AUC 0.1361, 95% CI [0.1258, 0.1475], Brier 0.1036, ROC-AUC 0.5378, base rate 0.1175 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-124 | CME occurrence (halo) 12h lightgbm | `results/exp_04_cme_occurrence/occurrence.json` | PR-AUC 0.2451, 95% CI [0.2249, 0.2646], Brier 0.1729, ROC-AUC 0.5435, base rate 0.2145 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-125 | CME occurrence (halo) 12h logistic | `results/exp_04_cme_occurrence/occurrence.json` | PR-AUC 0.2532, 95% CI [0.2368, 0.2724], Brier 0.1678, ROC-AUC 0.5442, base rate 0.2145 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-126 | CME occurrence (halo) 24h lightgbm | `results/exp_04_cme_occurrence/occurrence.json` | PR-AUC 0.3997, 95% CI [0.3782, 0.4245], Brier 0.2383, ROC-AUC 0.5543, base rate 0.3602 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-127 | CME occurrence (halo) 24h logistic | `results/exp_04_cme_occurrence/occurrence.json` | PR-AUC 0.4219, 95% CI [0.3992, 0.4502], Brier 0.2280, ROC-AUC 0.5601, base rate 0.3602 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-128 | CME occurrence (any) 6h lightgbm | `results/exp_04_cme_occurrence/occurrence.json` | PR-AUC 0.6596, 95% CI [0.6454, 0.6735], Brier 0.2442, ROC-AUC 0.5523, base rate 0.6290 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-129 | CME occurrence (any) 6h logistic | `results/exp_04_cme_occurrence/occurrence.json` | PR-AUC 0.6853, 95% CI [0.6717, 0.6981], Brier 0.2403, ROC-AUC 0.5742, base rate 0.6290 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-130 | CME occurrence (any) 12h lightgbm | `results/exp_04_cme_occurrence/occurrence.json` | PR-AUC 0.8658, 95% CI [0.8538, 0.8761], Brier 0.1463, ROC-AUC 0.5876, base rate 0.8318 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-131 | CME occurrence (any) 12h logistic | `results/exp_04_cme_occurrence/occurrence.json` | PR-AUC 0.8820, 95% CI [0.8703, 0.8914], Brier 0.1430, ROC-AUC 0.6254, base rate 0.8318 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-132 | CME occurrence (any) 24h lightgbm | `results/exp_04_cme_occurrence/occurrence.json` | PR-AUC 0.9632, 95% CI [0.9555, 0.9698], Brier 0.0535, ROC-AUC 0.6226, base rate 0.9468 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-133 | CME occurrence (any) 24h logistic | `results/exp_04_cme_occurrence/occurrence.json` | PR-AUC 0.9750, 95% CI [0.9698, 0.9798], Brier 0.0506, ROC-AUC 0.7061, base rate 0.9468 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-134 | CME occurrence is not forecastable from L1 state at this lead time | `results/exp_04_cme_occurrence/occurrence.json` | halo-label ROC-AUC 0.536–0.560 for 6/12/24 h (chance = 0.5) | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-135 | CME parameter y_speed, pre-event L1 state | `results/exp_05_cme_parameters/cme_parameters.json` | ridge test MAE 163.9855, R² -0.0488, n=9,747 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-136 | CME parameter y_width, pre-event L1 state | `results/exp_05_cme_parameters/cme_parameters.json` | median test MAE 33.5016, R² -0.2457, n=9,747 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-137 | CME parameter y_pa_sin, pre-event L1 state | `results/exp_05_cme_parameters/cme_parameters.json` | ridge test MAE 0.7677, R² -0.0252, n=9,747 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-138 | CME parameter y_pa_cos, pre-event L1 state | `results/exp_05_cme_parameters/cme_parameters.json` | median test MAE 0.4952, R² -0.0288, n=9,747 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-139 | 90 % split-conformal coverage for Vsw | `results/exp_06_uncertainty/conformal.csv` | coverage 0.851–0.886 against nominal 0.90 (all under-covered) | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-140 | 90 % split-conformal coverage for Np | `results/exp_06_uncertainty/conformal.csv` | coverage 0.884–0.893 against nominal 0.90 (all under-covered) | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-141 | 90 % split-conformal coverage for \|B\| | `results/exp_06_uncertainty/conformal.csv` | coverage 0.864–0.894 against nominal 0.90 (all under-covered) | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-142 | 90 % split-conformal coverage for Bz | `results/exp_06_uncertainty/conformal.csv` | coverage 0.791–0.834 against nominal 0.90 (all under-covered) | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-143 | Validation-fitted probability calibration does not transfer; training out-of-fold calibration does | `results/exp_06_uncertainty/calibration_occurrence.csv` | raw ECE 0.008–0.103, val-fit 0.108–0.320, oof-fit 0.020–0.136 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-144 | Cycle-removed daily AIA at 24h for Vsw | `results/exp_07_aia_gate/aia_gate.json` | ΔMAE +1.577 (95% CI [+0.877, +2.333]), significant=True, n=52,119 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-145 | Cycle-removed daily AIA at 48h for Vsw | `results/exp_07_aia_gate/aia_gate.json` | ΔMAE -0.616 (95% CI [-1.658, +0.452]), significant=False, n=52,095 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-146 | Cycle-removed daily AIA at 72h for Vsw | `results/exp_07_aia_gate/aia_gate.json` | ΔMAE -1.907 (95% CI [-3.144, -0.656]), significant=True, n=52,071 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-147 | Cycle-removed daily AIA at 96h for Vsw | `results/exp_07_aia_gate/aia_gate.json` | ΔMAE -4.713 (95% CI [-6.089, -3.455]), significant=True, n=52,047 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-148 | Absolute AIA is a cycle index and degrades the test forecast | `results/exp_07_aia_gate/aia_gate.json` | significant loss of 4 of 4 horizons, largest ΔMAE +30.9 km/s at +48 h | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-149 | Daily AIA cadence gate verdict | `results/exp_07_aia_gate/aia_gate.json` | keep_daily_cadence, 6 h download justified = False | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-150 | AIA seed robustness at +24 h | `results/exp_07_aia_gate/seed_robustness.csv` | ΔMAE mean +1.727 over 3 seeds (min +1.577, max +1.923), 3 of 3 significant | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-151 | AIA seed robustness at +48 h | `results/exp_07_aia_gate/seed_robustness.csv` | ΔMAE mean -0.514 over 3 seeds (min -0.695, max -0.232), 0 of 3 significant | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-152 | AIA seed robustness at +72 h | `results/exp_07_aia_gate/seed_robustness.csv` | ΔMAE mean -2.075 over 3 seeds (min -2.359, max -1.907), 3 of 3 significant | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-153 | AIA seed robustness at +96 h | `results/exp_07_aia_gate/seed_robustness.csv` | ΔMAE mean -4.669 over 3 seeds (min -4.829, max -4.466), 3 of 3 significant | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-154 | Adding measured geomagnetic indices changes skill by at most 1.4 % | `results/exp_08_geomag_ablation/geomag_ablation.csv` | relative MAE change -0.001 to +0.014 across 6 task/horizon cells | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-155 | The 98 % target is met for 1 of 20 regression tasks | `reports/TARGET_98_SCORECARD.md` | only Vsw +1 h reaches R² ≥ 0.98 (0.9825) | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-156 | CME transit time, primary labels, median | `results/exp_10_cme_arrival/arrival_test.csv` | MAE 13.74 h, 95% CI [11.40, 16.13], R² -0.066, within ±12 h 0.55, n=89 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-157 | CME transit time, primary labels, physics | `results/exp_10_cme_arrival/arrival_test.csv` | MAE 29.01 h, 95% CI [23.49, 35.02], R² -4.745, within ±12 h 0.35, n=89 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-158 | CME transit time, primary labels, ridge | `results/exp_10_cme_arrival/arrival_test.csv` | MAE 14.92 h, 95% CI [12.53, 17.65], R² -0.258, within ±12 h 0.53, n=89 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-159 | CME transit time, primary labels, lightgbm | `results/exp_10_cme_arrival/arrival_test.csv` | MAE 13.47 h, 95% CI [11.37, 15.72], R² +0.011, within ±12 h 0.56, n=89 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-160 | Sensitivity check: the learned transit model does not beat the train-median climatology | `results/exp_10_cme_arrival/arrival_test.csv` | best primary model lightgbm MAE 13.47 h vs median 13.74 h; on all 125 test matches lightgbm MAE 20.80 h | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-161 | CME-aware features do not improve Vsw +6 h | `results/exp_11_cme_aware/cme_aware_test.csv` | ΔMAE = MAE(+CME) − MAE(OMNI) +0.0840 km/s (range over 3 seeds [+0.0336, +0.1480], significant in 1/3), n=51,793 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-162 | CME-aware features do not improve Vsw +12 h | `results/exp_11_cme_aware/cme_aware_test.csv` | ΔMAE = MAE(+CME) − MAE(OMNI) +0.2447 km/s (range over 3 seeds [+0.2232, +0.2767], significant in 3/3), n=51,624 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-163 | CME-aware features do not improve Vsw +24 h | `results/exp_11_cme_aware/cme_aware_test.csv` | ΔMAE = MAE(+CME) − MAE(OMNI) +0.5054 km/s (range over 3 seeds [+0.0926, +0.7817], significant in 2/3), n=51,477 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-164 | CME-aware features do not improve Np, \|B\| or Bz | `results/exp_11_cme_aware/cme_aware_test.csv` | ΔMAE -0.0095 to +0.0047 km/s across 9 cells, significant in 0 of 9 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-165 | Vsw +1 h is stable across seeds | `results/exp_12_seed_robustness/seed_robustness.csv` | MAE 8.394/8.398/8.401 (seed min/mean/max), spread 0.007 km/s, skill > 0 at all seeds = True | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-166 | Vsw +3 h is stable across seeds | `results/exp_12_seed_robustness/seed_robustness.csv` | MAE 14.878/14.895/14.914 (seed min/mean/max), spread 0.036 km/s, skill > 0 at all seeds = True | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-167 | Vsw +6 h is stable across seeds | `results/exp_12_seed_robustness/seed_robustness.csv` | MAE 21.433/21.460/21.474 (seed min/mean/max), spread 0.041 km/s, skill > 0 at all seeds = True | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-168 | Vsw +12 h is stable across seeds | `results/exp_12_seed_robustness/seed_robustness.csv` | MAE 31.613/31.639/31.663 (seed min/mean/max), spread 0.050 km/s, skill > 0 at all seeds = True | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-169 | Vsw +24 h is stable across seeds | `results/exp_12_seed_robustness/seed_robustness.csv` | MAE 46.727/46.781/46.844 (seed min/mean/max), spread 0.117 km/s, skill > 0 at all seeds = True | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-170 | Seed choice does not change the sign of skill in 20 of 20 selected models | `results/exp_12_seed_robustness/seed_robustness.csv` | maximum spread 0.117 km/s over seeds 42/7/2024 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-171 | Vsw +1 h skill in the storm regime (target ≥ 600 km/s) | `results/exp_13_extreme_events/regime_skill.csv` | MAE 15.64 vs persistence 16.22, skill +3.6%, R² +0.876, n=2,950 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-172 | Vsw +3 h skill in the storm regime (target ≥ 600 km/s) | `results/exp_13_extreme_events/regime_skill.csv` | MAE 28.25 vs persistence 31.00, skill +8.9%, R² +0.543, n=2,947 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-173 | Vsw +6 h skill in the storm regime (target ≥ 600 km/s) | `results/exp_13_extreme_events/regime_skill.csv` | MAE 43.31 vs persistence 48.58, skill +10.8%, R² -0.082, n=2,937 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-174 | Vsw +12 h skill in the storm regime (target ≥ 600 km/s) | `results/exp_13_extreme_events/regime_skill.csv` | MAE 71.02 vs persistence 79.60, skill +10.8%, R² -1.422, n=2,932 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-175 | Vsw +24 h skill in the storm regime (target ≥ 600 km/s) | `results/exp_13_extreme_events/regime_skill.csv` | MAE 118.90 vs persistence 127.79, skill +7.0%, R² -4.288, n=2,922 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-176 | The model is worse than persistence in quiet conditions beyond +3 h | `results/exp_13_extreme_events/regime_skill.csv` | quiet-regime skill -16.3% to +0.1% across 5 horizons, negative at +3/+6/+12/+24 h | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-177 | The instantaneous block carries the Vsw skill at +1 h | `results/exp_15_feature_ablation/feature_ablation.csv` | removing it costs dMAE +0.286 km/s (seed range +0.280 to +0.289), significant 3/3 seeds | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-178 | The instantaneous block carries the Vsw skill at +3 h | `results/exp_15_feature_ablation/feature_ablation.csv` | removing it costs dMAE +0.577 km/s (seed range +0.563 to +0.603), significant 3/3 seeds | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-179 | The instantaneous block carries the Vsw skill at +6 h | `results/exp_15_feature_ablation/feature_ablation.csv` | removing it costs dMAE +0.824 km/s (seed range +0.804 to +0.845), significant 3/3 seeds | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-180 | The instantaneous block carries the Vsw skill at +12 h | `results/exp_15_feature_ablation/feature_ablation.csv` | removing it costs dMAE +1.232 km/s (seed range +1.196 to +1.299), significant 3/3 seeds | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-181 | The instantaneous block carries the Vsw skill at +24 h | `results/exp_15_feature_ablation/feature_ablation.csv` | removing it costs dMAE +0.779 km/s (seed range +0.713 to +0.855), significant 3/3 seeds | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-182 | Calendar features hurt the Vsw forecast at +6 h | `results/exp_15_feature_ablation/feature_ablation.csv` | removing them gains dMAE -0.119 km/s (negative = removal helps), significant 3/3 seeds; not adopted because the validation split does not confirm it at all seeds | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-183 | Calendar features hurt the Vsw forecast at +12 h | `results/exp_15_feature_ablation/feature_ablation.csv` | removing them gains dMAE -0.438 km/s (negative = removal helps), significant 3/3 seeds; not adopted because the validation split does not confirm it at all seeds | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-184 | Calendar features hurt the Vsw forecast at +24 h | `results/exp_15_feature_ablation/feature_ablation.csv` | removing them gains dMAE -1.494 km/s (negative = removal helps), significant 3/3 seeds; not adopted because the validation split does not confirm it at all seeds | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-185 | Only the instantaneous family passes the pre-registered all-seed gate | `results/exp_15_feature_ablation/feature_ablation.json` | 5 of 20 horizon x family cells have a positive dMAE significant at all 3 seeds | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-186 | The validation-based model choice is decisive in only half the tasks | `results/exp_16_selection_sensitivity/selection_sensitivity.csv` | 10 of 20 tasks have a 95 % CI for dMAE that excludes zero; mean \|dMAE\| 0.029 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-187 | No model choice would have flipped the beats-persistence conclusion | `results/exp_16_selection_sensitivity/selection_sensitivity.json` | largest selection effect = 0.170× the margin over persistence (1.68 % of persistence MAE); 0 of 20 tasks flip; the runner-up also beats persistence in 20 of 20 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-188 | Ranking candidates on shared rows instead of each model's own rows changes the validation winner in one task | `results/exp_16_selection_sensitivity/selection_sensitivity.csv` | 1 of 20 tasks (Vsw +24 h: `lightgbm` would have won on shared rows); the stage-14 choice is still test-best there, so no headline changes | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-189 | Every model and prediction artefact is hashed | `data/manifests/model_manifest.json` | 965 files, 20.05 GB, sha256 + size + mtime per file | — | `[VERIFIED-DATA]` | VERIFIED |
| C-190 | The SVR models are fitted on a 6,000-row subsample | `src/vssc_sw/v2/models.py` | `svr_max_train=6000`, chronological prefix of the training split (DEC-015); no SVR model was selected | — | `[VERIFIED-CODE]` | VERIFIED |
| C-191 | The CDAW and DONKI CME catalogues overlap but disagree substantially | `results/exp_18_cdaw_donki/crosscheck.json` | 8,129 of 24,191 CDAW and 9,003 DONKI records match within ±6 h (Jaccard 0.324); neither catalogue is treated as ground truth | 2010-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-192 | Matched CDAW and DONKI speeds agree only loosely | `results/exp_18_cdaw_donki/crosscheck.json` | median \|Δv\| 97.0 km/s, Spearman ρ 0.703, 46.0 % within ±20 % (n=8,060) | 2010-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-193 | The two catalogues' halo labels barely agree beyond chance | `results/exp_18_cdaw_donki/crosscheck.json` | CDAW `is_halo` vs DONKI half-angle ≥ 60°: raw agreement 0.764 but Cohen's κ 0.059 (n=8,064) — high agreement is driven by the imbalance, not by matching calls | 2010-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-194 | The cross-check result is not an artefact of the 6 h matching tolerance | `results/exp_18_cdaw_donki/crosscheck.json` | sensitivity reported at every pre-registered tolerance: ±1 h → 6,797, ±6 h → 8,129, ±12 h → 8,455 | 2010-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-195 | Deep sequence models beat the selected trees in 3 of 20 tasks under the pre-registered gate | `results/exp_19_deep/deep_summary.json` | 3 of 20 tasks show a 95 % paired-block-bootstrap CI excluding 0 in favour of deep at all three seeds (DEC-040(e)); lookback 24 h, GRU/LSTM/TCN/Transformer | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-196 | Adding cycle-removed AIA features to the deep models is not a significant gain | `results/exp_19_deep/deep_summary.json` | 0 of 5 Vsw horizons pass the same all-seed gate for multimodal vs base (DEC-040(e)) | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |
| C-197 | Deep-model comparison is chronological, embargoed and selection-free on test | `results/exp_19_deep/deep_summary.json` | validation MAE only; test evaluated once per fit; significance = paired moving-block bootstrap, block 24 h, 500 resamples, seed 42; claim requires the 95 % CI to exclude 0 in the same direction at all seeds | 2020-01-01 → 2026-01-10 | `[VERIFIED-CODE]` | VERIFIED |

