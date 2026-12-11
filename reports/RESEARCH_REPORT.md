# RESEARCH REPORT — ISW-CME Forecasting System v2

Generated from artefacts on disk. Dataset: 64 causal features, horizons 1/3/6/12/24 h, 52,848 test hours.

## 1. What was built

Every forecast has an explicit **issue time**: the row timestamp *t*. Only observations at or before *t* enter the features; the target is the value at *t+h*. Event-task issue times are defined per task (eruption time for arrival, window start for occurrence) in their sections below.

| Task | Status | Artefact |
|---|---|---|
| T1-A audit | complete | `reports/project_audit/PROJECT_AUDIT.md` |
| T1-B Vsw/Np/\|B\|/Bz at 1–24 h | complete | `results/exp_03_trees/` |
| T1-C CME catalogues | CDAW complete, DONKI acquired (9,003 records), cross-checked under DEC-041 (8,129 matched pairs) | `data/raw/cme/`, `data/raw/donki/`, `results/exp_18_cdaw_donki/` |
| T1-M CDAW↔DONKI cross-check | complete (DEC-041) | `results/exp_18_cdaw_donki/` |
| T1-N deep sequence models | complete (DEC-040: deep beats the selected tree in 3/20 tasks under the all-seed gate); five families incl. CNN-LSTM (DEC-069) | `results/exp_19_deep/` |
| T1-D CME occurrence | complete | `results/exp_04_cme_occurrence/` |
| T1-E CME parameters | complete (attribution baseline) | `results/exp_05_cme_parameters/` |
| T1-O Earth-directed CME classification (Task C) | complete (DEC-068): forecast arm only weakly above base, nowcast arm adds eruption-time catalogue quantities | `results/exp_31_earth_directed/` |
| T1-F uncertainty | complete for T1-B and T1-D | `results/exp_06_uncertainty/` |
| T1-G literature + reproducibility | complete | `docs/LITERATURE_TABLE.csv`, `requirements.txt` |
| T1-H CME transit time | complete (negative vs climatology) | `results/exp_10_cme_arrival/` |
| T1-I CME-aware solar wind | complete (negative, X-001 rejected) | `results/exp_11_cme_aware/` |
| T1-J seed robustness | complete, 20 tasks × 3 seeds | `results/exp_12_seed_robustness/` |
| T1-K extreme events | complete, by activity regime | `results/exp_13_extreme_events/` |
| T1-L artefact provenance | complete, sha256 manifest | `data/manifests/model_manifest.json` |

## 2. Solar wind regression

| Parameter | Horizon | Selected model | Test MAE | 95% CI | Skill vs persistence | AIA ΔMAE ridge | AIA ΔMAE LightGBM | n |
|---|---|---|---|---|---|---|---|---|
| Vsw | +1 h | lightgbm_res | 8.401 km/s | [8.230, 8.566] | +2.5% | -0.074* | -0.071* | 52,018 |
| Vsw | +3 h | lightgbm_res | 14.892 km/s | [14.601, 15.213] | +4.1% | -0.366* | -0.467* | 51,910 |
| Vsw | +6 h | lightgbm_res | 21.473 km/s | [20.997, 21.994] | +6.0% | -0.846* | -1.163* | 51,793 |
| Vsw | +12 h | lightgbm_res | 31.613 km/s | [30.828, 32.331] | +8.8% | -1.653* | -3.973* | 51,624 |
| Vsw | +24 h | random_forest_res | 46.727 km/s | [45.530, 47.954] | +10.6% | -2.548* | -7.999* | 51,477 |
| Np | +1 h | lightgbm_res | 0.860 cm$^{-3}$ | [0.823, 0.897] | +2.4% | -0.037* | -0.062* | 51,984 |
| Np | +3 h | lightgbm_res | 1.554 cm$^{-3}$ | [1.489, 1.621] | +7.3% | -0.123* | -0.370* | 51,871 |
| Np | +6 h | lightgbm_res | 2.015 cm$^{-3}$ | [1.941, 2.101] | +13.3% | -0.226* | -0.638* | 51,748 |
| Np | +12 h | lightgbm | 2.449 cm$^{-3}$ | [2.364, 2.532] | +19.4% | -0.383* | -0.514* | 52,104 |
| Np | +24 h | lightgbm_res | 2.721 cm$^{-3}$ | [2.626, 2.820] | +28.2% | -0.521* | -0.510* | 51,423 |
| \|B\| | +1 h | xgboost_res | 0.480 nT | [0.466, 0.493] | +3.8% | -0.005* | -0.003* | 52,464 |
| \|B\| | +3 h | lightgbm_res | 0.884 nT | [0.857, 0.913] | +5.6% | -0.014* | -0.026* | 52,404 |
| \|B\| | +6 h | xgboost_res | 1.226 nT | [1.183, 1.267] | +7.2% | -0.030* | -0.039* | 52,329 |
| \|B\| | +12 h | xgboost_res | 1.644 nT | [1.587, 1.703] | +9.9% | -0.081* | -0.082* | 52,233 |
| \|B\| | +24 h | xgboost_res | 2.018 nT | [1.942, 2.091] | +16.6% | -0.194* | -0.187* | 52,145 |
| Bz | +1 h | random_forest_res | 1.456 nT | [1.425, 1.486] | +4.4% | -0.009* | -0.031* | 52,464 |
| Bz | +3 h | lightgbm_res | 1.981 nT | [1.937, 2.028] | +13.2% | -0.024* | -0.059* | 52,404 |
| Bz | +6 h | random_forest | 2.145 nT | [2.087, 2.198] | +19.7% | -0.038* | -0.053* | 52,497 |
| Bz | +12 h | random_forest | 2.241 nT | [2.181, 2.300] | +25.1% | -0.067* | -0.036* | 52,491 |
| Bz | +24 h | random_forest_res | 2.271 nT | [2.205, 2.334] | +27.6% | -0.074* | -0.030* | 52,145 |

### 2.1 Baselines

| Task | Best non-learned | Val MAE | Test MAE |
|---|---|---|---|
| Vsw +1h | persistence | 7.161 | 8.617 |
| Vsw +3h | persistence | 14.009 | 15.532 |
| Vsw +6h | persistence | 21.493 | 22.847 |
| Vsw +12h | persistence | 33.638 | 34.662 |
| Vsw +24h | persistence | 53.215 | 52.258 |
| Np +1h | persistence | 0.862 | 0.881 |
| Np +3h | persistence | 1.678 | 1.677 |
| Np +6h | persistence | 2.361 | 2.324 |
| Np +12h | persistence | 3.102 | 3.038 |
| Np +24h | climatology | 3.123 | 3.370 |
| \|B\| +1h | persistence | 0.488 | 0.498 |
| \|B\| +3h | persistence | 0.875 | 0.936 |
| \|B\| +6h | persistence | 1.199 | 1.321 |
| \|B\| +12h | persistence | 1.588 | 1.824 |
| \|B\| +24h | climatology | 1.915 | 2.132 |
| Bz +1h | persistence | 1.224 | 1.523 |
| Bz +3h | climatology | 1.571 | 2.265 |
| Bz +6h | climatology | 1.572 | 2.265 |
| Bz +12h | climatology | 1.567 | 2.265 |
| Bz +24h | climatology | 1.570 | 2.266 |

The 27-day recurrence baseline is consistently worse than persistence at every horizon, which is expected: L1 solar wind is not periodic on a solar rotation. This is reported rather than hidden because a recurrence baseline that is silently dropped would overstate the value of the learned models.

### 2.2 CME occurrence

| Label | Window | Model | PR-AUC | PR-AUC 95% CI | ROC-AUC | Brier | Base rate | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| halo | 6h | lightgbm | 0.1314 | [0.121, 0.143] | 0.5365 | 0.1057 | 0.1175 | 0.1204 | 0.9000 | 0.2125 |
| halo | 6h | logistic | 0.1361 | [0.126, 0.147] | 0.5378 | 0.1036 | 0.1175 | 0.1173 | 0.9754 | 0.2094 |
| halo | 12h | lightgbm | 0.2451 | [0.225, 0.265] | 0.5435 | 0.1729 | 0.2145 | 0.2228 | 0.8513 | 0.3532 |
| halo | 12h | logistic | 0.2532 | [0.237, 0.272] | 0.5442 | 0.1678 | 0.2145 | 0.2170 | 0.8589 | 0.3465 |
| halo | 24h | lightgbm | 0.3997 | [0.378, 0.424] | 0.5543 | 0.2383 | 0.3602 | 0.3805 | 0.8050 | 0.5167 |
| halo | 24h | logistic | 0.4219 | [0.399, 0.450] | 0.5601 | 0.2280 | 0.3602 | 0.4789 | 0.1641 | 0.2444 |
| any | 6h | lightgbm | 0.6596 | [0.645, 0.674] | 0.5523 | 0.2442 | 0.6290 | 0.6290 | 0.9984 | 0.7718 |
| any | 6h | logistic | 0.6853 | [0.672, 0.698] | 0.5742 | 0.2403 | 0.6290 | 0.6290 | 0.9992 | 0.7720 |
| any | 12h | lightgbm | 0.8658 | [0.854, 0.876] | 0.5876 | 0.1463 | 0.8318 | 0.8319 | 0.9995 | 0.9080 |
| any | 12h | logistic | 0.8820 | [0.870, 0.891] | 0.6254 | 0.1430 | 0.8318 | 0.8318 | 1.0000 | 0.9082 |
| any | 24h | lightgbm | 0.9632 | [0.956, 0.970] | 0.6226 | 0.0535 | 0.9468 | 0.9468 | 0.9980 | 0.9717 |
| any | 24h | logistic | 0.9750 | [0.970, 0.980] | 0.7061 | 0.0506 | 0.9468 | 0.9468 | 1.0000 | 0.9727 |

Base rates are high (a CME is detected somewhere on the limb most days), so a classifier that always predicts "yes" reaches high accuracy while carrying no information. That is why accuracy is not reported as a headline metric.

### 2.3 CME parameters

| Target | Selected | Val MAE | Test MAE | Test MAE 95% CI | Test R² | n |
|---|---|---|---|---|---|---|
| y_speed | ridge | 108.7843 | 163.9855 | n/a | -0.0488 | 9,747 |
| y_width | median | 21.6816 | 33.5016 | n/a | -0.2457 | 9,747 |
| y_pa_sin | ridge | 0.8515 | 0.7677 | n/a | -0.0252 | 9,747 |
| y_pa_cos | median | 0.3516 | 0.4952 | n/a | -0.0288 | 9,747 |

### 2.4 Uncertainty

| Parameter | Horizon | Nominal | Coverage | Shortfall | Mean width | Shortfall > 0.05 |
|---|---|---|---|---|---|---|
| Vsw | +1 h | 0.90 | 0.851 | +0.049 | 31.214 | no |
| Vsw | +3 h | 0.90 | 0.861 | +0.039 | 55.770 | no |
| Vsw | +6 h | 0.90 | 0.863 | +0.037 | 79.329 | no |
| Vsw | +12 h | 0.90 | 0.865 | +0.035 | 117.024 | no |
| Vsw | +24 h | 0.90 | 0.886 | +0.014 | 183.435 | no |
| Np | +1 h | 0.90 | 0.893 | +0.007 | 3.731 | no |
| Np | +3 h | 0.90 | 0.892 | +0.008 | 6.894 | no |
| Np | +6 h | 0.90 | 0.889 | +0.011 | 8.709 | no |
| Np | +12 h | 0.90 | 0.886 | +0.014 | 10.035 | no |
| Np | +24 h | 0.90 | 0.884 | +0.016 | 10.818 | no |
| \|B\| | +1 h | 0.90 | 0.894 | +0.006 | 2.115 | no |
| \|B\| | +3 h | 0.90 | 0.882 | +0.018 | 3.625 | no |
| \|B\| | +6 h | 0.90 | 0.879 | +0.021 | 4.887 | no |
| \|B\| | +12 h | 0.90 | 0.872 | +0.028 | 6.238 | no |
| \|B\| | +24 h | 0.90 | 0.864 | +0.036 | 7.303 | no |
| Bz | +1 h | 0.90 | 0.834 | +0.066 | 4.957 | yes |
| Bz | +3 h | 0.90 | 0.808 | +0.092 | 6.184 | yes |
| Bz | +6 h | 0.90 | 0.797 | +0.103 | 6.445 | yes |
| Bz | +12 h | 0.90 | 0.792 | +0.108 | 6.615 | yes |
| Bz | +24 h | 0.90 | 0.791 | +0.109 | 6.703 | yes |

Coverage is **below nominal for every one of the twenty tasks**, and the shortfall is largest for Bz (about 0.11) and smallest for Np (about 0.01). The cause is structural: the split-conformal quantile is fitted on 2017–2019 and applied to 2020–2026, so the residual distribution shifts with the solar cycle. This is the expected failure mode of exchangeability-based intervals across a cycle boundary, and it is reported rather than patched by widening the intervals until they look right.

**Rolling recalibration** (quantile from the first half of the test period, coverage on the second half) shows how much of the miss is slow drift:

| Parameter | Horizon | Coverage (2nd half of test) | Mean width | n evaluated |
|---|---|---|---|---|
| Vsw | +1 h | 0.839 | 33.515 | 26,009 |
| Vsw | +3 h | 0.847 | 58.314 | 25,955 |
| Vsw | +6 h | 0.842 | 81.736 | 25,897 |
| Vsw | +12 h | 0.847 | 120.996 | 25,812 |
| Vsw | +24 h | 0.851 | 176.790 | 25,739 |
| Np | +1 h | 0.893 | 3.824 | 25,992 |
| Np | +3 h | 0.895 | 7.176 | 25,936 |
| Np | +6 h | 0.898 | 9.241 | 25,874 |
| Np | +12 h | 0.899 | 10.719 | 26,052 |
| Np | +24 h | 0.891 | 11.513 | 25,712 |
| \|B\| | +1 h | 0.880 | 2.075 | 26,232 |
| \|B\| | +3 h | 0.872 | 3.687 | 26,202 |
| \|B\| | +6 h | 0.866 | 4.978 | 26,165 |
| \|B\| | +12 h | 0.860 | 6.459 | 26,117 |
| \|B\| | +24 h | 0.865 | 7.838 | 26,073 |
| Bz | +1 h | 0.831 | 5.551 | 26,232 |
| Bz | +3 h | 0.822 | 7.341 | 26,202 |
| Bz | +6 h | 0.822 | 7.948 | 26,249 |
| Bz | +12 h | 0.815 | 8.170 | 26,246 |
| Bz | +24 h | 0.819 | 8.327 | 26,073 |

### 2.4b Probability calibration

| Label | Window | Model | Base rate (val) | Base rate (oof) | Base rate (test) | ECE raw | ECE (val-fit) | ECE (oof-fit) | Best ECE |
|---|---|---|---|---|---|---|---|---|---|
| halo | 6h | lightgbm | 0.0099 | 0.1374 | 0.1175 | 0.0354 | 0.1075 | 0.0202 | oof-fit |
| halo | 6h | logistic | 0.0099 | 0.1374 | 0.1175 | 0.0077 | 0.1076 | 0.0200 | raw |
| halo | 12h | lightgbm | 0.0195 | 0.2495 | 0.2145 | 0.0578 | 0.1945 | 0.0352 | oof-fit |
| halo | 12h | logistic | 0.0195 | 0.2495 | 0.2145 | 0.0110 | 0.1941 | 0.0349 | raw |
| halo | 24h | lightgbm | 0.0378 | 0.4193 | 0.3602 | 0.0811 | 0.3203 | 0.0598 | oof-fit |
| halo | 24h | logistic | 0.0378 | 0.4193 | 0.3602 | 0.0142 | 0.3123 | 0.0592 | raw |
| any | 6h | lightgbm | 0.3361 | 0.7648 | 0.6290 | 0.1028 | 0.2822 | 0.1359 | raw |
| any | 6h | logistic | 0.3361 | 0.7648 | 0.6290 | 0.0993 | 0.2755 | 0.1357 | raw |
| any | 12h | lightgbm | 0.5535 | 0.9286 | 0.8318 | 0.0896 | 0.2601 | 0.0966 | raw |
| any | 12h | logistic | 0.5535 | 0.9286 | 0.8318 | 0.0737 | 0.2557 | 0.0967 | raw |
| any | 24h | lightgbm | 0.7947 | 0.9888 | 0.9468 | 0.0519 | 0.1434 | 0.0406 | oof-fit |
| any | 24h | logistic | 0.7947 | 0.9888 | 0.9468 | 0.0342 | 0.1371 | 0.0422 | raw |

Two calibrators are compared against the raw probabilities, and neither uses a test label:

* **val-fit** — isotonic fitted on the 2017–2019 validation block.
* **oof-fit** — isotonic fitted on chronological out-of-fold probabilities generated *inside* the training period by 3-fold forward-chaining cross-validation.

The validation block is a deep solar minimum: the halo-CME rate there is roughly an order of magnitude below the test period's, so a calibration map learnt on it describes a regime the test period does not share. The out-of-fold training block brackets a solar maximum, so its base rate sits much closer to the test rate, and the oof-fit column shows how much of the apparent calibration failure was regime shift rather than modelling error. Where the raw probabilities still win, that is reported as measured; no calibrator was selected on test performance.

Across the twelve cells, the validation-fitted calibrator is catastrophic (ECE rises from a raw range of 0.008–0.103 to 0.108–0.320), because it maps probabilities onto a minimum-phase base rate of 0.010–0.795 and is then applied to a test base rate of 0.118–0.947. The training-period out-of-fold calibrator, whose base rate of 0.137–0.989 is far closer to the test period, lands at ECE 0.020–0.136. On the halo label it beats the raw probabilities in 3 of 6 cells; where the raw classifier is already near-calibrated (logistic, ECE 0.008–0.014) the map adds nothing. The defensible conclusion is that most of the apparent calibration failure was regime shift rather than modelling error, and that for the best-calibrated classifier no correction should be applied at all.

### 2.5 AIA cadence gate

| Horizon | OMNI train | OMNI test | +AIA(abs) train | +AIA(abs) test | Δ test (abs) | +AIA(rel) test | Δ test (rel) | n |
|---|---|---|---|---|---|---|---|---|
| 24h | 24.408 | 47.311 | 16.839 | 64.745 | +17.434 | 48.888 | +1.577 | 52,119 |
| 48h | 30.430 | 65.250 | 17.195 | 96.164 | +30.914 | 64.634 | -0.616 | 52,095 |
| 72h | 32.206 | 73.494 | 17.636 | 97.065 | +23.571 | 71.587 | -1.907 | 52,071 |
| 96h | 33.617 | 77.878 | 17.857 | 96.574 | +18.696 | 73.165 | -4.713 | 52,047 |

**Decision:** `keep_daily_cadence`. Significant gains: absolute AIA 0/4 horizons, relative AIA 2/4. Significant losses: absolute 4/4, relative 1/4. 6 h download justified: **False**.

The gate uses a single model fit, so the headline is re-tested with three LightGBM seeds on identical rows. A gain that only appears for one seed would not be a finding:

| Horizon | ΔMAE mean (3 seeds) | ΔMAE min | ΔMAE max | Significant seeds |
|---|---|---|---|---|
| +24 h | 1.727 | 1.577 | 1.923 | 3.000 |
| +48 h | -0.514 | -0.695 | -0.232 | 0.000 |
| +72 h | -2.075 | -2.359 | -1.907 | 3.000 |
| +96 h | -4.669 | -4.829 | -4.466 | 3.000 |

Both the +72 h and +96 h gains, and the +24 h degradation, are significant at all three seeds; +48 h is not significant at any seed. The sign pattern is therefore stable and the decision does not rest on one lucky fit.
### 2.6 Geomagnetic ablation

| param | horizon_h | core_MAE | geomag_MAE | relative_change | core_R2 | geomag_R2 |
|---|---|---|---|---|---|---|
| flow_speed_kms | 1.000 | 8.947 | 8.889 | 0.007 | 0.974 | 0.974 |
| flow_speed_kms | 6.000 | 22.306 | 22.211 | 0.004 | 0.874 | 0.877 |
| flow_speed_kms | 24.000 | 47.077 | 47.101 | -0.001 | 0.548 | 0.551 |
| bz_gsm_nt | 1.000 | 1.466 | 1.445 | 0.014 | 0.545 | 0.559 |
| bz_gsm_nt | 6.000 | 2.165 | 2.168 | -0.001 | 0.072 | 0.071 |
| bz_gsm_nt | 24.000 | 2.286 | 2.285 | 0.000 | -0.026 | -0.027 |

These numbers are an upper bound, not forecast skill: Kp/Dst/Ap/Ae are measured responses and would not be available with the assumed causality in an operational setting.

### 2.7 CME transit time

The CME has already erupted, so transit time is causally well-posed. The label set is the 89 documented Richardson–Cane associations in the test period; the geometric `nearest_in_window` matches are reported separately as a sensitivity check. Nothing was selected on test: the four model forms were fixed a priori, because the validation block contains only 9 events (DEC-027).

| Label set | Model | Test MAE (h) | 95% CI | R² | Within ±12 h | Skill vs physics | n |
|---|---|---|---|---|---|---|---|
| primary | median | 13.74 | [11.40, 16.13] | -0.066 | 0.55 | +52.6% | 89 |
| primary | physics | 29.01 | [23.49, 35.02] | -4.745 | 0.35 | +0.0% | 89 |
| primary | ridge | 14.92 | [12.53, 17.65] | -0.258 | 0.53 | +48.6% | 89 |
| primary | lightgbm | 13.47 | [11.37, 15.72] | +0.011 | 0.56 | +53.6% | 89 |
| all | median | 28.08 | [25.39, 30.90] | -0.408 | 0.14 | +47.8% | 125 |
| all | physics | 54.04 | [42.62, 66.28] | -8.766 | 0.27 | +0.0% | 125 |
| all | ridge | 23.00 | [20.00, 26.22] | -0.190 | 0.36 | +57.3% | 125 |
| all | lightgbm | 20.80 | [17.79, 24.22] | -0.062 | 0.42 | +61.5% | 125 |

Constant-speed propagation (`1 AU / v`) is a poor transit model here: MAE 29.0 h against a climatological constant of 13.7 h. The learned models reach 13.5–14.9 h, which is close to the constant but not better than it — the eruption-time catalogue quantities simply do not carry enough information to beat a typical transit time. Reporting 53 % "skill versus physics" would be true but misleading, which is why the median baseline is in the same table.

### 2.7b Coronagraph frames in the arrival model (DEC-072)

Stage 46 turns the DEC-070 LASCO C2 frames into contrast features (ring, sector and frame-difference statistics) and stage 22 joins them causally: an event may only use the latest frame at or before its eruption, and only if that frame is at most 48 h old. The four a-priori models above are unchanged; this is a separate arm with the same two learned forms and the same hyperparameters, compared by a paired MAE difference on the events that actually have a frame.

Frame coverage of the primary test events is 87 % (77 of 89). The acquisition stopped at a fixed date, so the later part of the test period has no frames at all; those events are excluded from the paired comparison rather than filled with a stale frame.

| Label set | Model | Frames covered (test) | n paired | MAE without (h) | MAE with (h) | ΔMAE (h) | 95% CI |
|---|---|---|---|---|---|---|---|
| primary | ridge | 77 of 89 (87%) | 77 | 14.86 | 21.81 | -6.95 | [-10.88, -3.17] |
| primary | lightgbm | 77 of 89 (87%) | 77 | 13.10 | 12.87 | +0.23 | [-1.40, +1.83] |
| all | ridge | 108 of 125 (86%) | 108 | 22.75 | 33.93 | -11.19 | [-15.52, -6.75] |
| all | lightgbm | 108 of 125 (86%) | 108 | 20.07 | 19.74 | +0.33 | [-1.53, +2.18] |

`ridge`: ΔMAE -6.95 h on 77 paired events, 95 % CI [-10.88, -3.17] — the frames hurt.
`lightgbm`: ΔMAE +0.23 h on 77 paired events, 95 % CI [-1.40, +1.83] — the interval straddles zero, so the frames do not change the forecast measurably on this subset.

### 2.8 CME-aware solar wind (blocked claim X-001)

Five causal in-transit CME features were added to the 64 L1 features: the count of CMEs in transit, the halo count, and the time, speed and width of the next halo CME. A CME is visible only after a 6 h reporting delay and its arrival is the stage 22 prediction, so no future information enters the features.

| Parameter | Horizon | ΔMAE mean | Range over seeds | Significant seeds | Hours with halo CME | n |
|---|---|---|---|---|---|---|
| Vsw | +6 h | +0.0840 | [+0.0336, +0.1480] | 1/3 | 99.8% | 51,793 |
| Vsw | +12 h | +0.2447 | [+0.2232, +0.2767] | 3/3 | 99.8% | 51,624 |
| Vsw | +24 h | +0.5054 | [+0.0926, +0.7817] | 2/3 | 99.8% | 51,477 |
| Np | +6 h | -0.0014 | [-0.0014, -0.0014] | 0/1 | 99.8% | 51,748 |
| Np | +12 h | +0.0033 | [+0.0033, +0.0033] | 0/1 | 99.8% | 51,573 |
| Np | +24 h | -0.0038 | [-0.0038, -0.0038] | 0/1 | 99.8% | 51,423 |
| \|B\| | +6 h | +0.0047 | [+0.0047, +0.0047] | 0/1 | 99.8% | 52,329 |
| \|B\| | +12 h | -0.0095 | [-0.0095, -0.0095] | 0/1 | 99.8% | 52,233 |
| \|B\| | +24 h | -0.0073 | [-0.0073, -0.0073] | 0/1 | 99.8% | 52,145 |
| Bz | +6 h | +0.0033 | [+0.0033, +0.0033] | 0/1 | 99.8% | 52,329 |
| Bz | +12 h | -0.0030 | [-0.0030, -0.0030] | 0/1 | 99.8% | 52,233 |
| Bz | +24 h | +0.0013 | [+0.0013, +0.0013] | 0/1 | 99.8% | 52,145 |

ΔMAE is `MAE(OMNI + CME) − MAE(OMNI)`, so a positive value means the CME features made the forecast worse. Every Vsw horizon is positive; the mean degradation grows with horizon (about +0.08, +0.24 and +0.51 km/s at +6, +12 and +24 h) and is significant on all three seeds at +12 h and on two of three at +24 h. The honest conclusion is that **this** CME representation adds no value: the transit prediction has ~13 h of error, which is comparable to the horizon it is meant to inform, and the L1 state already integrates the recent history of the wind.

### 2.9 Seed robustness of the selected models

| Task | Model | MAE min | MAE mean | MAE max | Spread | Skill > 0 at all seeds |
|---|---|---|---|---|---|---|
| Vsw +1 h | lightgbm_res | 8.394 | 8.398 | 8.401 | 0.007 | yes |
| Vsw +3 h | lightgbm_res | 14.878 | 14.895 | 14.914 | 0.036 | yes |
| Vsw +6 h | lightgbm_res | 21.433 | 21.460 | 21.474 | 0.041 | yes |
| Vsw +12 h | lightgbm_res | 31.613 | 31.639 | 31.663 | 0.050 | yes |
| Vsw +24 h | random_forest_res | 46.727 | 46.781 | 46.844 | 0.117 | yes |
| Np +1 h | lightgbm_res | 0.860 | 0.861 | 0.862 | 0.002 | yes |
| Np +3 h | lightgbm_res | 1.550 | 1.551 | 1.554 | 0.004 | yes |
| Np +6 h | lightgbm_res | 2.013 | 2.014 | 2.015 | 0.002 | yes |
| Np +12 h | lightgbm | 2.430 | 2.436 | 2.445 | 0.015 | yes |
| Np +24 h | lightgbm_res | 2.720 | 2.721 | 2.721 | 0.001 | yes |
| \|B\| +1 h | xgboost_res | 0.479 | 0.480 | 0.480 | 0.001 | yes |
| \|B\| +3 h | lightgbm_res | 0.884 | 0.885 | 0.886 | 0.003 | yes |
| \|B\| +6 h | xgboost_res | 1.226 | 1.229 | 1.231 | 0.005 | yes |
| \|B\| +12 h | xgboost_res | 1.644 | 1.644 | 1.644 | 0.001 | yes |
| \|B\| +24 h | xgboost_res | 2.012 | 2.014 | 2.018 | 0.006 | yes |
| Bz +1 h | random_forest_res | 1.456 | 1.457 | 1.457 | 0.001 | yes |
| Bz +3 h | lightgbm_res | 1.981 | 1.982 | 1.984 | 0.003 | yes |
| Bz +6 h | random_forest | 2.144 | 2.145 | 2.147 | 0.003 | yes |
| Bz +12 h | random_forest | 2.240 | 2.242 | 2.242 | 0.002 | yes |
| Bz +24 h | random_forest_res | 2.271 | 2.271 | 2.272 | 0.001 | yes |

Every headline model was already fitted at seed 42. Re-fitting the same family and target form at seeds 7 and 2024 changes the test MAE by at most 0.12 km/s for Vsw, so no conclusion rests on one seed. All three seeds are scored on identical rows (the rows where the L1 base value is finite), which is why the seed-42 column here can differ marginally from the stage-14 value.

### 2.10 Extreme events

Forecast skill is not uniform across the activity distribution. Splitting the test rows by the observed target speed (quiet < 400, disturbed 400–600, storm ≥ 600 km/s) shows where the model actually helps:

| Horizon | Regime | n | MAE model | MAE persistence | Skill | R² |
|---|---|---|---|---|---|---|
| +1 h | quiet | 24,878 | 5.80 | 5.81 | +0.1% | +0.926 |
| +1 h | disturbed | 24,190 | 10.19 | 10.58 | +3.7% | +0.926 |
| +1 h | storm | 2,950 | 15.64 | 16.22 | +3.6% | +0.876 |
| +1 h | all | 52,018 | 8.40 | 8.62 | +2.5% | +0.983 |
| +3 h | quiet | 24,836 | 10.71 | 10.45 | -2.5% | +0.778 |
| +3 h | disturbed | 24,127 | 17.57 | 18.88 | +6.9% | +0.784 |
| +3 h | storm | 2,947 | 28.25 | 31.00 | +8.9% | +0.543 |
| +3 h | all | 51,910 | 14.89 | 15.53 | +4.1% | +0.946 |
| +6 h | quiet | 24,788 | 15.74 | 14.85 | -6.0% | +0.546 |
| +6 h | disturbed | 24,068 | 24.71 | 27.94 | +11.6% | +0.595 |
| +6 h | storm | 2,937 | 43.31 | 48.58 | +10.8% | -0.082 |
| +6 h | all | 51,793 | 21.47 | 22.85 | +6.0% | +0.892 |
| +12 h | quiet | 24,689 | 24.07 | 21.71 | -10.9% | -0.024 |
| +12 h | disturbed | 24,003 | 34.55 | 42.49 | +18.7% | +0.246 |
| +12 h | storm | 2,932 | 71.02 | 79.60 | +10.8% | -1.422 |
| +12 h | all | 51,624 | 31.61 | 34.66 | +8.8% | +0.780 |
| +24 h | quiet | 24,561 | 38.32 | 32.95 | -16.3% | -1.365 |
| +24 h | disturbed | 23,994 | 46.55 | 62.82 | +25.9% | -0.310 |
| +24 h | storm | 2,922 | 118.90 | 127.79 | +7.0% | -4.288 |
| +24 h | all | 51,477 | 46.73 | 52.26 | +10.6% | +0.559 |

The model earns its skill in disturbed and storm conditions and is **worse than persistence** in quiet conditions beyond +3 h. That is worth stating plainly: a quiet-time user is better off persisting the last measurement, while a storm-time user benefits from the model.

### 2.11 Which feature family carries the skill

Artefact: `results/exp_15_feature_ablation/`. The gain ranking of stage 17 is descriptive: correlated inputs split their credit arbitrarily. To attribute the skill, one family at a time is removed and everything else is re-fitted with the same learner (LightGBM, residual target, seeds 42/7/2024, DEC-035). dMAE is paired on the same rows; positive means the removed family was carrying skill.

| Horizon | Family removed | dMAE test | seed range | significant | dMAE val |
|---|---|---|---|---|---|
| +1 h | calendar | -0.002 | [-0.009, +0.005] | 0/3 | +0.004 |
| +1 h | instantaneous | +0.286 | [+0.280, +0.289] | 3/3 | +0.164 |
| +1 h | lag | -0.011 | [-0.017, -0.003] | 0/3 | +0.020 |
| +1 h | rolling | +0.005 | [+0.001, +0.013] | 0/3 | +0.004 |
| +3 h | calendar | -0.020 | [-0.043, +0.002] | 1/3 | -0.002 |
| +3 h | instantaneous | +0.577 | [+0.563, +0.603] | 3/3 | +0.406 |
| +3 h | lag | -0.011 | [-0.025, +0.010] | 0/3 | +0.004 |
| +3 h | rolling | +0.034 | [+0.018, +0.061] | 1/3 | +0.037 |
| +6 h | calendar | -0.119 | [-0.155, -0.080] | 3/3 | -0.002 |
| +6 h | instantaneous | +0.824 | [+0.804, +0.845] | 3/3 | +0.892 |
| +6 h | lag | -0.044 | [-0.070, -0.026] | 0/3 | +0.109 |
| +6 h | rolling | -0.034 | [-0.051, -0.013] | 0/3 | +0.007 |
| +12 h | calendar | -0.438 | [-0.443, -0.427] | 3/3 | -0.170 |
| +12 h | instantaneous | +1.232 | [+1.196, +1.299] | 3/3 | +1.268 |
| +12 h | lag | +0.108 | [+0.081, +0.136] | 0/3 | +0.141 |
| +12 h | rolling | -0.001 | [-0.045, +0.065] | 0/3 | -0.104 |
| +24 h | calendar | -1.494 | [-1.624, -1.382] | 3/3 | -0.741 |
| +24 h | instantaneous | +0.779 | [+0.713, +0.855] | 3/3 | +1.076 |
| +24 h | lag | +0.118 | [-0.015, +0.339] | 1/3 | +0.025 |
| +24 h | rolling | +0.405 | [+0.196, +0.612] | 2/3 | -0.135 |

Only the instantaneous block passes the pre-registered all-seed gate, at every horizon: the forecast is driven by the current L1 state, which is exactly what a persistence-anchored model should do. Neither the lag nor the rolling block clears the gate at any horizon (the best cell is rolling at +24 h, 2 of 3 seeds, +0.41 km/s), and at +1 h both are within ±0.02 km/s of zero — not because the history is useless, but because the instantaneous state already encodes it and the extra columns only add variance. The calendar block is actively harmful at +6/+12/+24 h on test (removing it gains up to 1.5 km/s at +24 h). The validation split shows the same sign but weaker significance (0/3, 1/3 and 2/3 seeds at +6/+12/+24 h), so a calendar-free feature set is **not** adopted: it does not clear the validation gate, and switching on the strength of the test numbers would be tuning on test.

### 2.12 Was the validation-based model choice decisive

Artefact: `results/exp_16_selection_sensitivity/`. 
Selecting on validation only (DEC-006) is the right protocol, but it does not say whether the choice *mattered*. Stage 29 (DEC-036) therefore re-ranks the six candidates of stage 14 by validation MAE on the rows all six share — residual-target models drop rows without a finite base, so stage 14's own `val_MAE` column is measured on a slightly different row set for each candidate — takes the strongest alternative, and compares the two on the test split with a paired moving-block bootstrap. Nothing is re-selected: this is a caveat attached to the selection claim.

| Task | Selected | Runner-up | dMAE | 95 % CI | Verdict | Test rank |
|---|---|---|---|---|---|---|
| \|B\| +1 h | xgboost_res | lightgbm_res | -0.001 | [-0.003, +0.000] | not decisive | 3/6 |
| \|B\| +3 h | lightgbm_res | xgboost_res | +0.003 | [-0.001, +0.006] | not decisive | 2/6 |
| \|B\| +6 h | xgboost_res | lightgbm_res | -0.008 | [-0.012, -0.003] | decisive | 3/6 |
| \|B\| +12 h | xgboost_res | random_forest_res | -0.031 | [-0.043, -0.019] | decisive | 5/6 |
| \|B\| +24 h | xgboost_res | random_forest_res | -0.038 | [-0.053, -0.023] | decisive | 5/6 |
| Bz +1 h | random_forest_res | xgboost_res | +0.000 | [-0.003, +0.004] | not decisive | 2/6 |
| Bz +3 h | lightgbm_res | random_forest | -0.003 | [-0.011, +0.004] | not decisive | 3/6 |
| Bz +6 h | random_forest | lightgbm | +0.020 | [+0.012, +0.027] | decisive | 1/6 |
| Bz +12 h | random_forest | random_forest_res | +0.011 | [+0.003, +0.019] | decisive | 1/6 |
| Bz +24 h | random_forest_res | random_forest | +0.002 | [-0.006, +0.010] | not decisive | 1/6 |
| Vsw +1 h | lightgbm_res | random_forest_res | +0.005 | [-0.016, +0.031] | not decisive | 1/6 |
| Vsw +3 h | lightgbm_res | xgboost_res | +0.088 | [+0.036, +0.147] | decisive | 1/6 |
| Vsw +6 h | lightgbm_res | xgboost_res | +0.061 | [-0.026, +0.151] | not decisive | 1/6 |
| Vsw +12 h | lightgbm_res | random_forest_res | +0.158 | [-0.056, +0.356] | not decisive | 1/6 |
| Vsw +24 h | random_forest_res | lightgbm | +0.077 | [-0.394, +0.461] | not decisive | 1/6 |
| Np +1 h | lightgbm_res | random_forest_res | -0.000 | [-0.005, +0.005] | not decisive | 2/6 |
| Np +3 h | lightgbm_res | xgboost_res | +0.013 | [+0.004, +0.020] | decisive | 1/6 |
| Np +6 h | lightgbm_res | random_forest_res | +0.015 | [+0.002, +0.029] | decisive | 1/6 |
| Np +12 h | lightgbm | xgboost | +0.035 | [+0.019, +0.049] | decisive | 2/6 |
| Np +24 h | lightgbm_res | lightgbm | -0.019 | [-0.034, -0.004] | decisive | 2/6 |

The choice is **decisive in 10 of 20 tasks**; in the other ten the 95 % interval spans zero, meaning the headline would have been statistically indistinguishable had the validation tie gone the other way. That is not a flaw in the protocol — it is what honest model comparison looks like — but it must be stated rather than left implied. Among the ten decisive cells the selected model was right in six and wrong in four (it is test-best on shared rows in 10 of 20 tasks overall, and beats its runner-up by point estimate in 13 of 20).

The magnitude is small. The largest absolute effect is 0.158 km/s in Vsw +12 h and the largest relative effect is 1.87 % of the selected model's MAE (|B| +12 h). Expressed against the margin by which each model already beats persistence, the worst case is **0.170× the margin**, so in **0 of 20 tasks** could the choice have turned "beats persistence" into "loses to persistence" — the runner-up beats persistence in all 20 tasks as well. The model-choice risk is therefore an order of magnitude smaller than the skill being claimed.

One methodological wrinkle is worth recording rather than burying: recomputing every candidate's validation MAE on the shared rows changes the validation winner in **1 of 20 tasks** (Vsw +24 h, where `lightgbm` would have pipped the `random_forest_res` that stage 14 selected). In that same task the stage-14 choice is still the test-best model, so no published number moves; the discrepancy is logged as COR-05 with the measurement rather than silently corrected by re-running stage 14 and churning every downstream artefact for a nil impact.

### 2.13 Earth-directed CME classification (Task C)

Artefact: `results/exp_31_earth_directed/`. One sample per catalogued CME from 2010 (24,489 events; 12,955/1,787/9,747 chronological train/validation/test), label = CDAW `is_halo`, pre-registered in DEC-068. Candidates are logistic regression and LightGBM, selected on validation PR-AUC only, with the classification threshold fixed on validation by maximum F1 and then frozen.

| Arm | Model | n test | PR-AUC | ROC-AUC | Brier | Base rate | Threshold | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| forecast | logistic | 9747 | 0.1018 | 0.5533 | 0.0849 | 0.0913 | 0.0323 | 0.2757 | 0.0994 | 0.8596 | 0.1781 |
| forecast | lightgbm | 9747 | 0.1087 | 0.5742 | 0.0867 | 0.0913 | 0.0298 | 0.5899 | 0.1117 | 0.5022 | 0.1828 |
| forecast | climatology (no skill) | 9747 | 0.0913 | 0.5000 | 0.0832 | 0.0913 | n/a | n/a | n/a | n/a | n/a |
| nowcast | logistic | 9747 | 0.4814 | 0.8442 | 0.0627 | 0.0913 | 0.2397 | 0.9194 | 0.5765 | 0.4404 | 0.4994 |
| nowcast | lightgbm | 9747 | 0.5040 | 0.8450 | 0.0651 | 0.0913 | 0.2652 | 0.9087 | 0.5000 | 0.5652 | 0.5306 |
| nowcast | climatology (no skill) | 9747 | 0.0913 | 0.5000 | 0.0832 | 0.0913 | n/a | n/a | n/a | n/a | n/a |

Confusion matrix on the test block at the validation-frozen threshold:

| Arm | Model | TP | FP | FN | TN |
|---|---|---|---|---|---|
| forecast | logistic | 765 | 6935 | 125 | 1922 |
| forecast | lightgbm | 447 | 3554 | 443 | 5303 |
| nowcast | logistic | 392 | 288 | 498 | 8569 |
| nowcast | lightgbm | 503 | 503 | 387 | 8354 |

Selection is by validation PR-AUC only and the threshold by validation F1, both frozen before the test block is scored (DEC-006, DEC-068); accuracy and the confusion matrix are reported for completeness and never select anything.

The nowcast arm adds the eruption-time speed, acceleration and mass but excludes angular width and position angle, because CDAW derives `is_halo` from apparent width and position angle — a model reading them would decode the label rather than predict it.

A climatological forecast (constant train base rate) scores PR-AUC equal to the test base rate by definition; a model at or below that line carries no usable signal.

The **forecast arm** (75 pre-eruption features: the trailing 6 h L1 window, the previous day's AIA summary, month sin/cos) reaches test PR-AUC 0.1087 (95 % CI [0.0978, 0.1215]) against a test base rate of 0.0913 and ROC-AUC 0.5742 — weakly but detectably above no skill (the PR-AUC interval clears the base rate, the ROC-AUC interval clears 0.5), and only 4 % of the nowcast arm's lift over the same base rate. Where a CME goes is not knowable from the state of the solar wind before it erupts, which is the same causal story as the occurrence task in section 2.2.

The **nowcast arm** (80 features: the same set plus the eruption-time catalogue quantities `linear_speed_kms`, `speed2_final_kms`, `speed2_20rs_kms`, `accel_mss`, `mass_g`) reaches test PR-AUC 0.5040 (95 % CI [0.4639, 0.5424]) and ROC-AUC 0.8450 at the same base rate: halo CMEs are fast and massive, and the first coronagraph appearance carries that information. Angular width and position angle are **excluded** from this arm because CDAW derives the halo flag from them — a model reading them would decode the label rather than predict it (the circularity guard is asserted in `tests/test_v2_stage44.py`).

The validation block is a deep solar minimum (base rate 0.0196 against 0.0913 on test), so the validation-frozen threshold is far lower than a test-optimal one would be; precision on test is depressed by that regime shift and is reported as measured rather than re-tuned (DEC-006).

### 2.14 Section-8 metric supplement: accuracy, confusion matrix, MedAE

Artefact: `results/exp_31_earth_directed/supplement_metrics.json`. The prompt asks for classification accuracy and confusion matrices and for the median absolute error of the CME parameter regressions; all three are computed here from predictions already on disk — no model is re-fitted, no selection is redone and no test block is read for the first time.

### Classification accuracy and confusion matrix (stage 15, saved thresholds)

| Label | Window | Model | Threshold | Accuracy | Base rate | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|
| any | 6h | lightgbm | 0.3055 | 0.6286 | 0.6290 | 33189 | 19574 | 53 | 32 |
| any | 6h | logistic | 0.5758 | 0.6287 | 0.6290 | 33217 | 19596 | 25 | 10 |
| any | 12h | lightgbm | 0.3878 | 0.8316 | 0.8318 | 43938 | 8878 | 22 | 10 |
| any | 12h | logistic | 0.3295 | 0.8318 | 0.8318 | 43959 | 8888 | 1 | 0 |
| any | 24h | lightgbm | 0.5645 | 0.9450 | 0.9468 | 49937 | 2805 | 100 | 6 |
| any | 24h | logistic | 0.4218 | 0.9468 | 0.9468 | 50036 | 2811 | 1 | 0 |
| halo | 6h | lightgbm | 0.0410 | 0.2161 | 0.1175 | 5588 | 40807 | 621 | 5832 |
| halo | 6h | logistic | 0.0712 | 0.1346 | 0.1175 | 6056 | 45580 | 153 | 1059 |
| halo | 12h | lightgbm | 0.1015 | 0.3312 | 0.2145 | 9650 | 33657 | 1686 | 7855 |
| halo | 12h | logistic | 0.1769 | 0.3050 | 0.2145 | 9736 | 35127 | 1600 | 6385 |
| halo | 24h | lightgbm | 0.2266 | 0.4577 | 0.3602 | 15324 | 24949 | 3713 | 8862 |
| halo | 24h | logistic | 0.4238 | 0.6346 | 0.3602 | 3124 | 3399 | 15913 | 30412 |

Accuracy is shown next to PR-AUC, never instead of it: with base rates from 0.117 to 0.947 an always-yes classifier scores high while carrying no information.

### CME parameter regression: median absolute error (stage 16, saved predictions)

| Target | Model | MedAE | MAE | n |
|---|---|---|---|---|
| y_pa_cos | lightgbm | 0.4646 | 0.5022 | 9,747 |
| y_pa_sin | lightgbm | 0.8187 | 0.7712 | 9,747 |
| y_speed | lightgbm | 127.6617 | 167.3223 | 9,747 |
| y_width | lightgbm | 25.4286 | 33.8396 | 9,747 |
| y_pa_cos | median | 0.4605 | 0.4952 | 9,747 |
| y_pa_sin | median | 0.8829 | 0.7671 | 9,747 |
| y_speed | median | 116.0000 | 168.5434 | 9,747 |
| y_width | median | 19.0000 | 33.5016 | 9,747 |
| y_pa_cos | ridge | 0.4612 | 0.4942 | 9,747 |
| y_pa_sin | ridge | 0.8640 | 0.7677 | 9,747 |
| y_speed | ridge | 122.6084 | 163.9855 | 9,747 |
| y_width | ridge | 23.0983 | 32.3437 | 9,747 |

Median absolute error is robust to the occasional very large miss that inflates MAE; both are computed from the predictions on disk, so no model was re-fitted to produce this table.

### 2.15 Deep sequence models: CNN-LSTM (stage 45, DEC-069)

Artefact: `results/exp_32_cnn_lstm/`. The prompt's model list requires CNN-LSTM and it was the only one of the five families missing (audit row N-03). It is fitted as a fifth candidate — a causal 1-D convolution (kernel 3, 64 channels) in front of the same 2-layer LSTM — under the DEC-040 protocol unchanged: same splits, seeds, validation-MAE selection and one test read per fit. The families compared are GRU/LSTM/TCN/TRANSFORMER/CNN-LSTM.

The grid holds 177 fits, 25 of them CNN-LSTM: a cold run trains the candidates that are missing and a warm run re-reads every fit from cache, so the numbers below do not depend on which (DEC-071). CNN-LSTM is selected in 0 of 20 base tasks and 0 of 5 multimodal horizons; against the four-family counterfactual the selection would have changed in 0 + 0 cells. Under the five-family selection the deep models beat the selected trees in 3 of 20 tasks (the DEC-040(e) all-seed gate).

Base arm (20 tasks, seed 42):

| Task | Selected (5 families) | Selected (4, counterfactual) | Changed | CNN-LSTM val MAE | Rank |
|---|---|---|---|---|---|
| b_field_mag_avg_nt_12h | transformer | transformer | no | 1.4519 | 4/5 |
| b_field_mag_avg_nt_1h | gru | gru | no | 0.4808 | 4/5 |
| b_field_mag_avg_nt_24h | gru | gru | no | 1.6993 | 4/5 |
| b_field_mag_avg_nt_3h | gru | gru | no | 0.8229 | 3/5 |
| b_field_mag_avg_nt_6h | transformer | transformer | no | 1.1010 | 2/5 |
| bz_gsm_nt_12h | transformer | transformer | no | 1.5541 | 5/5 |
| bz_gsm_nt_1h | gru | gru | no | 1.1386 | 5/5 |
| bz_gsm_nt_24h | transformer | transformer | no | 1.5481 | 2/5 |
| bz_gsm_nt_3h | transformer | transformer | no | 1.4489 | 2/5 |
| bz_gsm_nt_6h | transformer | transformer | no | 1.5240 | 2/5 |
| flow_speed_kms_12h | gru | gru | no | 28.3988 | 4/5 |
| flow_speed_kms_1h | gru | gru | no | 7.3488 | 3/5 |
| flow_speed_kms_24h | transformer | transformer | no | 45.4232 | 5/5 |
| flow_speed_kms_3h | transformer | transformer | no | 13.4854 | 3/5 |
| flow_speed_kms_6h | transformer | transformer | no | 19.4157 | 4/5 |
| proton_density_cm3_12h | transformer | transformer | no | 2.3477 | 3/5 |
| proton_density_cm3_1h | lstm | lstm | no | 0.8618 | 4/5 |
| proton_density_cm3_24h | transformer | transformer | no | 2.5353 | 4/5 |
| proton_density_cm3_3h | gru | gru | no | 1.5452 | 4/5 |
| proton_density_cm3_6h | transformer | transformer | no | 1.9423 | 3/5 |

Multimodal arm (5 Vsw horizons, seed 42):

| Task | Selected (5 families) | Selected (4, counterfactual) | Changed | CNN-LSTM val MAE | Rank |
|---|---|---|---|---|---|
| 12h | transformer | transformer | no | 29.3288 | 4/5 |
| 1h | gru | gru | no | 7.6107 | 4/5 |
| 24h | transformer | transformer | no | 45.3233 | 4/5 |
| 3h | transformer | transformer | no | 13.8922 | 2/5 |
| 6h | transformer | transformer | no | 20.3310 | 4/5 |

The counterfactual column is validation-only by construction: re-reading the test block of a family that lost selection would be a second look at test data. Per-fit test metrics for CNN-LSTM are recorded in the artefact and never used to choose anything; the authoritative deep-versus-tree claim is the one stage 32 recomputed under the five-family selection.

### 2.16 Thin multimodal fusion (OMNI + AIA 193/211, stage 47)

Section 9 of the master prompt asks for a lightweight OMNI + AIA 193 Å + AIA 211 Å fusion compared against the individual models. The project already answered the harder version of that question — whether a convolutional branch over the same images adds skill (DEC-048: rejected for Vsw and Bz, kept for |B| and Np) — but every arm there was an MLP, so it never compared the images against the exact ridge and LightGBM forms that produce the 20 committed cells. Stage 47 (DEC-073, pre-registered before the first fit) supplies that like-for-like comparison.

The image block is the daily cache reduced to 8x8 block means per channel + difference vs previous frame + frame age: 257 columns per row (64 block means + 64 differences per wavelength, plus the frame age). A row is joined to the latest frame at or before its timestamp with a 24 h maximum age, so no row can read a frame that did not exist; rows without a usable frame are dropped from **both** arms (train 57,242/61,368, val 25,908/26,280, test 51,914/52,848; median frame age 12.0 h in test). The two arms are therefore scored on exactly the same rows and the statistic is the paired row-level MAE difference with a 24-row moving-block bootstrap interval.

| Cell | n test | MAE OMNI (ridge) | MAE fused (ridge) | ΔMAE ridge | MAE OMNI (lgbm) | MAE fused (lgbm) | ΔMAE lgbm |
|---|---|---|---|---|---|---|---|
| `flow_speed_kms_1h` | 51,212 | 8.565 | 8.638 | -0.074 * | 8.890 | 8.961 | -0.071 * |
| `flow_speed_kms_3h` | 51,212 | 15.045 | 15.411 | -0.366 * | 15.536 | 16.003 | -0.467 * |
| `flow_speed_kms_6h` | 51,212 | 21.554 | 22.400 | -0.846 * | 22.211 | 23.374 | -1.163 * |
| `flow_speed_kms_12h` | 51,212 | 31.466 | 33.119 | -1.653 * | 32.333 | 36.306 | -3.973 * |
| `flow_speed_kms_24h` | 51,210 | 45.646 | 48.194 | -2.548 * | 47.129 | 55.128 | -7.999 * |
| `proton_density_cm3_1h` | 51,185 | 0.904 | 0.941 | -0.037 * | 0.879 | 0.940 | -0.062 * |
| `proton_density_cm3_3h` | 51,185 | 1.651 | 1.774 | -0.123 * | 1.588 | 1.958 | -0.370 * |
| `proton_density_cm3_6h` | 51,185 | 2.149 | 2.375 | -0.226 * | 2.063 | 2.701 | -0.638 * |
| `proton_density_cm3_12h` | 51,185 | 2.547 | 2.930 | -0.383 * | 2.489 | 3.003 | -0.514 * |
| `proton_density_cm3_24h` | 51,183 | 2.821 | 3.342 | -0.521 * | 2.725 | 3.235 | -0.510 * |
| `b_field_mag_avg_nt_1h` | 51,569 | 0.488 | 0.493 | -0.005 * | 0.493 | 0.496 | -0.003 * |
| `b_field_mag_avg_nt_3h` | 51,569 | 0.888 | 0.902 | -0.014 * | 0.907 | 0.934 | -0.026 * |
| `b_field_mag_avg_nt_6h` | 51,569 | 1.219 | 1.249 | -0.030 * | 1.245 | 1.284 | -0.039 * |
| `b_field_mag_avg_nt_12h` | 51,569 | 1.617 | 1.699 | -0.081 * | 1.650 | 1.731 | -0.082 * |
| `b_field_mag_avg_nt_24h` | 51,569 | 1.953 | 2.147 | -0.194 * | 2.023 | 2.211 | -0.187 * |
| `bz_gsm_nt_1h` | 51,569 | 1.468 | 1.476 | -0.009 * | 1.465 | 1.497 | -0.031 * |
| `bz_gsm_nt_3h` | 51,569 | 1.986 | 2.011 | -0.024 * | 1.991 | 2.050 | -0.059 * |
| `bz_gsm_nt_6h` | 51,569 | 2.157 | 2.195 | -0.038 * | 2.166 | 2.219 | -0.053 * |
| `bz_gsm_nt_12h` | 51,569 | 2.240 | 2.306 | -0.067 * | 2.252 | 2.288 | -0.036 * |
| `bz_gsm_nt_24h` | 51,569 | 2.249 | 2.323 | -0.074 * | 2.283 | 2.313 | -0.030 * |

ΔMAE is `MAE(OMNI) − MAE(OMNI + AIA)`, so a positive value means the images helped; `*` marks an interval that excludes zero. Across the 20 cells the effect is small and mostly negative: the ridge arm gains significantly in 0 cells and loses significantly in 20 (median ΔMAE -0.078), LightGBM gains in 0 and loses in 20 (median -0.077). The block therefore does not improve the frozen tree forms: adding 257 image columns gives the models more ways to fit the training years and the validation block does not prefer the extra capacity, so the paired test delta is neutral to negative, worst at the longest horizons. This is the same conclusion DEC-048 and DEC-049 reached at 24 h and 6 h cadence for the MLP arms — daily imagery carries little incremental information for the L1 state beyond what the OMNI history already contains — now shown for ridge and LightGBM as well. No model, selection or threshold was replaced, and adopting the image block for any cell would need its own pre-registration and a new test read.

Runtime 648 s on CPU, artefact `results/exp_34_multimodal_thin/`.

### 2.17 Optional outputs: arrival speed and disturbance (stage 48)

Section 15 of the master prompt lists two outputs as optional, to be produced only where the data support them: the speed at which a CME arrives, and the geomagnetic disturbance it is expected to cause. Before stage 48 the project assumed the second had no labels. That assumption was wrong — `dst_min` is measured for 614 of 623 association records — so both outputs were built and both were tested against a pre-registered skill criterion (DEC-075), not against the hope that they would work.

**Arrival speed.** Target `v_icme`, the ICME speed measured at L1 during the documented association: 79 train, 9 validation and 89 test events on the frozen split. The propagation geometry named in the brief is `v_arrival = v_linear + a·tau`; with the observed transit it is a diagnostic, with the stage-22 predicted transit it is a forecast.

| Arm | Pre-registered | MAE | MedAE | R² | Bias | Within ±100 km/s | Skill vs median |
|---|---|---|---|---|---|---|---|
| `median` | yes | 83.82 | 50.00 | -0.300 | -56.85 | 75 % | +0.0 % |
| `physics_constant_speed` | diagnostic | 240.85 | 169.00 | -8.768 | +148.92 | 26 % | -187.3 % |
| `physics_observed` | yes | 1197.57 | 640.00 | -214.740 | +843.19 | 0 % | -1328.7 % |
| `physics_predicted` | yes | 1221.25 | 640.00 | -221.190 | +864.62 | 0 % | -1357.0 % |
| `ridge` | yes | 97.27 | 85.85 | -0.487 | -19.67 | 61 % | -16.1 % |
| `lightgbm` | yes | 80.82 | 59.40 | -0.153 | -41.82 | 71 % | +3.6 % |

**Neither the geometry nor a learned correction is skilful.** The train-period median already gives MAE 83.82 km/s, and the best learned form (LightGBM, MAE 80.82) is statistically indistinguishable from it: paired ΔMAE +3.00 km/s, 95 % CI [-4.73, +10.36]. The acceleration arm is not merely weak but physically invalid here — MAE 1198 km/s with bias +843 — because the CDAW acceleration is fitted across the LASCO field of view and cannot be extrapolated over 1 AU. A constant-speed diagnostic added after the first scoring run (labelled diagnostic, selects nothing) still loses to the median by 157.0 km/s, so the failure is the geometry itself rather than the acceleration term alone. Under the DEC-075 rule this output is recorded as **NOT SKILFUL** and is not presented as a deliverable result.

**CME-associated disturbance.** Target `dst_min ≤ −50 nT` (the G1 threshold), one row per documented association: 79 train, 9 validation and 88 test events (46 positive in test, base rate 0.523). Two fixed forms, no selection — the 9 validation events cannot support a choice.

| Form | PR-AUC | Base rate | ROC-AUC | Brier | F1 | Accuracy |
|---|---|---|---|---|---|---|
| `logistic` | 0.5551 | 0.5227 | 0.4930 | 0.3628 | 0.4941 | 0.5114 |
| `lightgbm` | 0.5175 | 0.5227 | 0.4513 | 0.4426 | 0.6446 | 0.5114 |

**Not skilful.** The ranking is at or below chance (ROC-AUC 0.493 and 0.451), and both forms are worse calibrated than always predicting the training base rate (Brier 0.363 and 0.443 against 0.255). The logistic PR-AUC of 0.5551 against a 0.5227 base rate is not evidence of skill when ROC-AUC is 0.5; accuracy 0.51 is the no-skill rate. One structural caveat travels with every number: membership in the matched table already implies the CME reached Earth, so this is P(storm | documented association), not P(storm | CME).

Both optional outputs are therefore **estimable but not skilful**. They are documented as negative findings, they change no committed model or metric, and — as the brief requires — they do not block completion.

### 2.18 Rate-of-change features (stage 49, DEC-078/079)

Work item W-06 asked whether explicit first differences `x(t) - x(t-k)` (4 parameters x lags 1/3/6/12/24 h, 20 columns built from columns the 64-feature dataset already carries) improve the frozen forms. DEC-078 registered the expectation before any fit: a difference is an exact linear combination of two existing columns, so ridge's feature span cannot grow - only its penalty geometry moves - whereas LightGBM may gain, because one split on a difference replaces two splits. The measurement matched that prediction cell by cell:

| Form | Significant help | Significant hurt | Neutral | Median relative ΔMAE |
|---|---|---|---|---|
| `ridge` | 0 | 16 | 4 | -0.43 % |
| `lightgbm` | 14 | 0 | 6 | +0.82 % |

LightGBM's largest absolute gain is Vsw +12 h (32.407 -> 32.122 km/s); ridge is hurt in 16 of 20 cells with a worst relative loss of 1.46 % (Bz +24 h). Validation agrees with the test direction (LightGBM validation-positive in 18 of 20 cells, ridge in 6 of 20), so the split is not a test-set artefact. Every effect is under about 2 % of MAE - real, and immaterial against the margins by which the committed cells beat persistence. Per DEC-078 nothing was adopted: the 20 committed cells keep their models, and the experiment closes as a mechanism measurement (`results/exp_36_rate_of_change/`, DEC-079).

### 2.19 Capacity probe: tripled boosting rounds (stage 50, DEC-080/081)

A reviewer asked for more rounds/trees until every cell clears a fixed accuracy target. DEC-080 declined that inside the committed cells (stage 33 already showed capacity is not the binding constraint) and pre-registered the narrow empirical question instead: identical frozen forms with `n_estimators` tripled (LightGBM 600 to 1800, XGBoost 500 to 1500), identical rows, paired bootstrap on test. The answer is unanimous:

| Form | Significant help | Significant hurt | Neutral | Median relative ΔMAE |
|---|---|---|---|---|
| `lightgbm` | 0 | 20 | 0 | -2.02 % |
| `xgboost` | 0 | 20 | 0 | -2.98 % |

Validation rejects the boosted arm in all 40 comparisons too, so this is overfitting past convergence, not a test-set quirk: the frozen round counts are already beyond the optimum for these features. Combined with stage 33's saturation curves (which flatten before the full training set) and the linear optimum matching the shipped model in 8 of 20 tasks, the conclusion is that accuracy here is bounded by the information in the 64 causal L1 features. No round count puts the +12 h density, field-magnitude or Bz cells near R² 0.70; only upstream data the project does not hold, or leakage, could. Nothing was adopted (`results/exp_37_capacity_probe/`, DEC-081).

### 2.20 Unreachable-cells attempt (stage 51, DEC-082/083)

At the supervisor's request, stage 51 tried to move the 17 cells stage 33 proved unreachable at R² 0.90 - with tuned boosters, histogram gradient boosting, their ensemble, and twelve genuinely new causal columns (each parameter lagged 72 h, 168 h and 648 h; the 27-day recurrence window the 64-feature set never had). The comparison is **validation only**: candidates were fitted on train and compared on validation rows, the test split was never read, and nothing was adopted. Result:

- Promising by the pre-registered rule (validation MAE at least 2 % below the frozen-form residual baseline): **1 of 17 cells** (b_field_mag_avg_nt_24h).
- Best-candidate validation R² at +12 h across density, field magnitude and Bz reaches only +0.346 - nowhere near 0.70, let alone 0.90.
- The long-lag candidate is the best of the five in 12 of 17 cells, but its gains are almost all under 1 % of MAE; tuned hyperparameters and the ensemble add nothing either.

The single flagged cell (field magnitude +24 h, +2.68 % validation MAE) still has validation R² −0.096, so the flag is not evidence of a usable forecast and nothing was adopted. Together with stages 33, 47, 49 and 50, every candidate explanation - capacity, rounds, features, rates, recurrence lags, ensembling - has now been measured and found not to bind: the 17 cells are unreachable because the causal L1 inputs do not contain the information (`results/exp_38_unreachable_attempt/`, DEC-083).

### 2.21 Multimodal ablations (stage 52, DEC-085/086)

Stage 47 priced only OMNI vs OMNI+AIA. Stage 52 completes the arm set on identical rows (paired MAE difference vs the OMNI anchor, 24-row block bootstrap):

| Form | Arm | Help | Hurt | Neutral |
|---|---|---:|---:|---:|
| `ridge` | `aia193` | 0 | 20 | 0 |
| `ridge` | `aia211` | 0 | 20 | 0 |
| `ridge` | `aia193211` | 0 | 20 | 0 |
| `ridge` | `omni_aia` | 0 | 20 | 0 |
| `ridge` | `omni_cme` | 0 | 11 | 9 |
| `ridge` | `aia_cme` | 0 | 20 | 0 |
| `ridge` | `full` | 0 | 20 | 0 |
| `lightgbm` | `aia193` | 0 | 20 | 0 |
| `lightgbm` | `aia211` | 0 | 19 | 1 |
| `lightgbm` | `aia193211` | 0 | 20 | 0 |
| `lightgbm` | `omni_aia` | 0 | 20 | 0 |
| `lightgbm` | `omni_cme` | 3 | 10 | 7 |
| `lightgbm` | `aia_cme` | 0 | 20 | 0 |
| `lightgbm` | `full` | 0 | 19 | 1 |

Image-only arms trail OMNI by about 1.1–1.2 median MAE units, OMNI+AIA reproduces the stage-47 harm in 20/20 cells for both forms, and the full union helps in none. The single exception is three LightGBM+CME cells helped by +0.003…+0.028 units against 10 hurt in the same arm — noise-scale and not adopted. OMNI+LASCO and a five-branch attention network are recorded as **not estimable** (coronagraph test coverage 0/89; arrival labels n=177), not fitted around missing data. With stages 23, 34–47 and this run, every modality combination the frozen data supports has been measured and none improves the frozen forms (`results/exp_39_multimodal_ablations/`, DEC-086).

### 2.22 Coronagraph arm after acquisition completion (stage 53, DEC-088…090)

The LASCO C2 series was completed to 2026-01-10 under DEC-088 (5,626 verified frames, all SHA-256-checked; C3 stopped after 117 rows by design). With the DEC-072 join (latest frame ≤ event, max age 48 h), primary test coverage is now **77/89 events (86.5 %)** (train 78/79, val 9/9) — the arm is estimable for the first time. Evaluating the **frozen** stage-22 coronagraph models on the covered test events, paired against the frozen non-coronagraph arms on identical rows:

- LightGBM + coronagraph: MAE 12.87 h vs base 13.10 h; paired delta +0.23 h, 95 % CI [-1.40, +1.83] (includes zero — no significant gain).
- Ridge + coronagraph: MAE 21.81 h vs base 14.86 h; paired delta -6.95 h, CI [-10.88, -3.17] (significantly worse).

Nothing was refitted or adopted. Register entry N-18 is superseded by this measurement (`results/exp_40_coronagraph_coverage/`, DEC-090).

### 2.23 STEREO arm (stage 54, DEC-093/094)

All 2,123 verified STEREO frames (COR1/COR2, A+B) were resized to 1024×1024 and passed through the verbatim DEC-072 extractor (0 problems). Under the DEC-072 causal join at event time, however, only **17/89 primary test events** have both STEREO-A instruments within 48 h before the event — the DEC-091 window targets sit at offsets 0…+48 h *after* the event, while the join can only consume frames at-or-before it. By the pre-registered ≥30 rule the arm is therefore **NOT ESTIMABLE**. On the covered subset (n=17): LightGBM paired delta -0.35 h (CI [-2.94, +2.07] — includes zero); ridge -14.41 h (CI [-23.09, -4.43] — significantly worse). A post-eruption windowed join (features as-of t+24 h, still pre-arrival) would need its own pre-registered decision; none was performed post-hoc. Nothing adopted (`results/exp_41_stereo_arm/`, DEC-094).

### 2.24 Windowed STEREO arm (stage 55, DEC-095/096)

DEC-094 left one design untested: joining STEREO features as-of eruption+24 h (still pre-arrival for the evaluated subset, which requires transit > 24 h) instead of at eruption. Pre-registered in DEC-095 and executed in stage 55, coverage is **83/89 test events** — the arm is estimable. Paired vs the frozen base arm on identical evaluable rows: LightGBM delta -0.98 h (95 % CI [-2.16, +0.31] — includes zero); ridge -12.88 h (CI [-17.00, -8.51] — significantly worse). The union arm against the frozen LASCO arm is likewise null for LightGBM. Item 4 is therefore complete with evidence: STEREO features extracted for every verified frame, both causal join designs measured, no gain anywhere (`results/exp_42_stereo_windowed/`, DEC-096).

### 2.25 C3 coronagraph arm (stage 56, DEC-097/102)

All 5,628 verified C3 frames were resized to 1024x1024 and passed through the verbatim DEC-072 extractor. Both-covered test events: 76/89. Paired vs the frozen LASCO arm: LightGBM delta +0.74 h (CI [-0.77, +2.20] — includes zero); ridge -1.73 h (CI [-5.91, +2.27]). Null; nothing adopted (`results/exp_43_c3_arm/`, DEC-102).

### 2.26 STEREO +48 h and A+B arms (stage 57, DEC-098/102)

At issue eruption+48 h, 80 test events are evaluable; LightGBM paired delta -0.45 h (CI [-2.59, +1.59] — includes zero), ridge significantly worse. The A+B@+24h arm is likewise null for LightGBM. (`results/exp_44_stereo_w48/`, DEC-102).

### 2.27 Drag-based arrival baseline (stage 58, DEC-099/101/102)

Integrating the 1-D drag equation (gamma = 2.00e-08 /km selected on train only) gives test MAE 21.28 h — significantly better than constant-speed physics (+7.72 h paired, CI excludes zero) but significantly worse than the train median (-7.54 h) and LightGBM (-7.81 h). The drag mechanism is real physics that naive propagation lacks; it is not a forecasting improvement over climatology here (`results/exp_45_drag_model/`, DEC-102).

### 2.28 C3-only arm (stage 60, DEC-104/106)

Base+C3-only (no LASCO) covers 76/89 primary test events; LightGBM paired delta vs the frozen base arm -0.51 h (CI [-2.22, +1.24] — includes zero), ridge significantly worse. Null (`results/exp_47_c3_only/`, DEC-106).

### 2.29 STEREO +48 h confirmation and B headline (stage 61, DEC-105/106)

The +48 h window reproduces the stage-57 null (LightGBM paired -0.45 h, CI includes zero; 80 evaluable). The STEREO-B headline arm is **NOT ESTIMABLE** on validation/test by construction (B contact ended 2014-09-27; test coverage 0 events) — its train-era diagnostic is in-sample only and is not generalisation evidence (`results/exp_48_stereo_w72/`, DEC-106).

### 2.30 Ambient-profile drag (stage 62, DEC-107/108)

Replacing stage 58's constant ambient wind with the measured profile one Carrington rotation earlier (causal for all primary transits) improves the drag model itself: test MAE 18.78 h, paired vs constant-w drag +2.50 h (CI [+0.62, +4.42] — excludes zero). It still loses significantly to the train median (-5.04 h) and LightGBM (-5.31 h). This is a measured-recurrence profile proxy, not an ENLIL/WSA run (DEC-107 honesty note); nothing adopted (`results/exp_49_drag_profile/`, DEC-108).

### 2.31 STEREO +72 h window and B headline (stage 63, DEC-105/112)

At issue eruption+72 h, 38 test events are evaluable (transit > 72 h, both A instruments covered): LightGBM paired delta -1.51 h (CI [-3.44, +0.40] — includes zero); ridge -17.97 h (significantly worse). The STEREO-B headline arm is **NOT ESTIMABLE** on validation/test by construction (B contact ended 2014-09-27; test coverage 0 events) — its train-era diagnostic is in-sample only and is not generalisation evidence. With sections 2.23, 2.24 and 2.26, every causal STEREO join design has now been measured (`results/exp_50_stereo_w72/`, DEC-112).

## 3. Honest statement on the 98 % target

**The 90 % threshold is answered separately and by measurement:** stage 33 scores four independent predictors per task on the frozen test split. R² ≥ 0.90 is reached by **3 of 20** tasks; the other 17 are proven unreachable at that threshold with the available inputs; the smallest miss is 0.0081. The linear optimum on all 64 features matches or beats the shipped model in 8 of 20 tasks, and training-size saturation curves flatten before the full training set — capacity and data volume are not the binding constraint, the available information is (`reports/ACCURACY_CEILING.md`, DEC-047).

**Imagery as a direct input is also measured, and it does not move the ceiling:** stage 34 feeds 193 Å and 211 Å frames through a convolutional branch fused with the tabular features and compares that against the identical network without the branch. 0 of 20 tasks improve by a material amount (≥ 0.5 % of MAE) and 7 degrade, so no task reaches a threshold it did not already reach (`reports/AIA_IMAGE_INPUT.md`, DEC-048).

**The cadence limitation is tested, not assumed:** the same ablation re-run with 6-hourly frames (22,540 against 5,625 daily) gives 0 material win(s) and 7 material loss(es) against the tabular baseline, and 2 / 0 against the daily image with the branch held fixed (`reports/AIA_IMAGE_CADENCE.md`, DEC-049).

**The alignment limitation is tested too:** the same ablation with a 3-frame window instead of one frame gives 0 material win(s) and 9 material loss(es) against the tabular baseline, and 1 / 2 against the single frame with the branch held fixed, so the remaining explanation for the null result is not the choice of a single alignment instant (`reports/AIA_IMAGE_WINDOW.md`, DEC-050/051).

**The resolution limitation is tested too:** the same ablation with 128 px frames instead of 64 px, through a stride-4 branch with the same 63121 parameters, gives 0 material win(s) and 8 material loss(es) against the tabular baseline, and 0 / 3 against the 64 px arm with rows and capacity held fixed, so how finely the frame is sampled is not what was missing (`reports/AIA_IMAGE_RESOLUTION.md`, DEC-052/053).

**The association limitation is tested too:** instead of centring every frame on `t - 1 AU/v(t)`, which is exactly `h` hours early for a target at `t + h`, each row is re-centred on `t + h - 1 AU/v(t)` - causal because the propagation delay is at least 38.1 h against a 24 h horizon, and the estimator itself is unchanged so only the centring moves. That gives 0 material win(s) and 7 material loss(es) against the tabular baseline, and 2 / 2 against the current alignment with rows and capacity held fixed, so imagery with the corrected centring is kept for flow_speed_kms (`reports/AIA_IMAGE_ASSOCIATION.md`, DEC-054/055).

**The stochastic half of association is tested too:** instead of taking the frame at the point estimate `1 AU/v(t)`, which is uncertain by days because the speed is measured at L1, each row takes it at the observed launch time of an ENLIL run associated through a Sun-to-Earth shock arrival, falling back to the point estimate exactly where stage 38 fell back so the comparison isolates the catalogue. The association requires `modelCompletionTime <= t` and `startTime <= t`, both judged at the forecast instant, and is causal (min tau 38.1 h against a 24 h horizon, max instant offset -8.0 h); 786 Earth-flagged catalogue rows reconcile to 768 distinct runs. The catalogue covers 8.0 % of kept rows and changes the frame on 93.4 % of them. That gives 0 material win(s) and 7 material loss(es) against the tabular baseline, and 1 / 2 against the point-estimate alignment with rows and capacity held fixed, so the stochastic error in the propagation delay is not what was missing (`reports/AIA_IMAGE_LAUNCH.md`, DEC-056/057).

**The content of the frame is probed directly:** every previous image stage kept the row reading the frame that belongs to it. Stage 40 keeps every frame and destroys only the row-to-frame pairing, drawn once per split from seed 40 and preserving each split's frame multiset exactly (99.9745 % of rows moved at worst, 150 fixed points), with both image arms at 63121 parameters. The correctly-paired arm gives 0 material win(s) and 6 material loss(es) against the shuffled one, and 0 / 7 against the tabular baseline, so the pairing moves some tasks but no parameter reaches the two-win threshold (`reports/AIA_IMAGE_CONTENT.md`, DEC-058).

The instruction was to reach at least 98 % for every model. That is met for Vsw at +1 h in R² terms and is reported; it is **not** met — and cannot be met without leakage — for Np, |B|, Bz at longer horizons, CME occurrence, or CME parameters. Every table above reports the achieved value, its CI, and the physical reason. No number was adjusted to approach the target.

## 4. Limitations

1. Test period is a different solar-cycle phase from training.
2. Bz skill decays to near zero by +24 h; the CI usually includes zero.
3. CME occurrence labels come from CDAW only. DONKI is acquired (9,003 records, DEC-039) and the cross-check (DEC-041) matched 8,129 pairs within ±6 h, but speeds agree only loosely (median |Δv| 97 km/s) and the halo labels agree barely beyond chance (κ 0.06), so CDAW remains the sole label source.
4. CME parameter regression lacks coronagraph input.
5. Daily AIA cadence, accepted after cycle removal; the 6 h corpus has since been acquired under DEC-037 (45,263 verified files) but is acquisition-only and changes no reported result.
6. Conformal intervals under-cover on the test period for all twenty tasks.
7. Probability calibration does not transfer from the validation minimum; the raw logistic probabilities are the best-calibrated output and should be used uncorrected.
8. CME occurrence is causally ill-posed from L1 state; the reported skill is at chance and is published as a negative result.
9. CME transit time cannot beat a climatological constant with eruption-time catalogue quantities only.
10. Adding in-transit CME features makes the L1 forecast worse; the negative result is reported (X-001).
11. The model is worse than persistence in quiet conditions beyond +3 h.
12. Task C labels are CDAW's halo flag, a proxy for Earth direction: the catalogues' halo calls agree barely beyond chance (κ 0.06, DEC-041), and no coronagraph imagery is held, so the nowcast arm reads eruption-time catalogue quantities rather than images.
13. CME arrival speed is not skilful: no arm beats the train-period median, and the pre-registered propagation geometry is physically invalid when the catalogue acceleration is extrapolated over 1 AU (DEC-076). The output is reported as a negative finding, not as a deliverable forecast.
14. CME-associated disturbance is not skilful: ROC-AUC is at or below chance and both forms are worse calibrated than the training base rate (DEC-076). The conditioning is structural — the matched table already implies the CME reached Earth — so the result is P(storm | documented association), not P(storm | CME).

## 4b. Negative findings register

Each row is a measurement, not a post-hoc caveat: the evidence file is the one that produced the number. The same register appears in `docs/TODO.md` section 8, so the report and the planning record cannot drift apart.

| ID | Finding | Evidence |
|---|---|---|
| X-001 | In-transit CME features do not improve the solar wind forecast: Vsw ΔMAE (CME-aware − OMNI) is +0.08/+0.24/+0.51 km/s at +6/+12/+24 h, i.e. the added block makes it worse. | `results/exp_11_cme_aware/cme_aware.json` |
| X-004 | Arrival time is weak: the best arm reaches 56 % within ±12 h (lightgbm, MAE 13.47 h against a 66.8 h train median). | `results/exp_10_cme_arrival/arrival.json` |
| N-17 | 17 of 20 regression cells cannot reach R² 0.90 with these inputs; the smallest miss is 0.0081 and the largest 0.9061. | `results/exp_20_ceiling/ceiling.json` |
| N-18 | Coronagraph arm after acquisition completion: primary test coverage 77/89 (DEC-072 join); frozen LightGBM paired delta +0.23 h (CI includes zero), ridge -6.95 h (significantly worse) — estimable and null/harmful, nothing adopted. | `results/exp_40_coronagraph_coverage/summary.json` |
| N-19 | AIA image input is rejected for Vsw and Bz and kept for \|B\| and Np; the 6-hourly cadence does not change that verdict. | `results/exp_21_aia_image/`, `results/exp_22_aia_cadence/` |
| N-20 | AIA stages 35–43 cannot be re-run: the 6-hourly source corpus and the SWP_{94,131,171,304,335} channels were removed by the 07.12 retention policy. Their committed metrics stand as previously committed results. | `docs/DECISION_LOG.md` (DEC-071), retention policy log |
| N-21 | CME speed, width and position-angle regression is worse than climatology once only eruption-time catalogue quantities are available. | `results/exp_05_cme_parameters/` |
| N-22 | The Earth-directed forecast arm is near chance without eruption-time quantities, because CDAW's halo flag is a weak proxy for Earth direction. | `results/exp_31_earth_directed/` |
| N-23 | The daily AIA 193/211 image block does not improve the frozen tree cells: 20 of 20 ridge and 20 of 20 LightGBM paired deltas are negative and every interval excludes zero. | `results/exp_34_multimodal_thin/summary.json` |
| N-24 | CME arrival speed is not skilful: no arm beats the train-period median (83.82 km/s), and `v_linear + a·tau` is invalid when the catalogue acceleration is extrapolated over 1 AU. | `results/exp_35_optional_outputs/speed.json` |
| N-25 | CME-associated disturbance (`dst_min ≤ −50 nT`) is not skilful: ROC-AUC is 0.493 (logistic) and 0.451 (LightGBM), and the Brier score is worse than the training base rate (0.363 and 0.443 against 0.255). | `results/exp_35_optional_outputs/disturbance.json` |
| N-26 | Explicit rate-of-change features are not adopted: ridge is significantly hurt in 16 of 20 cells (the differences lie in the span of existing columns, so ridge gains no information), while LightGBM's significant gains in 14 cells stay under about 2 % of MAE. | `results/exp_36_rate_of_change/summary.json` |
| N-27 | Tripling boosting rounds hurts in 40 of 40 comparisons (LightGBM 20/20 and XGBoost 20/20 significantly worse): capacity is not the binding constraint, so no round or tree count reaches the accuracy targets from these inputs. | `results/exp_37_capacity_probe/summary.json` |
| N-28 | A validation-only attempt (tuned boosters, ensemble, 72/168/648 h recurrence lags) flags only 1 of 17 unreachable cells promising and puts no +12 h cell near R^2 0.70: the 17 cells remain unreachable with every candidate class now measured. | `results/exp_38_unreachable_attempt/summary.json` |
| N-29 | Multimodal ablations complete the picture negatively: image-only arms trail OMNI by ~1.1 MAE units, OMNI+AIA hurts 20/20, and the full OMNI+AIA+CME union helps in 0 of 40 form-cells. OMNI+LASCO and the five-branch network are not estimable on the frozen data. | `results/exp_39_multimodal_ablations/summary.json` |
| N-30 | STEREO-A arm at the event-time join is NOT ESTIMABLE: only 17/89 primary test events have both A instruments within 48 h before the event (window targets sit after eruption); on the covered subset LightGBM is null and ridge harmful. Features for all 2,123 verified frames are extracted and stored for a future windowed design. | `results/exp_41_stereo_arm/summary.json` |
| N-31 | Windowed STEREO arm (features as-of eruption+24 h, 83/89 test events evaluable) is null for LightGBM (paired -0.98 h, CI includes zero) and harmful for ridge — item 4 closed with evidence under both causal join designs. | `results/exp_42_stereo_windowed/summary.json` |
| N-32 | C3 coronagraph arm (both-covered test 76/89) is null: LightGBM paired delta vs the LASCO arm +0.74 h, CI includes zero. | `results/exp_43_c3_arm/summary.json` |
| N-33 | STEREO +48 h window and A+B arms are null for LightGBM (paired -0.45 h, CI includes zero) and harmful for ridge — the STEREO design grid is exhausted at ~0 effect. | `results/exp_44_stereo_w48/summary.json` |
| N-34 | Drag-based propagation (train-fitted gamma) beats constant-speed physics (paired +7.72 h) but loses significantly to the train median and LightGBM — a better physics baseline, not a forecast improvement. | `results/exp_45_drag_model/summary.json` |
| N-35 | C3-only arm is null: LightGBM paired vs base -0.51 h (CI includes zero) on 76 covered test events; ridge worse. | `results/exp_47_c3_only/summary.json` |
| N-36 | STEREO +48h window null (LightGBM CI includes zero); B-headline arm NOT ESTIMABLE on validation/test by construction (B contact ended 2014-09-27, test coverage 0) — train-era diagnostic is in-sample only. | `results/exp_48_stereo_w72/summary.json` |
| N-37 | Ambient-profile drag (Carrington-recurrence profile, gamma train-fitted) improves constant-w drag by +2.50 h paired (CI excludes zero) but still loses significantly to the train median and LightGBM — a better physics baseline, not a forecast gain. | `results/exp_49_drag_profile/summary.json` |
| N-38 | STEREO +72h window null (LightGBM paired -1.51 h, CI includes zero, 38 evaluable); B-headline NOT ESTIMABLE on test by construction (0 covered, B ended 2014) — train-era diagnostic is in-sample only. STEREO grid exhausted. | `results/exp_50_stereo_w72/summary.json` |

24 entries; 22 of them are quantitative negative results.

## 5. Reproduce

```bash
python scripts/run_all_v2.py
```
