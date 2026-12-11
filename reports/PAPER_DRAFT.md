# Forecasting Near-Earth Solar Wind Parameters and Coronal Mass Ejection Occurrence from L1 Observations: A Leakage-Controlled Benchmark

**Supervisor-approved for circulation 2026-12-11 (DEC-109) — generated from verified artefacts.**

## Abstract

We benchmark direct multi-horizon forecasts of solar wind speed, proton density, field magnitude and Bz at +1 to +24 h on 140,496 hourly OMNI records (2010–2026) under a strictly chronological split with a per-horizon embargo. Against persistence, the selected gradient-boosted model improves +1 h speed MAE by 2.5% (MAE 8.40 km/s, 95% CI [8.23, 8.57]). A CME-occurrence classifier is reported with PR-AUC and calibration rather than accuracy because the event is common and imbalanced scoring would be misleading. Negative results are reported in full: in-transit CME features do not improve the 6–24 h forecast, CME transit times are no better than a climatological constant once eruption-time catalogue quantities are the only inputs, a daily AIA image block does not improve the frozen tree forms, and neither arrival speed nor CME-associated disturbance is skilful. All code, splits and artefacts are released with a single reproduce command.

## I. Introduction

Near-Earth solar wind conditions control geomagnetic activity. Operational forecasting at horizons of hours is dominated by persistence and by empirical relations, and machine-learning claims are frequently weakened by leakage, unstated baselines, or accuracy reported on imbalanced targets [8].
This work contributes a leakage-controlled benchmark with explicit baselines, calibrated uncertainty, and a documented claim ledger.

## II. Data

OMNI hourly data span 2010-01-01 to 2026-01-10. Splits are chronological: 61,368 training hours, 26,280 validation hours, 52,848 test hours, with a purge of `max(horizon)` rows at each boundary so that no target crosses a split.
CME events come from the CDAW catalogue; Richardson–Cane associations provide arrival labels for the Tier-2 task.

## III. Methods

Inputs are 64 causal features: instantaneous L1 state, lags to 48 h, trailing 6/12/24 h moments, and calendar encodings. The forecast issue time is the row timestamp *t*: only observations at or before *t* enter the features, and the target is the value at *t+h* (event tasks: eruption/window start as defined per task). Geomagnetic indices are excluded because they are responses, not drivers [7]; an ablation quantifies the apparent gain they would produce.
Baselines are persistence, 27-day recurrence, monthly–diurnal climatology, Ridge and SVR. Models are Random Forest, XGBoost and LightGBM, selected per task on validation MAE only.
Two target forms are fitted for every task: the level `y(t+h)` and the residual `y(t+h) - y(t)`. The residual form starts from persistence and learns only the departure from it, which is what a tree ensemble can represent; the level form has to reproduce persistence implicitly and underperforms it at +1 h. The better form is chosen on validation, never on test.

## IV. Results

### A. Solar wind regression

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

### B. CME occurrence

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

The occurrence task is reported for completeness but is **causally ill-posed from L1 data alone**: a CME is launched at the Sun before any L1 signature exists, so the in-situ state at time *t* cannot contain information about a launch whose ejecta arrive later. The measured ROC-AUC (0.560 for the 24 h halo task, chance = 0.5) confirms this. The classifier therefore performs at the climatological base rate, and the `any` label shows the same effect more starkly because its base rate is 0.63–0.95. This is a negative result about the input data, not a tuning failure, and predicting launches requires disc coronagraph imagery rather than L1 plasma.

### C. CME parameters

| Target | Selected | Val MAE | Test MAE | Test MAE 95% CI | Test R² | n |
|---|---|---|---|---|---|---|
| y_speed | ridge | 108.7843 | 163.9855 | n/a | -0.0488 | 9,747 |
| y_width | median | 21.6816 | 33.5016 | n/a | -0.2457 | 9,747 |
| y_pa_sin | ridge | 0.8515 | 0.7677 | n/a | -0.0252 | 9,747 |
| y_pa_cos | median | 0.3516 | 0.4952 | n/a | -0.0288 | 9,747 |

These regressions are an **attribution baseline**, not an operational nowcast: coronagraph frames were acquired and evaluated separately (research report sections 2.22/2.25) but are not inputs here, so the quantity that actually determines CME speed and width is absent from these regressions. Negative test R² is the honest outcome and shows that pre-event L1 state carries no usable information about CME geometry. Catalogue label uncertainty is real: CDAW and DONKI halo calls agree barely beyond chance (kappa 0.06 at the 60-degree half-angle, DEC-041), so halo-based labels carry documented uncertainty and neither catalogue is treated as ground truth.

### D. Uncertainty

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

Split-conformal intervals fitted on the validation block under-cover the test period for all twenty tasks, with the largest shortfall for Bz, because the residual scale changes across the solar-cycle boundary. The intervals are reported as measured and are not widened after the fact.

### E. CME transit time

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

Transit time is causally well-posed once the CME has been observed, so it is a fair test of whether eruption-time catalogue quantities carry usable timing information. They barely do: constant-speed propagation is markedly worse than a climatological constant (MAE 29.0 h vs 13.7 h), and the learned models land at 13.5–14.9 h without beating that constant. Selecting a model on nine validation events would be noise, so the four forms were fixed a priori and all are reported (DEC-027).

### E-b. Optional outputs: arrival speed and disturbance

The brief lists two further outputs as optional. Both have labels, so both were tested against a pre-registered skill criterion (DEC-075) and both failed it (DEC-076). Arrival speed (`v_icme`) is not predictable at this information level: the train-period median gives 83.8 km/s MAE and the best learned form is statistically indistinguishable from it, while the propagation geometry `v_linear + a·tau` is invalid because the catalogue acceleration is measured across the LASCO field of view and cannot be extrapolated over 1 AU. Disturbance (`dst_min ≤ −50 nT`) ranks at or below chance (ROC-AUC 0.45–0.49) and is worse calibrated than the base rate. Neither is reported as a deliverable forecast.

### F. CME-aware solar wind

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

Five causal in-transit CME features (count, halo count, and the time, speed and width of the next halo CME) are added to the L1 state and compared on identical rows with a paired moving-block bootstrap. ΔMAE is defined as `MAE(+CME) − MAE(OMNI)`, so positive means worse. Every speed horizon is positive, with mean degradation growing from +0.08 to +0.51 km/s between +6 h and +24 h, and the loss is significant on all three seeds at +12 h and two of three at +24 h. The negative result is expected once the transit error (~13 h) is compared with the horizon, and it rejects the blocked claim X-001 rather than leaving it open.

### G. Stability and regime dependence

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

Re-fitting the selected models at seeds 7 and 2024 leaves the Vsw test MAE unchanged to within 0.12 km/s on identical rows, so the headline does not depend on one seed. Skill is not uniform across the activity distribution: the model beats persistence in disturbed and storm conditions but is worse than persistence in quiet conditions beyond +3 h. This is stated because a quiet-time user is better served by persistence, while a storm-time user benefits from the model.

### H. Which feature family carries the skill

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

Removing one feature family at a time and re-fitting the same learner isolates the contribution of each block, which a descriptive importance ranking cannot do because correlated inputs split their credit arbitrarily. Only the instantaneous block passes the pre-registered all-seed gate, at every horizon, with the cost of removing it rising from 0.29 km/s at +1 h to 1.23 km/s at +12 h. Neither lag nor rolling clears the gate at any horizon (best: rolling at +24 h, 2 of 3 seeds), and at +1 h both sit within ±0.02 km/s of zero, because the instantaneous state already encodes that history. The calendar block is harmful at +6/+12/+24 h on test (up to 1.49 km/s at +24 h) but does not clear the validation gate, so a calendar-free feature set is not adopted — acting on the test numbers would be tuning on test (DEC-035).

### I. Was the model choice decisive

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

Selection on validation MAE is the correct protocol, but it does not by itself show that the choice mattered. Re-ranking the six candidates on their shared rows and comparing the selected model with the strongest alternative on the test split shows the choice is decisive in 10 of 20 tasks; in the other ten the interval spans zero. The largest effect is 1.87 % of the selected model's MAE, and against the margin each model already holds over persistence the worst case is 0.170× — so no task would flip from "beats persistence" to "loses to persistence", and the runner-up beats persistence in all twenty. Recomputing the validation ranking on shared rows changes the winner in one task (Vsw +24 h), where the stage-14 choice is still test-best; that is recorded as COR-05 rather than corrected by re-running the stage. Nothing here re-selects a model (DEC-036).

## V. Discussion

Skill is concentrated at short horizons and in speed and field magnitude. Bz skill decays toward zero, consistent with the intrinsic difficulty of predicting the transverse field [6]. The 27-day recurrence baseline underperforms persistence, which cautions against recurrence-based claims for L1 conditions.
Probability calibration fitted on the validation block does not transfer to the test period, because the validation block is a deep solar minimum and the test period is the rise of cycle 25. A second calibrator fitted on chronological out-of-fold probabilities inside the training period is reported alongside it; the comparison separates regime shift from modelling error, and shows that most of the apparent calibration failure was regime shift.

Across the twelve cells, the validation-fitted calibrator is catastrophic (ECE rises from a raw range of 0.008–0.103 to 0.108–0.320), because it maps probabilities onto a minimum-phase base rate of 0.010–0.795 and is then applied to a test base rate of 0.118–0.947. The training-period out-of-fold calibrator, whose base rate of 0.137–0.989 is far closer to the test period, lands at ECE 0.020–0.136. On the halo label it beats the raw probabilities in 3 of 6 cells; where the raw classifier is already near-calibrated (logistic, ECE 0.008–0.014) the map adds nothing. The defensible conclusion is that most of the apparent calibration failure was regime shift rather than modelling error, and that for the best-calibrated classifier no correction should be applied at all.
The AIA cadence gate returned `keep_daily_cadence`: after removing the solar-cycle component, daily imagery significantly improves the +72 h and +96 h speed forecasts (2 of 4 horizons), while the absolute (cycle-tracking) form significantly degrades all four (4 of 4). A 6 h download was therefore not needed for these results; it has since been acquired separately under DEC-037 (45,263 verified files, acquisition-only) for future higher-cadence work, and changes no number reported here.

## VI. Conclusion

A leakage-controlled benchmark with explicit baselines is more useful than a single headline number. The pipeline, splits and claim ledger are released so that each number can be traced to an artefact.
The instruction to reach 98 % on every model is met only where the target is close to persistent: speed at +1 h reaches R² ≈ 0.98. For density, field magnitude, Bz, CME occurrence and CME geometry the target is not reachable without leakage, and `reports/TARGET_98_SCORECARD.md` states the gap and its physical cause for each task.
The negative results are collected in one place — `reports/RESEARCH_REPORT.md` section 4b — so that they can be cited as findings rather than looked for across sections: 17 of 20 regression cells are unreachable at R² 0.90 with these inputs, the coronagraph arm, evaluated frozen after acquisition completion (77/89 test events covered), shows no significant LightGBM gain and significant ridge harm, the six-hourly AIA stages are not freshly reproducible, the daily image block does not improve the tree forms in 40 of 40 paired comparisons, explicit rate-of-change features help LightGBM marginally (14 of 20 cells, under 2.1 % of MAE) while hurting ridge (16 of 20) so they are not adopted, tripling boosting rounds hurts in 40 of 40 comparisons so capacity is not the binding constraint, a validation-only attempt with tuned boosters, ensembling and 27-day recurrence lags flags only 1 of 17 unreachable cells, the completed multimodal ablations help in none of 40 form-cells for the full union, the extracted STEREO arm is not estimable at the event-time join (17/89 covered) and null in the windowed design (83 evaluable, LightGBM paired −0.98 h including zero), a C3 arm is likewise null, a drag-based baseline beats naive physics but not the median, its ambient-profile variant improves it by 2.5 h yet still trails the median, a +72 h STEREO window is likewise null (B-headline not estimable on test, 0 covered), a C3-only arm is likewise null, and neither CME arrival speed nor CME-associated disturbance is skilful despite both having usable labels.

## References

[1] Webb, D. F., & Howard, T. A. Coronal mass ejections: An overview. *Living Reviews in Solar Physics*, 2012.
[2] Kilpua, E. K. J., Koskinen, H. E. J., & Pulkkinen, T. I. Coronal mass ejections and their sheath regions in interplanetary space. *Living Reviews in Solar Physics*, 2017.
[3] Cane, H. V., & Richardson, I. G. Interplanetary coronal mass ejections in the near-Earth solar wind during 1996-2002. *JGR Space Physics*, 2003.
[4] Gopalswamy, N., Lara, A., Yashiro, S., Kaiser, M. L., & Howard, R. A. Predicting the 1-AU arrival times of coronal mass ejections. *JGR Space Physics*, 2001.
[5] Schwenn, R. Space weather: The solar perspective. *Living Reviews in Solar Physics*, 2006.
[6] Owens, M. J., & Forsyth, R. J. The heliospheric magnetic field. *Living Reviews in Solar Physics*, 2013.
[7] Pulkkinen, T. Space weather: Terrestrial perspective. *Living Reviews in Solar Physics*, 2007.
[8] Camporeale, E. The challenge of machine learning in space weather: Nowcasting and forecasting. *Space Weather*, 2019.
[9] Bobra, M. G., & Couvidat, S. Solar flare prediction using SDO/HMI vector magnetic field data with a machine-learning algorithm. *ApJ*, 2015.
[10] Riley, P., et al. Forecasting the arrival time of coronal mass ejections: Analysis of the CCMC CME scoreboard. *Space Weather*, 2018.
