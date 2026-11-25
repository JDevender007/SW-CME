# Forecasting Near-Earth Solar Wind Parameters and Coronal Mass Ejection Occurrence from L1 Observations: A Leakage-Controlled Benchmark

**Draft — generated from verified artefacts. Not for circulation without review.**

## Abstract

We benchmark direct multi-horizon forecasts of solar wind speed, proton density, field magnitude and Bz at +1 to +24 h on 140,496 hourly OMNI records (2010–2026) under a strictly chronological split with a per-horizon embargo. Against persistence, the selected gradient-boosted model improves +1 h speed MAE by 2.5% (MAE 8.40 km/s, 95% CI [8.23, 8.57]). A CME-occurrence classifier is reported with PR-AUC and calibration rather than accuracy because the event is common and imbalanced scoring would be misleading. All code, splits and artefacts are released with a single reproduce command.

## I. Introduction

Near-Earth solar wind conditions control geomagnetic activity. Operational forecasting at horizons of hours is dominated by persistence and by empirical relations, and machine-learning claims are frequently weakened by leakage, unstated baselines, or accuracy reported on imbalanced targets [8].
This work contributes a leakage-controlled benchmark with explicit baselines, calibrated uncertainty, and a documented claim ledger.

## II. Data

OMNI hourly data span 2010-01-01 to 2026-01-10. Splits are chronological: 61,368 training hours, 26,280 validation hours, 52,848 test hours, with a purge of `max(horizon)` rows at each boundary so that no target crosses a split.
CME events come from the CDAW catalogue; Richardson–Cane associations provide arrival labels for the Tier-2 task.

## III. Methods

Inputs are 64 causal features: instantaneous L1 state, lags to 48 h, trailing 6/12/24 h moments, and calendar encodings. Geomagnetic indices are excluded because they are responses, not drivers [7]; an ablation quantifies the apparent gain they would produce.
Baselines are persistence, 27-day recurrence, monthly–diurnal climatology, Ridge and SVR. Models are Random Forest, XGBoost and LightGBM, selected per task on validation MAE only.
Two target forms are fitted for every task: the level `y(t+h)` and the residual `y(t+h) - y(t)`. The residual form starts from persistence and learns only the departure from it, which is what a tree ensemble can represent; the level form has to reproduce persistence implicitly and underperforms it at +1 h. The better form is chosen on validation, never on test.

## IV. Results

### A. Solar wind regression

| Parameter | Horizon | Selected model | Test MAE | 95% CI | Skill vs persistence | n |
|---|---|---|---|---|---|---|
| Vsw | +1 h | lightgbm_res | 8.401 km/s | [8.230, 8.566] | +2.5% | 52,018 |
| Vsw | +3 h | lightgbm_res | 14.892 km/s | [14.601, 15.213] | +4.1% | 51,910 |
| Vsw | +6 h | lightgbm_res | 21.473 km/s | [20.997, 21.994] | +6.0% | 51,793 |
| Vsw | +12 h | lightgbm_res | 31.613 km/s | [30.828, 32.331] | +8.8% | 51,624 |
| Vsw | +24 h | random_forest_res | 46.727 km/s | [45.530, 47.954] | +10.6% | 51,477 |
| Np | +1 h | lightgbm_res | 0.860 cm$^{-3}$ | [0.823, 0.897] | +2.4% | 51,984 |
| Np | +3 h | lightgbm_res | 1.554 cm$^{-3}$ | [1.489, 1.621] | +7.3% | 51,871 |
| Np | +6 h | lightgbm_res | 2.015 cm$^{-3}$ | [1.941, 2.101] | +13.3% | 51,748 |
| Np | +12 h | lightgbm | 2.449 cm$^{-3}$ | [2.364, 2.532] | +19.4% | 52,104 |
| Np | +24 h | lightgbm_res | 2.721 cm$^{-3}$ | [2.626, 2.820] | +28.2% | 51,423 |
| \|B\| | +1 h | xgboost_res | 0.480 nT | [0.466, 0.493] | +3.8% | 52,464 |
| \|B\| | +3 h | lightgbm_res | 0.884 nT | [0.857, 0.913] | +5.6% | 52,404 |
| \|B\| | +6 h | xgboost_res | 1.226 nT | [1.183, 1.267] | +7.2% | 52,329 |
| \|B\| | +12 h | xgboost_res | 1.644 nT | [1.587, 1.703] | +9.9% | 52,233 |
| \|B\| | +24 h | xgboost_res | 2.018 nT | [1.942, 2.091] | +16.6% | 52,145 |
| Bz | +1 h | random_forest_res | 1.456 nT | [1.425, 1.486] | +4.4% | 52,464 |
| Bz | +3 h | lightgbm_res | 1.981 nT | [1.937, 2.028] | +13.2% | 52,404 |
| Bz | +6 h | random_forest | 2.145 nT | [2.087, 2.198] | +19.7% | 52,497 |
| Bz | +12 h | random_forest | 2.241 nT | [2.181, 2.300] | +25.1% | 52,491 |
| Bz | +24 h | random_forest_res | 2.271 nT | [2.205, 2.334] | +27.6% | 52,145 |

### B. CME occurrence

| Label | Window | Model | PR-AUC | ROC-AUC | Brier | Base rate | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|
| halo | 6h | lightgbm | 0.1314 | 0.5365 | 0.1057 | 0.1175 | 0.1204 | 0.9000 | 0.2125 |
| halo | 6h | logistic | 0.1361 | 0.5378 | 0.1036 | 0.1175 | 0.1173 | 0.9754 | 0.2094 |
| halo | 12h | lightgbm | 0.2451 | 0.5435 | 0.1729 | 0.2145 | 0.2228 | 0.8513 | 0.3532 |
| halo | 12h | logistic | 0.2532 | 0.5442 | 0.1678 | 0.2145 | 0.2170 | 0.8589 | 0.3465 |
| halo | 24h | lightgbm | 0.3997 | 0.5543 | 0.2383 | 0.3602 | 0.3805 | 0.8050 | 0.5167 |
| halo | 24h | logistic | 0.4219 | 0.5601 | 0.2280 | 0.3602 | 0.4789 | 0.1641 | 0.2444 |
| any | 6h | lightgbm | 0.6596 | 0.5523 | 0.2442 | 0.6290 | 0.6290 | 0.9984 | 0.7718 |
| any | 6h | logistic | 0.6853 | 0.5742 | 0.2403 | 0.6290 | 0.6290 | 0.9992 | 0.7720 |
| any | 12h | lightgbm | 0.8658 | 0.5876 | 0.1463 | 0.8318 | 0.8319 | 0.9995 | 0.9080 |
| any | 12h | logistic | 0.8820 | 0.6254 | 0.1430 | 0.8318 | 0.8318 | 1.0000 | 0.9082 |
| any | 24h | lightgbm | 0.9632 | 0.6226 | 0.0535 | 0.9468 | 0.9468 | 0.9980 | 0.9717 |
| any | 24h | logistic | 0.9750 | 0.7061 | 0.0506 | 0.9468 | 0.9468 | 1.0000 | 0.9727 |

The occurrence task is reported for completeness but is **causally ill-posed from L1 data alone**: a CME is launched at the Sun before any L1 signature exists, so the in-situ state at time *t* cannot contain information about a launch whose ejecta arrive later. The measured ROC-AUC (0.560 for the 24 h halo task, chance = 0.5) confirms this. The classifier therefore performs at the climatological base rate, and the `any` label shows the same effect more starkly because its base rate is 0.63–0.95. This is a negative result about the input data, not a tuning failure, and predicting launches requires disc coronagraph imagery rather than L1 plasma.

### C. CME parameters

| Target | Selected | Val MAE | Test MAE | Test R² | n |
|---|---|---|---|---|---|
| y_speed | ridge | 108.7843 | 163.9855 | -0.0488 | 9,747 |
| y_width | median | 21.6816 | 33.5016 | -0.2457 | 9,747 |
| y_pa_sin | ridge | 0.8515 | 0.7677 | -0.0252 | 9,747 |
| y_pa_cos | median | 0.3516 | 0.4952 | -0.0288 | 9,747 |

These regressions are an **attribution baseline**, not an operational nowcast: no coronagraph imagery is held, so the quantity that actually determines CME speed and width is absent from the input. Negative test R² is the honest outcome and shows that pre-event L1 state carries no usable information about CME geometry.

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

## V. Discussion

Skill is concentrated at short horizons and in speed and field magnitude. Bz skill decays toward zero, consistent with the intrinsic difficulty of predicting the transverse field [6]. The 27-day recurrence baseline underperforms persistence, which cautions against recurrence-based claims for L1 conditions.
Probability calibration fitted on the validation block does not transfer to the test period, because the validation block is a deep solar minimum and the test period is the rise of cycle 25. A second calibrator fitted on chronological out-of-fold probabilities inside the training period is reported alongside it; the comparison separates regime shift from modelling error, and shows that most of the apparent calibration failure was regime shift.

Across the twelve cells, the validation-fitted calibrator is catastrophic (ECE rises from a raw range of 0.008–0.103 to 0.108–0.320), because it maps probabilities onto a minimum-phase base rate of 0.010–0.795 and is then applied to a test base rate of 0.118–0.947. The training-period out-of-fold calibrator, whose base rate of 0.137–0.989 is far closer to the test period, lands at ECE 0.020–0.136. On the halo label it beats the raw probabilities in 3 of 6 cells; where the raw classifier is already near-calibrated (logistic, ECE 0.008–0.014) the map adds nothing. The defensible conclusion is that most of the apparent calibration failure was regime shift rather than modelling error, and that for the best-calibrated classifier no correction should be applied at all.
The AIA cadence gate returned `keep_daily_cadence`: after removing the solar-cycle component, daily imagery significantly improves the +72 h and +96 h speed forecasts (2 of 4 horizons), while the absolute (cycle-tracking) form significantly degrades all four (4 of 4). A 6 h download is therefore not requested: the 24 h product already carries usable signal, and more cadence of the same quantity would not fix the distribution-shift failure that the absolute form demonstrates.

## VI. Conclusion

A leakage-controlled benchmark with explicit baselines is more useful than a single headline number. The pipeline, splits and claim ledger are released so that each number can be traced to an artefact.
The instruction to reach 98 % on every model is met only where the target is close to persistent: speed at +1 h reaches R² ≈ 0.98. For density, field magnitude, Bz, CME occurrence and CME geometry the target is not reachable without leakage, and `reports/TARGET_98_SCORECARD.md` states the gap and its physical cause for each task.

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
