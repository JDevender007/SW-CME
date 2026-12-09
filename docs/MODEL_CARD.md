# MODEL CARD — ISW-CME v2 solar wind and CME forecasters

## Intended use

Research forecasting of near-Earth solar wind parameters (Vsw, Np, |B|, Bz) at +1 to +24 h from L1 observations, and probabilistic CME-occurrence forecasting at 6/12/24 h windows. **Not** an operational warning system and not validated for satellite or grid operations.

## Inputs

* 64 causal features: instantaneous L1 state, lags 1–48 h, trailing 6/12/24 h means and standard deviations, and calendar encodings.
* Geomagnetic indices are excluded by default (DEC-005).
* No future data, no centred windows, no target leakage: 12 automated checks pass (`results/exp_01_dataset/leakage_checks_stage12.json`).

## Training data

* Train 2010-01-01 → 2016-12-31 (61,368 h)
* Validation 2017-01-01 → 2019-12-31 (26,280 h), used for model selection only
* Test 2020-01-01 → 2026-01-10 (52,848 h), evaluated once per finalised model

## Performance (test period, 95 % block-bootstrap CI)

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

## Known limitations

1. **Distribution shift.** Training covers the declining phase of cycle 24; the test period covers the rise of cycle 25. Performance on a different cycle phase is unknown.
2. **Bz is intrinsically hard.** The transverse field is set by processes at the Sun–L1 boundary that are not observed continuously; skill over persistence at horizons beyond a few hours is small and must be read with the CI.
3. **CME occurrence is rare and causally downstream.** Accuracy is meaningless here; PR-AUC and calibration are the reported metrics (DEC-010). Measured ROC-AUC of 0.54–0.56 against a chance of 0.5 shows that the L1 state does not contain the launch information, so this output must not be used as a launch forecast (DEC-022).
4. **No coronagraph imagery.** CME parameter regression uses the pre-event L1 state and the previous day's AIA disc summary; the coronagraph, which actually measures CME speed and width, is absent (`[NOT-AVAILABLE]`). Test R² is negative, so these outputs are an attribution baseline only.
5. **Daily AIA cadence, accepted.** The film cadence is 24 h. After cycle removal it significantly improves +72 h and +96 h speed forecasts on all three seeds tested, so the gate returns `keep_daily_cadence` and a 6 h download is **not** requested (DEC-009, DEC-023, DEC-025). Absolute (un-detrended) AIA degrades the forecast at all four horizons and must never be used.
6. **Uncertainty intervals under-cover.** Split-conformal intervals fitted on 2017–2019 cover less than the nominal 90 % on the test period for every task, worst for Bz. Treat the quoted widths as lower bounds on the true uncertainty.
7. **Calibration depends on regime.** A calibrator fitted on the 2017–2019 minimum does not transfer; for the logistic classifier the raw probabilities are already close to calibrated and should be used uncorrected (DEC-026).

## Ethical / operational notes

* Forecasts are probabilistic statements, not guarantees; conformal intervals carry finite-sample coverage, not physical bounds.
* Every claim in any derived document must have a row in `docs/CLAIM_LEDGER.md`.
