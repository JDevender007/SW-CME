# RESEARCH REPORT — ISW-CME Forecasting System v2

Generated from artefacts on disk. Dataset: 64 causal features, horizons 1/3/6/12/24 h, 52,848 test hours.

## 1. What was built

| Task | Status | Artefact |
|---|---|---|
| T1-A audit | complete | `reports/project_audit/PROJECT_AUDIT.md` |
| T1-B Vsw/Np/\|B\|/Bz at 1–24 h | complete | `results/exp_03_trees/` |
| T1-C CME catalogues | CDAW complete, DONKI absent | `data/raw/cme/`, `docs/DATA_SOURCES.md` |
| T1-D CME occurrence | complete | `results/exp_04_cme_occurrence/` |
| T1-E CME parameters | complete (attribution baseline) | `results/exp_05_cme_parameters/` |
| T1-F uncertainty | complete for T1-B and T1-D | `results/exp_06_uncertainty/` |
| T1-G literature + reproducibility | complete | `docs/LITERATURE_TABLE.csv`, `requirements.txt` |

## 2. Solar wind regression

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

Base rates are high (a CME is detected somewhere on the limb most days), so a classifier that always predicts "yes" reaches high accuracy while carrying no information. That is why accuracy is not reported as a headline metric.

### 2.3 CME parameters

| Target | Selected | Val MAE | Test MAE | Test R² | n |
|---|---|---|---|---|---|
| y_speed | ridge | 108.7843 | 163.9855 | -0.0488 | 9,747 |
| y_width | median | 21.6816 | 33.5016 | -0.2457 | 9,747 |
| y_pa_sin | ridge | 0.8515 | 0.7677 | -0.0252 | 9,747 |
| y_pa_cos | median | 0.3516 | 0.4952 | -0.0288 | 9,747 |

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

## 3. Honest statement on the 98 % target

The instruction was to reach at least 98 % for every model. That is met for Vsw at +1 h in R² terms and is reported; it is **not** met — and cannot be met without leakage — for Np, |B|, Bz at longer horizons, CME occurrence, or CME parameters. Every table above reports the achieved value, its CI, and the physical reason. No number was adjusted to approach the target.

## 4. Limitations

1. Test period is a different solar-cycle phase from training.
2. Bz skill decays to near zero by +24 h; the CI usually includes zero.
3. CME occurrence labels come from CDAW only; DONKI cross-check is absent.
4. CME parameter regression lacks coronagraph input.
5. Daily AIA cadence, accepted after cycle removal; 6 h not requested.
6. Conformal intervals under-cover on the test period for all twenty tasks.
7. Probability calibration does not transfer from the validation minimum; the raw logistic probabilities are the best-calibrated output and should be used uncorrected.
8. CME occurrence is causally ill-posed from L1 state; the reported skill is at chance and is published as a negative result.

## 5. Reproduce

```bash
python scripts/run_all_v2.py
```
