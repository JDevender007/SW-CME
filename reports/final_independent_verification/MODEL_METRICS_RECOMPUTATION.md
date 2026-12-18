# Model Metrics Recomputation (20 solar-wind cells)

**Audit date:** 2026-12-13  
**Repository HEAD:** `13c1d1f` (`13c1d1f9f97fbdfb75ebafcd8c3f190660e4750a`)  
**Auditor role:** independent verification (read-only; no code/data/results/git changes, no training, no downloads)

## Method

Recomputed independently from saved test predictions
(`results/predictions/v2/<selected_model>_<param>_<h>h_test.parquet`, y_true/y_pred)
with sklearn; compared against `results/exp_03_trees/selected_models.csv` (reported MAE)
and `tree_models.csv` (test_R2). Persistence from `results/exp_02_baselines/baselines_test.csv`
(long format, baseline=persistence rows).

## Results (20 cells)

| Cell | Model | n | MAE | RMSE | R² | MedAE | Bias |
|---|---|---|---|---|---|---|---|
| flow_speed_kms_1h | lightgbm_res | 52018 | 8.4013 | 12.5950 | 0.9825 | 5.5478 | +0.2842 |
| flow_speed_kms_3h | lightgbm_res | 51910 | 14.8923 | 22.0502 | 0.9464 | 10.3593 | +1.1645 |
| flow_speed_kms_6h | lightgbm_res | 51793 | 21.4730 | 31.2946 | 0.8919 | 15.3382 | +1.9140 |
| flow_speed_kms_12h | lightgbm_res | 51624 | 31.6131 | 44.7009 | 0.7796 | 23.2813 | +3.4891 |
| flow_speed_kms_24h | random_forest_res | 51477 | 46.7268 | 63.2611 | 0.5594 | 36.2356 | +5.1492 |
| proton_density_cm3_1h | lightgbm_res | 51984 | 0.8602 | 1.8932 | 0.8616 | 0.3661 | -0.0354 |
| proton_density_cm3_3h | lightgbm_res | 51871 | 1.5539 | 3.0964 | 0.6301 | 0.7223 | -0.0997 |
| proton_density_cm3_6h | lightgbm_res | 51748 | 2.0150 | 3.7316 | 0.4627 | 1.0573 | -0.1693 |
| proton_density_cm3_12h | lightgbm | 52104 | 2.4491 | 4.2048 | 0.3164 | 1.4381 | -0.2269 |
| proton_density_cm3_24h | lightgbm_res | 51423 | 2.7213 | 4.5466 | 0.1987 | 1.6947 | -0.3933 |
| b_field_mag_avg_nt_1h | xgboost_res | 52464 | 0.4796 | 0.8313 | 0.9326 | 0.2804 | -0.0183 |
| b_field_mag_avg_nt_3h | lightgbm_res | 52404 | 0.8835 | 1.5073 | 0.7783 | 0.5349 | -0.0485 |
| b_field_mag_avg_nt_6h | xgboost_res | 52329 | 1.2264 | 2.0464 | 0.5912 | 0.7680 | -0.0794 |
| b_field_mag_avg_nt_12h | xgboost_res | 52233 | 1.6435 | 2.6437 | 0.3185 | 1.0898 | -0.1587 |
| b_field_mag_avg_nt_24h | xgboost_res | 52145 | 2.0177 | 3.1149 | 0.0560 | 1.4075 | -0.2652 |
| bz_gsm_nt_1h | random_forest_res | 52464 | 1.4562 | 2.1501 | 0.5570 | 1.0094 | +0.0382 |
| bz_gsm_nt_3h | lightgbm_res | 52404 | 1.9805 | 2.8619 | 0.2153 | 1.4267 | +0.0615 |
| bz_gsm_nt_6h | random_forest | 52497 | 2.1451 | 3.0877 | 0.0867 | 1.5471 | +0.0883 |
| bz_gsm_nt_12h | random_forest | 52491 | 2.2414 | 3.2364 | -0.0033 | 1.6050 | +0.0944 |
| bz_gsm_nt_24h | random_forest_res | 52145 | 2.2710 | 3.2810 | -0.0287 | 1.6307 | +0.0781 |

| Check | Expected | Observed | Status |
|---|---|---|---|
| Max |ΔMAE| recomputed vs reported | 0 (exact) | 7.11e-15 | PASS |
| Prompt Vsw R² table | 0.9825/0.9464/0.8919/0.7796/0.5594 | matches recomputed R² to 4dp | PASS |
| Prompt MAE table (20) | as in prompt §6 | matches to 3dp in all cells | PASS |
| All 20 beat persistence? | 20/20 | skill min 2.38% .. max 28.20%; all_beat=True | PASS |
| Reachable R²>=0.90 | 3/20 (stage-33 ceiling) | 3/20 | PASS |
| Selection uses validation only | selected = val-MAE argmin | 20/20 cells | PASS |
| Residual vs direct (val MAE) | residual form better where selected | 17/17 residual selections beat direct counterpart on validation | PASS |

Accuracy (classification) and R² (regression) are reported separately throughout;
no interchange found. Model factories/hyperparameters: `src/vssc_sw/v2/models.py`
(make_model: Ridge a=1.0; LightGBM 600 rounds lr0.05 leaves31; XGBoost 500 rounds
lr0.05 depth6 hist; RandomForest 200 trees leaf>=2; seed 42). GRU/LSTM/TCN/Transformer/
CNN/CNN-LSTM implementations exist in deep stages (32/45) and were evaluated there;
stage 64 (DEC-114) additionally probed larger boosters/ExtraTrees — all hurt or tied
(see REPRODUCIBILITY_REPORT). Claiming no un-evaluated architecture: every implemented
family appears in at least one stage summary/ledger claim.
