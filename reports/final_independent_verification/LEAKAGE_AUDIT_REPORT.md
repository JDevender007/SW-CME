# Leakage & Temporal Alignment Audit (incl. feature dictionary)

**Audit date:** 2026-12-13  
**Repository HEAD:** `13c1d1f` (`13c1d1f9f97fbdfb75ebafcd8c3f190660e4750a`)  
**Auditor role:** independent verification (read-only; no code/data/results/git changes, no training, no downloads)

## Frozen split (executed check on `data/processed/v2/ds_core_*.parquet`)

| Check | Expected | Observed | Status |
|---|---|---|---|
| Train span | 2010-01-01 .. 2016-12-31 | 2010-01-01 00:00:00+00:00 .. 2016-12-31 23:00:00+00:00 (61368 rows) | PASS |
| Validation span | 2017-01-01 .. 2019-12-31 23:00 | 2017-01-01 00:00:00+00:00 .. 2019-12-31 23:00:00+00:00 (26280 rows) | PASS |
| Test span | 2020-01-01 .. 2026-01-10 23:00 | 2020-01-01 00:00:00+00:00 .. 2026-01-10 23:00:00+00:00 (52848 rows) | PASS |
| Split overlap | none | ranges disjoint and contiguous as above | PASS |

## Leakage audit table

| Check | Expected | Observed | Status |
|---|---|---|---|
| Features use only <= issue time | lag/rolling/calendar/instantaneous only | 64 features = 10 instantaneous + 24 lag (4 params x 1/3/6/12/24/48h) + 24 rolling (mean/std x 6/12/24h) + 6 calendar; code: dataset.py shift/rolling (below) | PASS |
| No future OMNI in features | lags positive shifts only | feature names lag_*h / roll_*h; target spot-check exact (below) | PASS |
| No future AIA | causal_image_index selects latest frame <= t-1AU/v | code evidence below | PASS |
| CME labels not in features | catalogue fields excluded from 64 | geomag=[]; no cme/target columns in features (targets_in_features=[]) | PASS |
| No geomagnetic contamination | Kp/Dst/Ap/AE excluded | executed: 0 geomagnetic names in feature list | PASS |
| No test statistics in training | pipelines fit on train only | models.py Pipeline(imputer,scaler,model) fit on train split; selection by val MAE 20/20 (metrics report) | PASS |
| Validation/test do not influence preprocessing | fit scope = train | same pipelines; image standardisation uses training-row frames (aia_image.py) | PASS |
| Targets are future values by construction | target = value at t+h | executed spot-check: max|target - OMNI(t+6h)| = 0.0 over 52,137 test rows | PASS |
| Event leakage across splits | events assigned by split era | arrival models: train 79 / val 9 / test 89 primary events, disjoint eras | PASS |
| Horizon embargo | gap between splits | chronological splits are contiguous at year boundaries; past-lag features at split starts draw on prior-era rows within the same parquet build (standard causal lagging, no future data) | PARTIAL |

Code evidence (grep of source, this audit):
- causal_image_index: ['180: def causal_image_index(ts: pd.Series, speed: np.ndarray, img_dates: np.ndarray,']
- dataset shifts/rolling: ['112: "transform": f"shift(+{k})", "window_h": k, "availability_lag_h": k,', '119: "source": c, "transform": f"shift(1).rolling({w}).{stat}()",', '155: out[f"{c}_lag_{k}h"] = s.shift(k)', '157: rolled = s.shift(1).rolling(w, min_periods=max(2, w // 3))', '192: out[f"target_{c}_{h}h"] = s.shift(-h)']
- selection by validation: ['3: Selection is by validation MAE only (DEC-006). Test metrics are reported once per', '18: from vssc_sw.v2 import eval as E  # noqa: E402', '57: # validation-based selection', '58: selected = {}']

## Feature dictionary (64 features, generated from manifest_core.json)

Instantaneous (10): `flow_speed_kms`, `proton_density_cm3`, `b_field_mag_avg_nt`, `bz_gsm_nt`, `proton_temperature_k`, `alpha_to_proton_ratio`, `flow_pressure_npa`, `plasma_beta`, `sigma_b_mag_nt`, `sigma_bz_nt`

| Feature | Source | Unit | Type | Available | Leakage risk |
|---|---|---|---|---|---|
| `flow_speed_kms` | flow_speed_kms | mixed[h/km-s/nT/K/-] | instantaneous | <= t | low (causal by construction) |
| `proton_density_cm3` | proton_density_cm3 | mixed[h/km-s/nT/K/-] | instantaneous | <= t | low (causal by construction) |
| `b_field_mag_avg_nt` | b_field_mag_avg_nt | mixed[h/km-s/nT/K/-] | instantaneous | <= t | low (causal by construction) |
| `bz_gsm_nt` | bz_gsm_nt | mixed[h/km-s/nT/K/-] | instantaneous | <= t | low (causal by construction) |
| `proton_temperature_k` | proton_temperature_k | mixed[h/km-s/nT/K/-] | instantaneous | <= t | low (causal by construction) |
| `alpha_to_proton_ratio` | alpha_to_proton_ratio | mixed[h/km-s/nT/K/-] | instantaneous | <= t | low (causal by construction) |
| `flow_pressure_npa` | flow_pressure_npa | mixed[h/km-s/nT/K/-] | instantaneous | <= t | low (causal by construction) |
| `plasma_beta` | plasma_beta | mixed[h/km-s/nT/K/-] | instantaneous | <= t | low (causal by construction) |
| `sigma_b_mag_nt` | sigma_b_mag_nt | mixed[h/km-s/nT/K/-] | instantaneous | <= t | low (causal by construction) |
| `sigma_bz_nt` | sigma_bz_nt | mixed[h/km-s/nT/K/-] | instantaneous | <= t | low (causal by construction) |
| `flow_speed_kms_lag_1h` | flow_speed_kms | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `flow_speed_kms_lag_3h` | flow_speed_kms | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `flow_speed_kms_lag_6h` | flow_speed_kms | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `flow_speed_kms_lag_12h` | flow_speed_kms | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `flow_speed_kms_lag_24h` | flow_speed_kms | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `flow_speed_kms_lag_48h` | flow_speed_kms | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `flow_speed_kms_roll_mean_6h` | flow_speed_kms | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `flow_speed_kms_roll_std_6h` | flow_speed_kms | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `flow_speed_kms_roll_mean_12h` | flow_speed_kms | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `flow_speed_kms_roll_std_12h` | flow_speed_kms | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `flow_speed_kms_roll_mean_24h` | flow_speed_kms | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `flow_speed_kms_roll_std_24h` | flow_speed_kms | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `proton_density_cm3_lag_1h` | proton_density_cm3 | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `proton_density_cm3_lag_3h` | proton_density_cm3 | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `proton_density_cm3_lag_6h` | proton_density_cm3 | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `proton_density_cm3_lag_12h` | proton_density_cm3 | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `proton_density_cm3_lag_24h` | proton_density_cm3 | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `proton_density_cm3_lag_48h` | proton_density_cm3 | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `proton_density_cm3_roll_mean_6h` | proton_density_cm3 | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `proton_density_cm3_roll_std_6h` | proton_density_cm3 | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `proton_density_cm3_roll_mean_12h` | proton_density_cm3 | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `proton_density_cm3_roll_std_12h` | proton_density_cm3 | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `proton_density_cm3_roll_mean_24h` | proton_density_cm3 | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `proton_density_cm3_roll_std_24h` | proton_density_cm3 | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `b_field_mag_avg_nt_lag_1h` | b_field_mag_avg_nt | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `b_field_mag_avg_nt_lag_3h` | b_field_mag_avg_nt | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `b_field_mag_avg_nt_lag_6h` | b_field_mag_avg_nt | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `b_field_mag_avg_nt_lag_12h` | b_field_mag_avg_nt | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `b_field_mag_avg_nt_lag_24h` | b_field_mag_avg_nt | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `b_field_mag_avg_nt_lag_48h` | b_field_mag_avg_nt | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `b_field_mag_avg_nt_roll_mean_6h` | b_field_mag_avg_nt | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `b_field_mag_avg_nt_roll_std_6h` | b_field_mag_avg_nt | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `b_field_mag_avg_nt_roll_mean_12h` | b_field_mag_avg_nt | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `b_field_mag_avg_nt_roll_std_12h` | b_field_mag_avg_nt | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `b_field_mag_avg_nt_roll_mean_24h` | b_field_mag_avg_nt | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `b_field_mag_avg_nt_roll_std_24h` | b_field_mag_avg_nt | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `bz_gsm_nt_lag_1h` | bz_gsm_nt | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `bz_gsm_nt_lag_3h` | bz_gsm_nt | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `bz_gsm_nt_lag_6h` | bz_gsm_nt | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `bz_gsm_nt_lag_12h` | bz_gsm_nt | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `bz_gsm_nt_lag_24h` | bz_gsm_nt | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `bz_gsm_nt_lag_48h` | bz_gsm_nt | mixed[h/km-s/nT/K/-] | lag | <= t | low (causal by construction) |
| `bz_gsm_nt_roll_mean_6h` | bz_gsm_nt | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `bz_gsm_nt_roll_std_6h` | bz_gsm_nt | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `bz_gsm_nt_roll_mean_12h` | bz_gsm_nt | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `bz_gsm_nt_roll_std_12h` | bz_gsm_nt | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `bz_gsm_nt_roll_mean_24h` | bz_gsm_nt | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `bz_gsm_nt_roll_std_24h` | bz_gsm_nt | mixed[h/km-s/nT/K/-] | rolling | <= t | low (causal by construction) |
| `hour_sin` | time | mixed[h/km-s/nT/K/-] | calendar cyclical | <= t | low (causal by construction) |
| `hour_cos` | time | mixed[h/km-s/nT/K/-] | calendar cyclical | <= t | low (causal by construction) |
| `doy_sin` | time | mixed[h/km-s/nT/K/-] | calendar cyclical | <= t | low (causal by construction) |
| `doy_cos` | time | mixed[h/km-s/nT/K/-] | calendar cyclical | <= t | low (causal by construction) |
| `dow_sin` | time | mixed[h/km-s/nT/K/-] | calendar cyclical | <= t | low (causal by construction) |
| `dow_cos` | time | mixed[h/km-s/nT/K/-] | calendar cyclical | <= t | low (causal by construction) |
