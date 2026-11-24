# Methodology

## 1. Data acquisition
- **OMNIWeb**: hourly 24-parameter table 2010–2026.01 downloaded via GSFC OMNIWeb (`.lst` fixed-width), cleaned to CSV/Parquet by the legacy pipeline (verified: 0 duplicate timestamps; NaN ≤ 6.2 % per column).
- **SDO/AIA**: one synoptic image per day at 00:00 UTC per channel (193 Å, 211 Å) from JSOC (`jsoc1.stanford.edu/data/aia/synoptic/`). Files are FITS with header-only Primary HDU + compressed 1024×1024 image in extension 1 (`QUALITY=0`, `LVL_NUM=1.5`). Download manifest: 11,299 verified / 16 failed of 11,315; one truncated `.part` left in place (audit MIN-1).
- **CMEs**: CDAW catalog parsed by the validated prior-project pipeline into `cme_catalog.parquet` (42,342 events) and ICME-matched `matched_events.parquet` (623 events with `transit_hours`). Copied into this project (logged); used read-only.

## 2. Feature engineering (OMNI — Dataset A)
From the hourly table: 17 raw parameters (incl. current speed/density/Bz/temperature/pressure), 5 lag features each of speed, density and Bz (1/3/6/12/24 h), 16 rolling statistics (mean/std over 3/6/12/24 h for speed and density), and 7 time features (hour, dow, weekend flags, sin/cos encodings) → **54 features** after removing one duplicated CSV column (legacy MAJ-3). Targets: `target_speed_{1,3,6}h = v_sw(t+h)` via `shift(-h)` with all-horizons-aligned dropna. Scaler (StandardScaler) fit on train only.

## 3. Chronological splits (no shuffle, no leakage)
| Split | Years | Rows (OMNI lag) |
|---|---|---|
| Train | 2010-01-01 → 2016-12-31 | 54,905 |
| Val | 2017-01-01 → 2019-12-31 | 25,003 |
| Test | 2020-01-01 → 2026-01-10 | 47,747 |

Verified non-overlapping timestamps (`tests/test_core.py`, stage 03).

## 4. AIA features (Datasets B/C)
Per image: 10 global statistics (mean, std, min, max, p25/50/75/90/99, non-zero fraction) + 4×4 spatial block means → 26 features × 2 channels = **52 features per date**. Extraction parallel (4 workers), resumable, ~11,300 files.

## 5. Solar→L1 propagation-delay alignment
Solar wind observed at L1 at time *t* left the Sun ≈ τ(t) = 1 AU / v_sw(t) earlier (≈2.2–4.3 days for 800–300 km/s). For target time *t* the image used is the latest daily image at or before `t − τ(t)` (backward as-of merge, 7-day tolerance). **Ablation:** the same fusion with τ = 0 (naive same-day) quantifies the effect of delay-aware alignment.

## 6. Models
- **Trees:** Random Forest, XGBoost, LightGBM — one model per horizon, trained on that horizon's target (this fixes the legacy CRIT-1 bug where every horizon used the 1 h target).
- **Deep:** GRU (64 units) and TCN-lite (5 dilated Conv1D blocks → global max pool → dense), lookback 12/24/48 h for 1/3/6 h horizons, features scaled, **targets standardized**, early stopping (patience 8, max 40 epochs), CPU.
- **Ensemble:** inverse-validation-MAE weighting of RF + XGB per horizon.
- **Baselines:** persistence (predict v_sw(t)) and, for CMEs, the train-set median transit time.
- **CME module:** RF/XGB on eruption-time-observable CDAW features → transit hours; chronological 70/15/15.

## 7. Uncertainty & analysis
- Split-conformal 90 % intervals: nonconformity = |residual| on validation; finite-sample quantile k = ⌈(n+1)·0.9⌉; applied to test; coverage and width reported per model/horizon.
- Feature importance: permutation on validation (10 repeats) + SHAP TreeExplainer on a 2,000-row test sample.
- Extreme-event analysis: MAE by actual-speed bins (quiet < 400, active 400–600, storm > 600 km/s).

## 8. Integrity controls
- Seeds fixed (42) for numpy/sklearn/xgboost/lightgbm/TF.
- Every metric JSON is recomputed from saved prediction parquets by stage 03 (tolerance 1e-9).
- CRIT-1 regression test: RF test MAE must differ across horizons; unit test asserts targets differ.
- Legacy artifacts were never overwritten; this project writes only inside its own tree.
