# DATA PREPROCESSING (v2)

## OMNI

1. The cleaned hourly table is read from `data/raw/SDO_AIA_Daily_Dataset/raw/Omniweb/processed/omni_2010_2026_clean.parquet` (140,496 rows). Duplicate timestamps are dropped and the frame is sorted.
2. **No resampling and no interpolation across gaps.** Missing values stay missing and are imputed inside each model pipeline (median), so the imputation is fitted on training rows only.
3. Physically extreme values are **flagged, never deleted**. Stage 12 records p0.1/p99.9 and a physical-range test per column in `data/manifests/omni_quality_report.json`.
4. Lags are `shift(+k)`; trailing windows are `shift(1).rolling(w)`. Both are strictly backward-looking.
5. Targets are `shift(−h)` computed on the full series and then purged at split boundaries (DEC-004).

## AIA

1. Daily synoptic images (00:00 UTC) are reduced to per-channel summary statistics (`data/processed/aia_features.parquet`, 5,675 days).
2. Alignment uses the propagation delay `tau = 1 AU / v(t)` with a backward as-of join: only the latest image at or before `t − tau` is used. The speed used for `tau` is forward-filled only — a backward fill would borrow a future measurement.
3. Two forms are tested: absolute statistics, and cycle-removed statistics `x − median(previous 27 images)`. The rolling median is shifted by one image, so no current or future image enters the feature.
4. Raw DN, no degradation correction: `aiapy` is not installed and the correction is a stated Tier-2 gap.

## CME catalogue

1. `observation_time` is the first appearance; it is the only time used as an input. `is_halo` splits Earth-directed candidates from the full catalogue.
2. Occurrence labels are forward windows: `y(t, W) = 1` if a CME first appears in `(t, t+W]`. The last `W` rows of train and val are unlabelled and dropped.
3. Transit-time labels come from Richardson–Cane matches. Primary = documented `catalog_association`; the geometric `nearest_in_window` matches are a sensitivity set only (DEC-008).
4. No label is derived from a measurement taken after the event when the task is a forecast: for transit time, `v_icme`, `v_max`, `b_max_nt`, `dst_min` and `quality` are excluded as leakage.
