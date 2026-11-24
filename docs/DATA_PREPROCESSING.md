# Data Preprocessing

## OMNI (inherited + fixes)
1. Raw OMNIWeb `.lst` → cleaned hourly CSV/Parquet by the legacy cleaning stage (verified here: 140,496 rows, 0 duplicate timestamps, NaN rates ≤ 6.2 %/column).
2. Lag/rolling/time feature construction with all-horizons-aligned dropna (legacy `create_lag_features.py`, inputs read-only).
3. **This project's fixes on load** (`src/vssc_sw/data/omni.py`):
   - MAJ-3: drop the duplicated `proton_temperature_k` column (CSV header listed twice; 59 → 58 columns).
   - Targets kept strictly as `shift(-h)` future values; stage 01 asserts 1 h/3 h/6 h targets are not identical (CRIT-1 guard).
   - Cleaned frames persisted as `data/processed/omni_lag_clean_{train,val,test}.parquet`.

## AIA FITS
1. Validate filename ↔ date/channel (`AIAYYYYMMDD_HHMM_0WLL.fits`).
2. Open with astropy, **extension 1** (compressed image; primary HDU is header-only), `memmap=False` (BZERO/BSCALE).
3. Cast to float64 DN; compute 10 global stats + 4×4 block means; record `QUALITY` and `DATE-OBS`.
4. Failures logged and skipped (resumable extraction); long-form then pivoted to one-row-per-date wide table.

## Alignment (OMNI ↔ AIA)
1. τ(t) = 1 AU / max(v_sw(t), 50 km/s) in days; naive ablation uses τ = 0.
2. Backward as-of merge to the latest image at or before t − τ, tolerance 7 days.
3. Rows without a matched image are excluded from B/C training (flagged `aia_matched`).

## CME
1. Scope: quality ≥ 2, arrival years 2010–2025.
2. Features limited to **eruption-time observables** (speeds, width, PA, acceleration, halo flag, log mass, observation-time cyclical parts). No arrival-time information enters the feature set.
3. Drop rows with NaN features/target; chronological 70/15/15 by arrival time.

## What is never done
- No modification of raw FITS, `.lst`, CDAW HTML, or legacy CSVs.
- No random shuffling across time; no target-derived features; no centered rolling windows.
- No oversampling of storms; class imbalance is handled only by stratified reporting.
