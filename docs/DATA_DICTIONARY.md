# Data Dictionary

## OMNI hourly parameters (`omni_2010_2026_clean`, 24 columns)
| Column | Unit | Meaning |
|---|---|---|
| timestamp_utc | UTC hour | Record time |
| year, day_of_year, hour_utc | — | Time parts |
| b_field_mag_avg_nt | nT | IMF magnitude \|B\| |
| bx_gse_nt, by_gse_nt | nT | IMF GSE components |
| bz_gsm_nt | nT | IMF Bz (GSM) — geomagnetic coupling |
| sigma_b_* | nT | 1-min stddev of components |
| proton_temperature_k | K | Proton temperature |
| proton_density_cm3 | cm⁻³ | Proton density |
| flow_speed_kms | km/s | Solar-wind speed (**forecast target source**) |
| alpha_to_proton_ratio | — | α/p abundance |
| flow_pressure_npa | nPa | Dynamic pressure |
| electric_field_y_mvm | mV/m | Convective E-field Ey |
| plasma_beta | — | Thermal/magnetic pressure ratio |
| kp_times_10, kp_index | — | Kp index (×10 and /10 forms) |
| dst_index_nt | nT | Dst index |
| ap_index_nt, ae_index_nt | — | Ap / AE indices |

## Lag dataset columns (`omni_*_lag.csv` → cleaned parquet)
- `{var}_lag_{1,3,6,12,24}h` — past values of `flow_speed_kms`, `proton_density_cm3`, `bz_gsm_nt`.
- `{var}_rolling_{mean,std}_{3,6,12,24}h` — trailing rolling statistics (speed, density).
- Time features: `hour_of_day`, `day_of_week`, `is_weekend`, `hour_sin/cos`, `dow_sin/cos`.
- Targets: `target_speed_{1,3,6}h` = v_sw(t+1/3/6 h).
- Total after MAJ-3 dedupe: **54 features + 3 targets + timestamp**.

## AIA feature columns (`data/processed/aia_features.parquet`)
Per channel c ∈ {193, 211} (prefix `c{c}_`):
- Global: `mean, std, min, max, p25, p50, p75, p90, p99, nonzero_frac` (DN units after BZERO/BSCALE).
- Spatial: `g00…g33` — mean DN of each 256×256 block of the 1024×1024 synoptic image.
Alignment meta: `img_target_date` (date requested for target time t), `img_date_actual` (merged image), `tau_days`, `aia_matched`.

## CME tables (`data/raw/cme/`)
- `cme_catalog.parquet`: 42,342 CDAW events — `observation_time`, `linear_speed_kms`, `speed2_final_kms`, `speed2_20rs_kms`, `width_deg`, `central_pa_deg`, `mpa_deg`, `accel_mss`, `mass_g`, `is_halo`, `remark`.
- `matched_events.parquet`: 623 ICME-matched rows with `arrival_time`, `icme_start/end`, `transit_hours` (target), `dst_min`, `v_icme`, `b_max_nt`, `quality`, plus CDAW features. Project scope: quality ≥ 2, arrivals 2010–2025.

## Prediction artifacts (`results/predictions/*_{val,test}.parquet`)
`timestamp`, `y_true`, `y_pred` — ground truth and prediction pairs; every metrics JSON is recomputed from these.
