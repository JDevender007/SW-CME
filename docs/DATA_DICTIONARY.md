# DATA DICTIONARY (v2)

## OMNI source columns

`omni_2010_2026_clean.parquet` — 140,496 hourly rows.

| Column | dtype | non-null |
|---|---|---|
| `year` | `int64` | 140,496 |
| `day_of_year` | `int64` | 140,496 |
| `hour_utc` | `int64` | 140,496 |
| `b_field_mag_avg_nt` | `float64` | 140,144 |
| `bx_gse_nt` | `float64` | 140,144 |
| `by_gse_nt` | `float64` | 140,118 |
| `bz_gsm_nt` | `float64` | 140,118 |
| `sigma_b_mag_nt` | `float64` | 140,144 |
| `sigma_bx_nt` | `float64` | 140,144 |
| `sigma_by_nt` | `float64` | 140,144 |
| `sigma_bz_nt` | `float64` | 140,144 |
| `proton_temperature_k` | `float64` | 139,613 |
| `proton_density_cm3` | `float64` | 139,089 |
| `flow_speed_kms` | `float64` | 139,776 |
| `alpha_to_proton_ratio` | `float64` | 131,852 |
| `flow_pressure_npa` | `float64` | 139,081 |
| `electric_field_y_mvm` | `float64` | 139,681 |
| `plasma_beta` | `float64` | 138,951 |
| `kp_times_10` | `Int64` | 140,496 |
| `dst_index_nt` | `Int64` | 140,496 |
| `ap_index_nt` | `Int64` | 140,496 |
| `ae_index_nt` | `Int64` | 140,496 |
| `kp_index` | `Float64` | 140,496 |

## Model input families

| Family | Count | Naming | Availability lag |
|---|---|---|---|
| Instantaneous | 10 | `flow_speed_kms`, `proton_density_cm3`, … | 0 h |
| Lag | 24 | `<param>_lag_<k>h` | k h |
| Rolling | 24 | `<param>_roll_<stat>_<w>h` | 1 h |
| Calendar | 6 | `hour_sin`, `doy_cos`, `dow_sin`, … | known in advance |
| Excluded (default) | 5 | `kp_index`, `kp_times_10`, `dst_index_nt`, `ap_index_nt`, `ae_index_nt` | response indices (DEC-005) |

`MODEL_INPUT_FEATURES.csv` lists every candidate input with its transform, window, availability lag and the reason it is allowed.

## Target naming

`target_<param>_<h>h` — value at `t+h`. A residual model is fitted on `target_<param>_<h>h − <param>` and the base is added back at prediction time.

## CME columns

| Column | Meaning | Used as |
|---|---|---|
| `observation_time` | first appearance | input (transit time, in-transit) |
| `linear_speed_kms` | CDAW linear fit speed | input |
| `width_deg` | angular width | input |
| `central_pa_deg`, `mpa_deg` | position angle | input (sin/cos) |
| `accel_mss` | acceleration | input |
| `mass_g` | mass estimate | input (log1p) |
| `is_halo` | halo flag | input, and occurrence label selector |
| `transit_hours` | CME→Earth travel time | **target only** |
| `v_icme`, `v_max`, `b_max_nt`, `dst_min`, `quality` | measured at/after arrival | **excluded** (leakage) |
