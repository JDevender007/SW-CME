# OMNIWeb Dataset Inventory - VSSC Solar Wind Project

## Dataset Source and Format

| Property | Value |
|---|---|
| **Source** | OMNIWeb |
| **File format** | Parquet (primary), CSV (secondary) |
| **File name** | `omni_2010_2026_clean.parquet` |
| **Total records** | 140,496 hourly rows |
| **Date range** | 2010-01-01 to 2026-01-10 |
| **Cadence** | Hourly (24 hours/day, consistent) |
| **Time coverage** | ~16 years of continuous hourly data |

## Available Parameters (24 confirmed variables)

| Parameter | Symbol | Unit | Description |
|---|---|---|---|
| Solar wind speed | V | km/s | Main solar wind speed parameter |
| Proton density | Np | particles/cm³ | Proton number density |
| IMF magnitude | B | nT | Interplanetary magnetic field magnitude |
| IMF X component | Bx | nT | IMF Bx in GSE system |
| IMF Y component | By | nT | IMF By in GSE system |
| IMF Z component | Bz | nT | IMF Bz in GSM system (geoeffective) |
| Proton temperature | Tp | K | Proton thermal temperature |
| Flow pressure | P | nPa | Dynamic pressure = ρv² |
| Alpha/proton ratio | - | - | Abundance ratio |
| Solar wind electric field | - | - | Cross product of V and B |
| Plasma beta | - | - | Ratio of thermal to magnetic pressure |
| IMF clock angle | - | - | atan(By/Bz) |
| Kp index | - | - | 3-hour-range index |
| Dst index | nt | nT | Disturbance storm time |
| Ap index | nt | nT | Daily average Kp |
| Ae index | nt | nT | Equatorial AE index |
| Ap index | nt | nT | Daily mean Ap |

## Missing Value Analysis

| Parameter | Total Missing | Missing % | Fill/Sentinel Values |
|---|---|---|---|
| flow_speed_kms | 720 | 0.51% | 0 (sentinel), NaN |
| proton_density_cm3 | 1,407 | 1.00% | 0 (sentinel), NaN |
| bz_gsm_nt | 378 | 0.27% | 0 (sentinel), NaN |
| bx_gse_nt | 352 | 0.25% | 0 (sentinel), NaN |
| by_gse_nt | 378 | 0.27% | 0 (sentinel), NaN |
| b_field_mag_avg_nt | 352 | 0.25% | 0 (sentinel), NaN |
| proton_temperature_k | 883 | 0.63% | 0 (sentinel), NaN |
| flow_pressure_npa | 1,415 | 1.01% | 0 (sentinel), NaN |
| alpha_to_proton_ratio | 8,644 | 6.16% | 0 (sentinel), NaN |
| electric_field_y_mvm | 815 | 0.58% | 0 (sentinel), NaN |
| plasma_beta | 1,545 | 1.10% | 0 (sentinel), NaN |
| kp_times_10 | 0 | 0.00% | N/A |
| dst_index_nt | 0 | 0.00% | N/A |
| ap_index_nt | 0 | 0.00% | N/A |
| ae_index_nt | 0 | 0.00% | N/A |
| kp_index | 0 | 0.00% | N/A |

**Sentinel/Fill Value Policy**: Values of 0 and NaN should be treated as invalid measurements, not real data. Forward-fill (limit=3) recommended for imputation.

## Duplicate Timestamps

- **Duplicate count**: 0
- **Timestamp uniqueness**: All 140,496 timestamps are unique
- **Interval consistency**: Consistent hourly cadence throughout

## Data Gaps

| Parameter | Gap count | Max gap duration | Impact |
|---|---|---|---|
| flow_speed_kms | 720 | Short gaps | Impute with forward fill (limit=3) |
| proton_density_cm3 | 1,407 | Short gaps | Impute with forward fill (limit=3) |
| bz_gsm_nt | 378 | Short gaps | Impute with forward fill (limit=3) |
| Other parameters | Varies | Mostly short | Most have 0 missing |

**Gap handling policy**: Do not interpolate across long gaps. Use forward-fill with limit=3 for key parameters. Do not blindly interpolate long data gaps.

## Scientific Relevance

| Parameter | Prediction Priority | Physical relevance |
|---|---|---|
| Solar wind speed (flow_speed_kms) | **Primary target** | Core parameter for space weather |
| Proton density (proton_density_cm3) | **High** | Affects solar wind dynamic pressure |
| IMF Bz (bz_gsm_nt) | **High** | Geoeffectiveness driver |
| Solar wind electric field | **Medium** | Coupling function parameter |
| Proton temperature (proton_temperature_k) | **Medium** | Plasma pressure indicator |
| Flow pressure (flow_pressure_npa) | **Medium** | Dynamic pressure measure |
| Alpha/proton ratio | **Low** | Composition indicator |
| Alpha parameters (kp, ap, ae, dst) | **Low** | Geomagnetic activity indices |

## Data Quality Summary

- **Total records**: 140,496
- **Parameters with 0 missing**: 8 (kp, dst, ap, ae, kp_index)
- **Parameters with < 1% missing**: 10
- **Parameters with 1-6% missing**: 6 (alpha_ratio highest at 6.16%)
- **Parameters with 0 duplicate timestamps**: 140,496
- **Consistent hourly cadence**: Confirmed throughout
- **Sentinel values (0)**: Present in multiple variables, must be treated as invalid
- **NaN values**: Present in most variables, represent missing measurements

## Recommended Preprocessing

1. **Forward-fill imputation** (limit=3) for key parameters: flow_speed_kms, proton_density_cm3, bz_gsm_nt
2. **Remove 0 sentinel values** (treat as invalid, not physical)
3. **Keep NaN as missing** (do not impute across long gaps)
4. **Maintain hourly cadence** (no resampling needed)
5. **Fit scalers/imputers on training data only** (2010-2016)
6. **Chronological splits**: Train (2010-2016), Val (2017-2019), Test (2020-2026)

## Files Used

- `SDO_AIA_Daily_Dataset/raw/Omniweb/processed/omni_2010_2026_clean.parquet`
- Output: `data/processed/omni_train.csv`, `omni_val.csv`, `omni_test.csv`

---
**Inventory Version**: 1.0  
**Generated**: 2026-10-30  
**Data source**: OMNIWeb parquet file  
**Last verified**: 2026-10-30