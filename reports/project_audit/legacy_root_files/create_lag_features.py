#!/usr/bin/env python3
"""
Create lag features and forecasting targets for solar wind speed forecasting.
Critical fix: Ensure all three horizons (1h, 3h, 6h) have the SAME row count after dropna.
"""
import os, pandas as pd, numpy as np
from pathlib import Path

PROJECT_DIR = Path(r"E:\VSSC_Project\AIA 193 & 211")
DATA_DIR = PROJECT_DIR / "data" / "processed"
RAW_DIR = PROJECT_DIR / "SDO_AIA_Daily_Dataset" / "raw" / "Omniweb" / "processed"

os.makedirs(DATA_DIR, exist_ok=True)

# Load raw data
parquet_path = RAW_DIR / "omni_2010_2026_clean.parquet"
df = pd.read_parquet(parquet_path)
df = df.sort_values('timestamp_utc').reset_index(drop=True)
print(f"Loaded raw data: {len(df)} records")

# Select core columns
core_cols = ['timestamp_utc', 'flow_speed_kms', 'proton_density_cm3', 'bz_gsm_nt',
             'proton_temperature_k', 'flow_pressure_npa', 'alpha_to_proton_ratio',
             'sigma_b_mag_nt', 'sigma_bx_nt', 'sigma_by_nt', 'sigma_bz_nt',
             'proton_temperature_k', 'plasma_beta', 'kp_index', 'dst_index_nt',
             'ap_index_nt', 'ae_index_nt', 'kp_times_10']

df = df[core_cols]

# Step 1: Create lag features
lag_hours = [1, 3, 6, 12, 24]
for var in ['flow_speed_kms', 'proton_density_cm3', 'bz_gsm_nt']:
    for lag in lag_hours:
        df[f'{var}_lag_{lag}h'] = df[var].shift(lag)

# Step 2: Create rolling statistics
for var in ['flow_speed_kms', 'proton_density_cm3']:
    for window in [3, 6, 12, 24]:
        df[f'{var}_rolling_mean_{window}h'] = df[var].rolling(window=window).mean()
        df[f'{var}_rolling_std_{window}h'] = df[var].rolling(window=window).std()

# Step 3: Create forecasting targets
for h in [1, 3, 6]:
    df[f'target_speed_{h}h'] = df['flow_speed_kms'].shift(-h)

# Step 4: Create time features
df['hour_of_day'] = df['timestamp_utc'].dt.hour / 24.0
df['day_of_week'] = df['timestamp_utc'].dt.dayofweek / 6.0
df['is_weekend'] = (df['timestamp_utc'].dt.dayofweek >= 5).astype(float)
df['hour_sin'] = np.sin(2 * np.pi * df['timestamp_utc'].dt.hour / 24.0)
df['hour_cos'] = np.cos(2 * np.pi * df['timestamp_utc'].dt.hour / 24.0)
df['dow_sin'] = np.sin(2 * np.pi * df['timestamp_utc'].dt.dayofweek / 7.0)
df['dow_cos'] = np.cos(2 * np.pi * df['timestamp_utc'].dt.dayofweek / 7.0)

# Step 5: CRITICAL - Drop NaN rows ensuring ALL horizons aligned
# First, find rows where ALL three targets are non-null
all_targets_nonnull = df['target_speed_1h'].notna() & df['target_speed_3h'].notna() & df['target_speed_6h'].notna()
print(f"Rows where all 3 targets are non-null: {all_targets_nonnull.sum()} out of {len(df)}")

# Filter to those rows
df_filtered = df[all_targets_nonnull].reset_index(drop=True)
print(f"After target filtering: {len(df_filtered)} rows")

# Then drop NaN from features
feature_cols = [c for c in df.columns if c not in ['timestamp_utc', 'target_speed_1h', 'target_speed_3h', 'target_speed_6h']]
df_dropped = df_filtered.dropna(subset=feature_cols).reset_index(drop=True)
print(f"After feature dropna: {len(df_dropped)} rows removed={len(df_filtered)-len(df_dropped)}")

# Step 6: Verify target alignment
nonnull_counts = []
for h in [1, 3, 6]:
    target_col = f'target_speed_{h}h'
    n_nonnull = df_dropped[target_col].notna().sum()
    nonnull_counts.append(n_nonnull)
print(f"Non-null target counts: {nonnull_counts}")
all_same = len(set(nonnull_counts)) == 1
print(f"All horizons same count: {all_same}")

# Step 7: Save processed splits
train_end = pd.Timestamp('2016-12-31 23:00:00')
val_end = pd.Timestamp('2019-12-31 23:00:00')

df_train_split = df_dropped[df_dropped['timestamp_utc'] <= train_end].reset_index(drop=True)
df_val_split = df_dropped[(df_dropped['timestamp_utc'] > train_end) & (df_dropped['timestamp_utc'] <= val_end)].reset_index(drop=True)
df_test_split = df_dropped[df_dropped['timestamp_utc'] > val_end].reset_index(drop=True)

print(f"Train: {len(df_train_split)} rows")
print(f"Val: {len(df_val_split)} rows")
print(f"Test: {len(df_test_split)} rows")

# Save
df_train_split.to_csv(DATA_DIR / "omni_train_lag.csv", index=False)
df_val_split.to_csv(DATA_DIR / "omni_val_lag.csv", index=False)
df_test_split.to_csv(DATA_DIR / "omni_test_lag.csv", index=False)

print(f"Saved lag-processed splits to {DATA_DIR}")

# Step 8: Summary
print(f"\nFeature columns: {len(feature_cols)}")
print(f"Sample: {feature_cols[:10]}")
print(f"\nDone!")