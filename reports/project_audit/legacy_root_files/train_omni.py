#!/usr/bin/env python3
# Solar wind speed prediction using OMNIweb data

import os, json, warnings, numpy as np, pandas as pd, xgboost as xgb, lightgbm as lgb, tensorflow as tf
from tensorflow.keras import layers, models
from pathlib import Path
from datetime import datetime
from scipy.optimize import minimize_scalar
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import joblib
import numpy as np

warnings.filterwarnings('ignore')

# ===== CONFIG =====
PROJECT_DIR = Path(r"E:\VSSC_Project\AIA 193 & 211")
OMNI_PARQUET = PROJECT_DIR / "SDO_AIA_Daily_Dataset" / "raw" / "Omniweb" / "processed" / "omni_2010_2026_clean.parquet"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
METRICS_DIR = RESULTS_DIR / "metrics"

for d in [PROCESSED_DIR, MODELS_DIR, METRICS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ===== LOAD AND FULLY PREPROCESS =====
print("="*60)
print("LOADING AND PREPROCESSING OMNI DATA")
print("="*60)

df = pd.read_parquet(OMNI_PARQUET)
df = df.sort_values('timestamp_utc').reset_index(drop=True)

# Impute missing values with forward fill (limit 3 consecutive)
key_cols = ['flow_speed_kms', 'proton_density_cm3', 'bz_gsm_nt']
for col in key_cols:
    df[col] = df[col].ffill(limit=3)
# Fill remaining NaN with median
for col in df.columns:
    if df[col].dtype in ['float64', 'int64'] and col not in key_cols:
        df[col] = df[col].fillna(df[col].median())

# Create lag features: past values
for h in [1, 3, 6, 12, 24]:
    df[f'flow_speed_kms_lag_{h}h'] = df['flow_speed_kms'].shift(h)
    df[f'proton_density_lag_{h}h'] = df['proton_density_cm3'].shift(h)
    df[f'bz_gsm_lag_{h}h'] = df['bz_gsm_nt'].shift(h)

# Create rolling statistics
for w in [3, 6, 12, 24]:
    df[f'flow_speed_rolling_mean_{w}h'] = df['flow_speed_kms'].rolling(w, min_periods=1).mean()
    df[f'flow_speed_rolling_std_{w}h'] = df['flow_speed_kms'].rolling(w, min_periods=1).std()
    df[f'proton_density_rolling_mean_{w}h'] = df['proton_density_cm3'].rolling(w, min_periods=1).mean()

# Create time features
df['hour_of_day'] = df['hour_utc']
df['day_of_week'] = df['timestamp_utc'].dt.dayofweek
df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

# Create targets: predict flow_speed_kms at horizon h
for h in [1, 3, 6]:
    df[f'target_speed_{h}h'] = df['flow_speed_kms'].shift(-h)

# Drop ALL NaN at once (after all feature/target creation)
df = df.dropna().reset_index(drop=True)
print(f"After all features + dropna: {len(df)} rows")

# Chronological split: train pre-2017, val 2017-2019, test 2020+
train_cutoff = pd.Timestamp('2017-01-01')
val_cutoff = pd.Timestamp('2020-01-01')
train_df = df[df['timestamp_utc'] < train_cutoff].copy()
val_df = df[(df['timestamp_utc'] >= train_cutoff) & (df['timestamp_utc'] < val_cutoff)].copy()
test_df = df[df['timestamp_utc'] >= val_cutoff].copy()

print(f"Train: {len(train_df)} rows ({train_df['timestamp_utc'].min()} to {train_df['timestamp_utc'].max()})")
print(f"Val:   {len(val_df)} rows ({val_df['timestamp_utc'].min()} to {val_df['timestamp_utc'].max()})")
print(f"Test:  {len(test_df)} rows ({test_df['timestamp_utc'].min()} to {test_df['timestamp_utc'].max()})")

# Save splits
for name, s in [("train", train_df), ("val", val_df), ("test", test_df)]:
    s.to_csv(PROCESSED_DIR / f"omni_{name}.csv", index=False)

# Scale features (fit on train only)
feature_cols = [c for c in df.columns if c not in {
    'timestamp_utc', 'year', 'day_of_year', 'hour_utc',
    'target_speed_1h', 'target_speed_3h', 'target_speed_6h'
}]
scaler = StandardScaler()
scaler.fit(train_df[feature_cols])
joblib.dump(scaler, MODELS_DIR / "omni_scaler.save")
print(f"Scaler fitted on {len(train_df)} training rows, saved to models/omni_scaler.save")

train_X = scaler.transform(train_df[feature_cols])
val_X = scaler.transform(val_df[feature_cols])
test_X = scaler.transform(test_df[feature_cols])

# Evaluation helper - compatible with sklearn 1.9 (no squared param)
def eval_m(y_t, y_p, nm=""):
    from numpy import mean, sqrt
    from sklearn.metrics import mean_absolute_error, r2_score
    return {
        "MAE": float(mean_absolute_error(y_t, y_p)),
        "RMSE": float(sqrt(mean_squared_error(y_t, y_p))),
        "R2": float(r2_score(y_t, y_p)),
        "Bias": float(mean(y_p - y_t)),
        "name": nm
    }

print("\n" + "="*60)
print("TRAINING MODELS")
print("="*60)

# ===== 1. XGBoost =====
print("\n1. XGBoost Regressor")
xgb_r = {}
for h in [1, 3, 6]:
    print(f"   {h}h ahead...")
    cols = [c for c in feature_cols if ('lag_' in c or 'rolling_' in c)]
    common = min(len(train_df), len(val_df), len(test_df))
    Xtr = train_df[cols].iloc[:common].values
    Xvl = val_df[cols].iloc[:common].values
    Xte = test_df[cols].iloc[:common].values
    yt = train_df['flow_speed_kms'].values[:common]
    yv = val_df['flow_speed_kms'].values[:common]
    yt_te = test_df['flow_speed_kms'].values[:common]

    # Quick NaN guard
    if np.isnan(Xtr).any() or np.isnan(Xvl).any() or np.isnan(Xte).any():
        print("   NaN in features, skipping")
        continue

    m = xgb.XGBRegressor(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, eval_metric='mae', n_jobs=-1, verbosity=0
    )
    m.fit(Xtr, yt, eval_set=[(Xvl, yv)], verbose=False)

    r = {
        "train": eval_m(yt, m.predict(Xtr), "train"),
        "val": eval_m(yv, m.predict(Xvl), "val"),
        "test": eval_m(yt_te, m.predict(Xte), "test")
    }
    xgb_r[f"{h}h"] = r
    print(f"   Test: MAE={r['test']['MAE']:.2f} RMSE={r['test']['RMSE']:.2f} R2={r['test']['R2']:.4f}")
    joblib.dump(m, MODELS_DIR / f"xgboost_{h}h_model.save")
    with open(METRICS_DIR / f"xgboost_{h}h_metrics.json", "w") as f:
        json.dump(r, f, indent=2)

# ===== 2. LightGBM / HistGradientBoost =====
print("\n2. LightGBM / HistGradientBoost")
hgb_available = True
try:
    import lightgbm as lgb
except ImportError:
    hgb_available = False
    print("LightGBM not available")

hgb_r = {}
for h in [1, 3, 6]:
    print(f"   {h}h ahead...")
    cols = [c for c in feature_cols if ('lag_' in c or 'rolling_' in c)]
    common = min(len(train_df), len(val_df), len(test_df))
    Xtr = train_df[cols].iloc[:common].values
    Xvl = val_df[cols].iloc[:common].values
    Xte = test_df[cols].iloc[:common].values
    yt = train_df['flow_speed_kms'].values[:common]
    yv = val_df['flow_speed_kms'].values[:common]
    yt_te = test_df['flow_speed_kms'].values[:common]

    if hgb_available:
        md = lgb.LGBMRegressor(
            n_estimators=200, max_depth=-1, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1
        )
    else:
        from sklearn.ensemble import HistGradientBoostingRegressor as HG
        md = HG(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42)
    md.fit(Xtr, yt, eval_set=[(Xvl, yv)])

    r = {
        "train": eval_m(yt, md.predict(Xtr), "train"),
        "val": eval_m(yv, md.predict(Xvl), "val"),
        "test": eval_m(yt_te, md.predict(Xte), "test")
    }
    name = "lightgbm" if hgb_available else "hgb"
    hgb_r[f"{h}h"] = r
    print(f"   Test: MAE={r['test']['MAE']:.2f} RMSE={r['test']['RMSE']:.2f} R2={r['test']['R2']:.4f}")
    joblib.dump(md, MODELS_DIR / f"{name}_{h}h_model.save")
    with open(METRICS_DIR / f"{name}_{h}h_metrics.json", "w") as f:
        json.dump(r, f, indent=2)

# ===== 3. Random Forest =====
print("\n3. Random Forest Regressor")
rf_r = {}
for h in [1, 3, 6]:
    print(f"   {h}h ahead...")
    cols = [c for c in feature_cols if ('lag_' in c or 'rolling_' in c)]
    common = min(len(train_df), len(val_df), len(test_df))
    Xtr = train_df[cols].iloc[:common].values
    Xvl = val_df[cols].iloc[:common].values
    Xte = test_df[cols].iloc[:common].values
    m = RandomForestRegressor(
        n_estimators=200, max_depth=20, min_samples_leaf=5,
        random_state=42, n_jobs=-1, verbose=0
    )
    m.fit(Xtr, train_df['flow_speed_kms'].values[:common])

    r = {
        "train": eval_m(train_df['flow_speed_kms'].values[:common], m.predict(Xtr), "train"),
        "val": eval_m(val_df['flow_speed_kms'].values[:common], m.predict(Xvl), "val"),
        "test": eval_m(test_df['flow_speed_kms'].values[:common], m.predict(Xte), "test")
    }
    rf_r[f"{h}h"] = r
    print(f"   Test: MAE={r['test']['MAE']:.2f} RMSE={r['test']['RMSE']:.2f} R2={r['test']['R2']:.4f}")
    joblib.dump(m, MODELS_DIR / f"random_forest_{h}h_model.save")
    with open(METRICS_DIR / f"random_forest_{h}h_metrics.json", "w") as f:
        json.dump(r, f, indent=2)

# ===== 4. GRU Neural Network =====
print("\n4. GRU Neural Network")
gru_r = {}
for h in [1, 3, 6]:
    print(f"   {h}h ahead, sequence=24h...")
    lag_cols = [c for c in feature_cols if 'lag_' in c]
    common = min(len(train_df), len(val_df), len(test_df))
    avail = [c for c in lag_cols if c in train_df.columns]
    if len(avail) == 0:
        print("   No lag features available")
        continue
    tr_flat = train_df[avail].iloc[:common].values
    vl_flat = val_df[avail].iloc[:common].values
    te_flat = test_df[avail].iloc[:common].values

    def seqs(X, y, sl=24):
        xs, ys = [], []
        for i in range(len(X) - sl):
            xs.append(X[i:(i+sl)])
            ys.append(y[i+sl])
        return np.array(xs), np.array(ys)

    tr_x, tr_y = seqs(tr_flat, train_df['flow_speed_kms'].values[:common])
    vl_x, vl_y = seqs(vl_flat, val_df['flow_speed_kms'].values[:common])
    te_x, te_y = seqs(te_flat, test_df['flow_speed_kms'].values[:common])
    print(f"   Sequence shape: {tr_x.shape}")

    if len(tr_x) > 0:
        mdl = models.Sequential([
            layers.GRU(64, return_sequences=True, input_shape=(24, len(avail))),
            layers.Dropout(0.2),
            layers.GRU(32),
            layers.Dropout(0.2),
            layers.Dense(16, activation='relu'),
            layers.Dense(1)
        ])
        mdl.compile(optimizer='adam', loss='mae', metrics=['mae'])

        hist = mdl.fit(
            tr_x, tr_y, validation_data=(vl_x, vl_y),
            epochs=50, batch_size=64, verbose=0,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)]
        )

        r = {
            "train": eval_m(tr_y, mdl.predict(tr_x, verbose=0).flatten(), "train"),
            "val": eval_m(vl_y, mdl.predict(vl_x, verbose=0).flatten(), "val"),
            "test": eval_m(te_y, mdl.predict(te_x, verbose=0).flatten(), "test")
        }
        gru_r[f"{h}h"] = r
        print(f"   Test: MAE={r['test']['MAE']:.2f} RMSE={r['test']['RMSE']:.2f} R2={r['test']['R2']:.4f}")
        mdl.save(MODELS_DIR / f"gru_{h}h_model.h5")
        with open(METRICS_DIR / f"gru_{h}h_metrics.json", "w") as f:
            json.dump(r, f, indent=2)
    else:
        print("   Not enough sequences for GRU")

# ===== 5. TCN =====
print("\n5. TCN Temporal Conv Net")
tcn_r = {}
for h in [1, 3, 6]:
    print(f"   {h}h ahead, sequence=24h...")
    lag_cols = [c for c in feature_cols if 'lag_' in c]
    common = min(len(train_df), len(val_df), len(test_df))
    avail = [c for c in lag_cols if c in train_df.columns]
    if len(avail) == 0:
        print("   No lag features available")
        continue
    tr_flat = train_df[avail].iloc[:common].values
    vl_flat = val_df[avail].iloc[:common].values
    te_flat = test_df[avail].iloc[:common].values

    def seqs_tcn(X, y, sl=24):
        xs, ys = [], []
        for i in range(len(X) - sl):
            xs.append(X[i:(i+sl)])
            ys.append(y[i+sl])
        return np.array(xs), np.array(ys)

    tr_x, tr_y = seqs_tcn(tr_flat, train_df['flow_speed_kms'].values[:common])
    vl_x, vl_y = seqs_tcn(vl_flat, val_df['flow_speed_kms'].values[:common])
    te_x, te_y = seqs_tcn(te_flat, test_df['flow_speed_kms'].values[:common])
    print(f"   Sequence shape: {tr_x.shape}")

    if len(tr_x) > 0:
        inputs = layers.Input(shape=(24, len(avail)))
        x = inputs
        for i in range(3):
            dilation = 2**i
            conv = layers.Conv1D(64, 3, dilation_rate=dilation, padding='causal')(x)
            x = layers.Activation('relu')(conv)
            x = layers.Dropout(0.1)(x)
        x = layers.GlobalMaxPooling1D()(x)
        x = layers.Dense(16, activation='relu')(x)
        outputs = layers.Dense(1)(x)
        mdl = models.Model(inputs, outputs)
        mdl.compile(optimizer='adam', loss='mae', metrics=['mae'])

        hist = mdl.fit(
            tr_x, tr_y, validation_data=(vl_x, vl_y),
            epochs=50, batch_size=64, verbose=0,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)]
        )

        r = {
            "train": eval_m(tr_y, mdl.predict(tr_x, verbose=0).flatten(), "train"),
            "val": eval_m(vl_y, mdl.predict(vl_x, verbose=0).flatten(), "val"),
            "test": eval_m(te_y, mdl.predict(te_x, verbose=0).flatten(), "test")
        }
        tcn_r[f"{h}h"] = r
        print(f"   Test: MAE={r['test']['MAE']:.2f} RMSE={r['test']['RMSE']:.2f} R2={r['test']['R2']:.4f}")
        mdl.save(MODELS_DIR / f"tcn_{h}h_model.h5")
        with open(METRICS_DIR / f"tcn_{h}h_metrics.json", "w") as f:
            json.dump(r, f, indent=2)

# ===== ENSEMBLE OPTIMIZATION =====
print("\n" + "="*60)
print("ENSEMBLE OPTIMIZATION")
print("="*60)

# Collect validation MAE for each model
meta = {}
for name, r in {**xgb_r, **hgb_r, **rf_r}.items():
    meta[name] = {"val_mae": r["val"]["MAE"], "val_rmse": r["val"]["RMSE"]}

# Select top 2 by validation MAE
sorted_m = sorted(meta.items(), key=lambda x: x[1]["val_mae"])
top2_names = [n for n, _ in sorted_m[:2]]
print(f"Top 2 models by validation MAE: {top2_names}")

# Load top 2 models
def load_model_by_name(name):
    p = MODELS_DIR / f"{name}3h_model.save"
    if p.exists():
        return joblib.load(p)
    matches = list(MODELS_DIR.glob(f"{name}*"))
    if matches:
        return joblib.load(matches[0])
    return None

m1 = load_model_by_name(top2_names[0])
m2 = load_model_by_name(top2_names[1])

if m1 is None or m2 is None:
    print("ERROR: Could not load top 2 models")
    exit(1)

common = min(len(train_df), len(val_df), len(test_df))
Xv = val_df[[c for c in feature_cols if ('lag_' in c or 'rolling_' in c)]].iloc[:common].values
p1v = m1.predict(Xv).flatten()
p2v = m2.predict(Xv).flatten()

# Optimize ensemble weight on validation set
def ens_mae(w, p1, p2, t):
    return mean_absolute_error(t, w*p1 + (1-w)*p2)

res = minimize_scalar(ens_mae, args=(p1v, p2v, val_df['flow_speed_kms'].values[:common]), bounds=[(0,1)], method='bounded')
w_opt = res.x

# Evaluate ensemble on test set
Xt = test_df[[c for c in feature_cols if ('lag_' in c or 'rolling_' in c)]].iloc[:common].values
p1t = m1.predict(Xt).flatten()
p2t = m2.predict(Xt).flatten()
et = w_opt * p1t + (1-w_opt) * p2t
ens_mae_t = mean_absolute_error(test_df['flow_speed_kms'].values[:common], et)

# Individual test MAEs
inds = {}
for name in top2_names:
    mp = load_model_by_name(name)
    if mp is not None:
        inds[name] = mean_absolute_error(test_df['flow_speed_kms'].values[:common], mp.predict(Xt).flatten())

sa_mae = mean_absolute_error(test_df['flow_speed_kms'].values[:common], (p1t + p2t) / 2)
per_mae = mean_absolute_error(test_df['flow_speed_kms'].values[1:common+1], test_df['flow_speed_kms'].values[:common])

er = {
    "top2": top2_names,
    "weight": float(w_opt),
    "ens_mae_val": float(res.fun),
    "ens_mae_test": float(ens_mae_t),
    "inds_mae": {k: float(v) for k,v in inds.items()},
    "simple_avg_mae": float(sa_mae),
    "persistence_mae": float(per_mae),
    "beats_individual": bool(ens_mae_t < min(inds.values())),
    "beats_avg": bool(ens_mae_t < sa_mae),
    "beats_persistence": bool(ens_mae_t < per_mae)
}
with open(METRICS_DIR / "ensemble_results.json", "w") as f:
    json.dump(er, f, indent=2)

print(f"\nEnsemble results:")
print(f"  Top 2 models: {top2_names[0]} and {top2_names[1]}")
print(f"  Optimal weight (model 1): {w_opt:.4f}")
print(f"  Val MAE: {res.fun:.2f}")
print(f"  Test MAE: {ens_mae_t:.2f}")
print(f"  Individual test MAEs: { {k: f'{v:.2f}' for k,v in inds.items()} }")
print(f"  Simple average: {sa_mae:.2f}")
print(f"  Persistence: {per_mae:.2f}")
print(f"  Beats strongest individual: {er['beats_individual']}")
print(f"  Beats simple average: {er['beats_avg']}")
print(f"  Beats persistence: {er['beats_persistence']}")

# Save individual model metrics JSONs for reference
for name, r in {**xgb_r, **hgb_r, **rf_r}.items():
    with open(METRICS_DIR / f"{name}_summary.json", "w") as f:
        json.dump(r, f, indent=2)

print("\n" + "="*60)
print("OMNI MODEL TRAINING COMPLETE")
print("="*60)