"""Multi-target feature/target builder for the four OMNI parameters required by the brief.

Parameters: Vsw (km/s), Np (cm^-3), |B| (nT), Bz-GSM (nT).

Leakage rules enforced here:
  * every lag/rolling feature is strictly PAST-only (shift(+k), rolling on past window)
  * targets are the observation at t+h, built AFTER the chronological split so the
    last h rows of a split never borrow a target from the next split
  * no centred rolling window is used anywhere
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# the four forecast parameters of the brief
PARAMS = {
    "flow_speed_kms": {"label": "Vsw", "unit": "km/s"},
    "proton_density_cm3": {"label": "Np", "unit": "cm^-3"},
    "b_field_mag_avg_nt": {"label": "|B|", "unit": "nT"},
    "bz_gsm_nt": {"label": "Bz", "unit": "nT"},
}

LAGS = (1, 3, 6, 12, 24, 48)
ROLLS = (6, 12, 24)
HORIZONS = (1, 3, 6)

# activity bins used for the quiet / disturbed breakdown (actual Vsw at target time)
ACTIVITY_BINS = (
    ("quiet", -np.inf, 400.0),
    ("disturbed", 400.0, 600.0),
    ("storm", 600.0, np.inf),
)


def load_omni_clean(parquet_path) -> pd.DataFrame:
    """Load the raw OMNI clean table and enforce hourly ordering."""
    df = pd.read_parquet(parquet_path)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = (df.drop_duplicates(subset="timestamp_utc")
            .sort_values("timestamp_utc")
            .reset_index(drop=True))
    return df


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Past-only feature matrix shared by every parameter (fair comparison)."""
    out = pd.DataFrame(index=df.index)
    out["timestamp_utc"] = df["timestamp_utc"]

    # instantaneous state (available at t) — the same physical block used by Dataset A
    base_extra = ["sigma_b_mag_nt", "proton_temperature_k", "alpha_to_proton_ratio",
                  "flow_pressure_npa", "plasma_beta", "kp_index", "dst_index_nt",
                  "ap_index_nt", "ae_index_nt"]
    for c in PARAMS:
        out[c] = df[c].astype(float)
    for c in base_extra:
        if c in df.columns:
            out[c] = df[c].astype(float)

    # past lags and past-only rolling statistics
    for c in PARAMS:
        s = df[c].astype(float)
        for k in LAGS:
            out[f"{c}_lag_{k}h"] = s.shift(k)
        for w in ROLLS:
            out[f"{c}_roll_mean_{w}h"] = s.shift(1).rolling(w, min_periods=max(2, w // 3)).mean()
            out[f"{c}_roll_std_{w}h"] = s.shift(1).rolling(w, min_periods=max(2, w // 3)).std()

    # calendar is known in advance; sine/cosine encoding avoids a 23->0 jump
    ts = df["timestamp_utc"]
    out["hour_sin"] = np.sin(2 * np.pi * ts.dt.hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * ts.dt.hour / 24.0)
    out["dow_sin"] = np.sin(2 * np.pi * ts.dt.dayofweek / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * ts.dt.dayofweek / 7.0)

    feature_cols = [c for c in out.columns if c != "timestamp_utc"]
    return out, feature_cols


def split_by_years(df: pd.DataFrame, train_end: int, val_end: int) -> dict:
    """Chronological, non-overlapping partitions by calendar year."""
    y = df["timestamp_utc"].dt.year
    parts = {
        "train": df[y <= train_end],
        "val": df[(y > train_end) & (y <= val_end)],
        "test": df[y > val_end],
    }
    for k in parts:
        parts[k] = parts[k].reset_index(drop=True)
    assert parts["train"]["timestamp_utc"].max() < parts["val"]["timestamp_utc"].min()
    assert parts["val"]["timestamp_utc"].max() < parts["test"]["timestamp_utc"].min()
    return parts


def add_targets(df: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    """target_<param>_<h>h = value at t+h, computed inside the split only."""
    out = df.copy()
    for c in PARAMS:
        for h in horizons:
            out[f"target_{c}_{h}h"] = out[c].shift(-h)
    return out


def activity_mask(y_true: np.ndarray, name: str) -> np.ndarray:
    for label, lo, hi in ACTIVITY_BINS:
        if label == name:
            return (y_true > lo) & (y_true <= hi)
    raise ValueError(name)
