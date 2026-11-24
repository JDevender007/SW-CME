"""CME module: load CDAW catalog + ICME-matched events (copied from validated prior project)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import load_config, paths

CME_COLS = [
    "linear_speed_kms", "speed2_final_kms", "width_deg", "central_pa_deg",
    "mpa_deg", "accel_mss", "is_halo",
]


def load_matched() -> pd.DataFrame:
    """623 CDAW<->ICME matched events with transit_hours target."""
    p = paths()["cme_dir"] / "matched_events.parquet"
    df = pd.read_parquet(p)
    for c in ("arrival_time", "cme_observation_time"):
        df[c] = pd.to_datetime(df[c], utc=True)
    return df


def scope_events(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Filter to project scope: quality >= threshold, arrivals within AIA era years."""
    cfg = load_config()["cme"]
    if df is None:
        df = load_matched()
    m = (df["quality"] >= cfg["quality_min"]) & \
        (df["arrival_time"].dt.year >= cfg["year_start"]) & \
        (df["arrival_time"].dt.year <= cfg["year_end"])
    out = df[m].copy().sort_values("arrival_time").reset_index(drop=True)
    return out


def feature_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list]:
    """Design matrix + transit target. No leakage: only eruption-time observable features."""
    feats = df[CME_COLS].copy()
    feats["is_halo"] = pd.to_numeric(feats["is_halo"], errors="coerce").fillna(0).astype(int)
    feats["mass_log10"] = np_log10(df["mass_g"])
    feats["hour_of_day"] = df["cme_observation_time"].dt.hour
    feats["day_of_year"] = df["cme_observation_time"].dt.dayofyear
    feats["month"] = df["cme_observation_time"].dt.month
    y = df["transit_hours"].astype(float)
    cols = list(feats.columns)
    mask = feats.notna().all(axis=1) & y.notna()
    return feats[mask].reset_index(drop=True), y[mask].reset_index(drop=True), cols


def np_log10(s: pd.Series) -> pd.Series:
    import numpy as np
    v = pd.to_numeric(s, errors="coerce")
    out = np.log10(v.where(v > 0))
    return out


def chronological_split(df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15):
    """Time-ordered split by arrival_time (no shuffle)."""
    n = len(df)
    n_tr = int(n * train_frac)
    n_va = int(n * val_frac)
    return df.iloc[:n_tr].copy(), df.iloc[n_tr:n_tr + n_va].copy(), df.iloc[n_tr + n_va:].copy()
