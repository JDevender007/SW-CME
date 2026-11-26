"""Solar->L1 propagation-delay alignment between daily AIA images and hourly OMNI rows.

tau_days(t) = 1 AU / v_sw(t) ; image used for target time t is the latest daily image
at or before (t - tau). Naive ablation uses tau = 0 (same calendar day, backward).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import load_config

AU_KM = 149597870.7
TS = "timestamp_utc"


def tau_days(speed_kms: np.ndarray, min_speed: float = 50.0) -> np.ndarray:
    v = np.maximum(np.asarray(speed_kms, dtype=float), min_speed)
    return AU_KM / v / 86400.0


def align(omni: pd.DataFrame, images_wide: pd.DataFrame, delay: bool = True,
          speed_col: str = "flow_speed_kms", tolerance_days: int | None = None) -> pd.DataFrame:
    """Attach AIA feature columns to each OMNI row via backward as-of merge on image date.

    images_wide: one row per `date` (str YYYY-MM-DD) with c193_*/c211_* columns.
    Returns omni rows (sorted) with image features + meta columns:
      img_target_date (date used), img_date_actual (merged image date), tau_days, delay_applied
    """
    cfg = load_config()
    tol = tolerance_days or cfg["aia"]["delay"]["tolerance_days"]
    min_speed = cfg["aia"]["delay"]["min_speed_kms"]

    df = omni.sort_values(TS).reset_index(drop=True).copy()
    v = df[speed_col].ffill().bfill().fillna(400.0)
    tau = tau_days(v.to_numpy(), min_speed=min_speed) if delay else np.zeros(len(df))
    df["tau_days"] = tau
    df["delay_applied"] = bool(delay)
    target = df[TS] - pd.to_timedelta(tau, unit="D")
    df["img_target_date"] = target.dt.floor("D")

    img = images_wide.copy()
    img["img_dt"] = pd.to_datetime(img["date"]).dt.floor("D")
    img = img.sort_values("img_dt").reset_index(drop=True)
    feature_cols = [c for c in img.columns if c.startswith("c193_") or c.startswith("c211_")]

    # merge_asof on a helper key; keep original row index to reattach positionally
    left = pd.DataFrame({"_ts": target.to_numpy()}, index=df.index)
    left["_orig"] = left.index
    left = left.sort_values("_ts")
    right = img[["img_dt"] + feature_cols]
    merged = pd.merge_asof(
        left, right,
        left_on="_ts", right_on="img_dt",
        direction="backward",
        tolerance=pd.Timedelta(tol, unit="D"),
    ).set_index("_orig").reindex(df.index)

    out = df.copy()
    out["img_date_actual"] = merged["img_dt"].values
    for c in feature_cols:
        out[c] = merged[c].values
    missing = out["img_date_actual"].isna()
    out["aia_matched"] = ~missing
    return out


def common_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows with AIA match + all targets present (used for fair A/B/C comparison)."""
    tgt = [c for c in df.columns if c.startswith("target_speed_")]
    return df[df["aia_matched"] & df[tgt].notna().all(axis=1)].reset_index(drop=True)
