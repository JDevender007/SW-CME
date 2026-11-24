"""AIA cadence gate (DEC-009): does the existing daily AIA imagery add skill at +24..+96 h?

The comparison is deliberately conservative:
  * AIA is aligned with the solar-wind propagation delay tau = 1 AU / v(t),
  * only the latest image at or before (t - tau) is used (no interpolation forward),
  * the OMNI-only and OMNI+AIA models are fitted on exactly the same rows,
  * the skill difference is tested with a paired moving-block bootstrap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

AU_KM = 149597870.7
TOLERANCE_DAYS = 7


def align_aia(omni: pd.DataFrame, aia: pd.DataFrame,
              speed_col: str = "flow_speed_kms", min_speed: float = 50.0) -> pd.DataFrame:
    aia = aia.copy()
    aia["date"] = pd.to_datetime(aia["date"]).dt.tz_localize(None).dt.normalize()
    aia = aia.sort_values("date").drop_duplicates("date")
    aia_cols = [c for c in aia.columns if c.startswith(("c193_", "c211_"))]

    left = pd.DataFrame({
        "timestamp_utc": pd.to_datetime(omni["timestamp_utc"]).dt.tz_localize(None),
        "v": np.maximum(omni[speed_col].astype(float).ffill().to_numpy(), min_speed),
    })
    tau = pd.to_timedelta(AU_KM / left["v"].to_numpy() / 86400.0, unit="D")
    left["img_date"] = left["timestamp_utc"] - tau
    left = left.sort_values("img_date")
    merged = pd.merge_asof(left, aia[["date"] + aia_cols], left_on="img_date",
                           right_on="date", direction="backward",
                           tolerance=pd.Timedelta(days=TOLERANCE_DAYS))
    merged["has_image"] = merged["date"].notna()
    return merged[["timestamp_utc", "has_image"] + aia_cols].reset_index(drop=True)


def paired_block_delta(y, p_a, p_b, block: int = 24, n_boot: int = 500, seed: int = 42):
    """Bootstrap CI of MAE(b) - MAE(a). Negative means model b is better."""
    y, p_a, p_b = (np.asarray(v, dtype=float) for v in (y, p_a, p_b))
    ok = np.isfinite(y) & np.isfinite(p_a) & np.isfinite(p_b)
    y, p_a, p_b = y[ok], p_a[ok], p_b[ok]
    n = y.size
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    vals = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        vals[i] = np.mean(np.abs(y[idx] - p_b[idx])) - np.mean(np.abs(y[idx] - p_a[idx]))
    delta = float(np.mean(np.abs(y - p_b)) - np.mean(np.abs(y - p_a)))
    return {"delta_mae": delta, "ci_low": float(np.percentile(vals, 2.5)),
            "ci_high": float(np.percentile(vals, 97.5)), "n": int(n),
            "significant": bool(np.percentile(vals, 97.5) < 0 or np.percentile(vals, 2.5) > 0)}
