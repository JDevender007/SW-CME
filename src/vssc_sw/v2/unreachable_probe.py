"""Validation-only attempt on the 17 unreachable cells (stage 51, DEC-082).

Two ingredients the stage-33 ceiling analysis did not include, tested together
because DEC-082 registers them as one measurement:

* stronger tuned boosters (deeper LightGBM/XGBoost at lower learning rates,
  histogram gradient boosting) fitted as residual models like the committed
  cells - a capacity/regularisation point the frozen forms do not occupy;
* genuinely new causal information: the four parameters lagged 72 h, 168 h
  and 648 h (3-day, 7-day and 27-day recurrence), taken by exact timestamp
  from the hourly OMNI series. The 64-feature dataset's longest lag is 48 h,
  so these columns are not linear combinations of existing ones.

Everything is fitted on train and compared on validation only. The test split
is never read by this module, so the probe cannot contaminate it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import tree_device
from .models import SEED
from .rate_features import PARAM_ORDER

LONG_LAGS_H = (72, 168, 648)
PROMISING_PCT = 2.0


def longlag_columns(params=PARAM_ORDER, lags=LONG_LAGS_H) -> list[str]:
    """Column names for the long-lag block (disjoint from the 64 features)."""
    return [f"{p}_lag_{k}h" for p in params for k in lags]


def add_longlags(frame: pd.DataFrame, omni: pd.DataFrame,
                 params=PARAM_ORDER, lags=LONG_LAGS_H) -> tuple[pd.DataFrame, list[str]]:
    """Append exact-timestamp long lags of ``params`` from the hourly series.

    ``omni`` must carry ``timestamp_utc`` and the parameter columns. The value
    at row time t for lag k is the series value at t-k hours exactly; a missing
    hour yields NaN rather than a nearer neighbour, so no future or stale
    observation can enter. Only timestamps at or before t are ever read.
    """
    if "timestamp_utc" not in omni.columns:
        raise KeyError("long-lag source needs a timestamp_utc column")
    missing = [p for p in params if p not in omni.columns]
    if missing:
        raise KeyError(f"long-lag source is missing parameters: {missing}")
    series = omni.set_index("timestamp_utc").sort_index()
    ts = pd.DatetimeIndex(frame["timestamp_utc"])
    out = frame.copy()
    cols = longlag_columns(params, lags)
    for p in params:
        col = series[p].astype(float)
        for k in lags:
            out[f"{p}_lag_{k}h"] = col.reindex(ts - pd.Timedelta(hours=int(k))).to_numpy()
    return out, cols


def make_tuned_lightgbm(seed: int = SEED):
    """Deeper, slower LightGBM than the frozen form (63 leaves, lr 0.03, 1500 rounds)."""
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=1500, learning_rate=0.03, num_leaves=63,
                         min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
                         random_state=seed, n_jobs=-1, verbosity=-1)


def make_tuned_xgboost(seed: int = SEED):
    """Deeper, slower XGBoost than the frozen form (depth 8, lr 0.03, 1200 rounds)."""
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=1200, learning_rate=0.03, max_depth=8,
                        subsample=0.8, colsample_bytree=0.8, random_state=seed,
                        n_jobs=-1, tree_method="hist", device=tree_device())


def make_hgb(seed: int = SEED):
    """Histogram gradient boosting reference (800 iterations, 63 leaves)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=800, learning_rate=0.05,
                                         max_leaf_nodes=63, min_samples_leaf=20,
                                         random_state=seed)


def ensemble_mean(preds) -> np.ndarray:
    """Unweighted mean of equal-length prediction vectors."""
    arrs = [np.asarray(p, dtype=float) for p in preds]
    if not arrs:
        raise ValueError("ensemble needs at least one prediction vector")
    if len({a.size for a in arrs}) != 1:
        raise ValueError("ensemble members must have identical length")
    return np.mean(arrs, axis=0)
