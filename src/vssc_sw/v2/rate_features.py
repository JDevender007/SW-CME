"""Rate-of-change features for the optional W-06 experiment (DEC-078).

The block is deliberately minimal and stated a priori: for each of the four
core parameters and each lag in ``RATE_LAGS_H``, the first difference between
the instantaneous value and the already-computed lag column,

    diff_<param>_<k>h = x_<param>(t) - x_<param>(t-k)

Every operand is a column the frozen 64-feature dataset already carries, so
the block is causal by construction and adds no new source data. It is also
an exact linear combination of two existing columns, which fixes the honest
expectation before any fit: the ridge feature span does not grow (only its
penalty geometry moves), so any real effect must come through LightGBM's
split geometry. Stage 49 measures exactly that, on identical rows, and adopts
nothing either way.
"""
from __future__ import annotations

import pandas as pd

PARAM_ORDER = ("flow_speed_kms", "proton_density_cm3",
               "b_field_mag_avg_nt", "bz_gsm_nt")
#: lags matching the five forecast horizons of the core dataset
RATE_LAGS_H = (1, 3, 6, 12, 24)


def rate_columns(params=PARAM_ORDER, lags=RATE_LAGS_H) -> list[str]:
    """The 20 diff column names, parameter-major then lag ascending."""
    return [f"diff_{p}_{k}h" for p in params for k in lags]


def add_rate_features(frame: pd.DataFrame, params=PARAM_ORDER,
                      lags=RATE_LAGS_H) -> tuple[pd.DataFrame, list[str]]:
    """Append the difference columns to a copy of ``frame`` and return them.

    Raises ``KeyError`` if an instantaneous or lag column is absent, rather
    than silently producing an all-NaN block. A missing operand on a row
    propagates to NaN in that row's difference, which the frozen pipelines
    (median imputation for ridge, native NaN handling for LightGBM) already
    tolerate on the base features.
    """
    cols = rate_columns(params, lags)
    missing = [c for p in params for c in (p,) + tuple(f"{p}_lag_{k}h" for k in lags)
               if c not in frame.columns]
    if missing:
        raise KeyError(f"rate features need columns that are absent: {missing}")
    out = frame.copy()
    for p in params:
        cur = out[p].astype(float)
        for k in lags:
            out[f"diff_{p}_{k}h"] = cur - out[f"{p}_lag_{k}h"].astype(float)
    return out, cols
