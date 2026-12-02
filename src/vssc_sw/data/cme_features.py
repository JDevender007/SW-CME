"""Hourly CME-information features for the CME-aware solar-wind experiment (brief section 12).

Leakage contract
----------------
At forecast issue time t only the following may be used:
  * CMEs whose observation time is <= t
  * parameters of those CMEs (speed, width, acceleration, mass, halo flag)
  * an arrival time predicted by a CME model that was trained on events strictly
    before the evaluation period (the caller guarantees this)

The "next predicted arrival" is computed with an interval sweep, so a CME observed
after t can never contribute even if its predicted arrival is in the future.
"""
from __future__ import annotations

import heapq

import numpy as np
import pandas as pd

LOOKBACK_H = 720.0     # how far back to report "hours since last CME"
TRANSIT_WINDOW_H = 96.0  # a CME counts as "in transit" if its arrival is within this
COUNT_WINDOW_H = 72.0

CME_FEATURE_COLS = [
    "cme_hours_since_last",
    "cme_speed_last",
    "cme_width_last",
    "cme_accel_last",
    "cme_mass_log10_last",
    "cme_is_halo_last",
    "cme_count_72h",
    "cme_next_arrival_h",
    "cme_next_speed",
    "cme_next_width",
    "cme_in_transit",
    "cme_any_valid",
]


def build_cme_hourly_features(timestamps: pd.Series,
                              cme_catalog: pd.DataFrame,
                              predicted_arrivals: pd.DataFrame) -> pd.DataFrame:
    """Return one row per timestamp with past-only CME information.

    Parameters
    ----------
    timestamps : hourly UTC series (any order)
    cme_catalog : columns cme_id, observation_time, linear_speed_kms, width_deg,
                  accel_mss, mass_g, is_halo
    predicted_arrivals : columns cme_id, pred_arrival (UTC), pred_transit_hours
    """
    ts = pd.to_datetime(pd.Series(timestamps), utc=True).reset_index(drop=True)
    ts_naive = ts.dt.tz_localize(None)          # tz-naive UTC for fast numpy arithmetic
    order = np.argsort(ts_naive.to_numpy())
    t_sorted = ts_naive.iloc[order].reset_index(drop=True)

    cat = cme_catalog.copy()
    cat["observation_time"] = pd.to_datetime(cat["observation_time"], utc=True)
    cat = cat.merge(predicted_arrivals[["cme_id", "pred_arrival"]], on="cme_id", how="inner")
    cat["pred_arrival"] = pd.to_datetime(cat["pred_arrival"], utc=True)
    cat = cat.dropna(subset=["observation_time", "pred_arrival"]).sort_values("observation_time")
    cat = cat.reset_index(drop=True)

    obs = cat["observation_time"].dt.tz_localize(None).to_numpy()
    arr = cat["pred_arrival"].dt.tz_localize(None).to_numpy()
    speed = pd.to_numeric(cat["linear_speed_kms"], errors="coerce").to_numpy(dtype=float)
    width = pd.to_numeric(cat["width_deg"], errors="coerce").to_numpy(dtype=float)
    accel = pd.to_numeric(cat["accel_mss"], errors="coerce").to_numpy(dtype=float)
    mass = pd.to_numeric(cat["mass_g"], errors="coerce").to_numpy(dtype=float)
    mass = np.where(mass > 0, np.log10(np.clip(mass, 1e-12, None)), np.nan)
    halo = pd.to_numeric(cat["is_halo"], errors="coerce").fillna(0).to_numpy(dtype=float)

    tvals = t_sorted.to_numpy()
    n = len(tvals)
    out = np.full((n, len(CME_FEATURE_COLS)), np.nan, dtype=float)
    idx = {c: i for i, c in enumerate(CME_FEATURE_COLS)}

    # sweep for "next predicted arrival still in the future, from a CME already observed"
    heap: list[tuple] = []
    ptr = 0
    n_cat = len(obs)
    for i, t in enumerate(tvals):
        while ptr < n_cat and obs[ptr] <= t:
            heapq.heappush(heap, (arr[ptr], ptr))
            ptr += 1
        while heap and heap[0][0] <= t:
            heapq.heappop(heap)

        # last observed CME
        j = int(np.searchsorted(obs, t, side="right")) - 1
        if j >= 0:
            out[i, idx["cme_hours_since_last"]] = (t - obs[j]) / np.timedelta64(1, "h")
            out[i, idx["cme_speed_last"]] = speed[j]
            out[i, idx["cme_width_last"]] = width[j]
            out[i, idx["cme_accel_last"]] = accel[j]
            out[i, idx["cme_mass_log10_last"]] = mass[j]
            out[i, idx["cme_is_halo_last"]] = halo[j]
            out[i, idx["cme_any_valid"]] = 1.0
        else:
            out[i, idx["cme_hours_since_last"]] = LOOKBACK_H
            out[i, idx["cme_any_valid"]] = 0.0

        # CMEs observed in the last 72 h
        k0 = int(np.searchsorted(obs, t - np.timedelta64(int(COUNT_WINDOW_H), "h"), side="left"))
        k1 = int(np.searchsorted(obs, t, side="right"))
        out[i, idx["cme_count_72h"]] = float(k1 - k0)

        # soonest predicted arrival that is still ahead of t
        if heap:
            a, k = heap[0]
            hours = (a - t) / np.timedelta64(1, "h")
            out[i, idx["cme_next_arrival_h"]] = hours
            out[i, idx["cme_next_speed"]] = speed[k]
            out[i, idx["cme_next_width"]] = width[k]
            out[i, idx["cme_in_transit"]] = 1.0 if 0.0 < hours <= TRANSIT_WINDOW_H else 0.0
        else:
            out[i, idx["cme_next_arrival_h"]] = TRANSIT_WINDOW_H
            out[i, idx["cme_in_transit"]] = 0.0

    res = pd.DataFrame(out, columns=CME_FEATURE_COLS)

    # restore caller order
    inv = np.empty(n, dtype=int)
    inv[order] = np.arange(n)
    res = res.iloc[inv].reset_index(drop=True)
    res.insert(0, "timestamp_utc", ts)
    return res


def cme_window_mask(timestamps: pd.Series, matched: pd.DataFrame) -> np.ndarray:
    """True where a timestamp falls inside an independently observed ICME interval."""
    ts = pd.to_datetime(pd.Series(timestamps), utc=True).dt.tz_localize(None).to_numpy()
    mask = np.zeros(len(ts), dtype=bool)
    starts = pd.to_datetime(matched["icme_start"], utc=True).dt.tz_localize(None).to_numpy()
    ends = pd.to_datetime(matched["icme_end"], utc=True).dt.tz_localize(None).to_numpy()
    for s, e in zip(starts, ends, strict=True):
        if pd.isna(s) or pd.isna(e):
            continue
        mask |= (ts >= s) & (ts <= e)
    return mask
