"""Drag-based CME transit model (stage 58, DEC-099).

One-dimensional drag propagation (Vršnak-style): dv/dt = -gamma (v - w) |v - w|
with gamma in 1/km, v0 the catalogue linear speed and w the ambient solar-wind
speed. Integration is explicit Euler at 0.25 h steps (vectorised across
events); the transit time is the linearly interpolated first crossing of 1 AU.
gamma = 0 reduces to constant-speed propagation; v0 == w reduces to AU / w.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

AU_KM = 149_597_870.7
GAMMA_GRID = tuple(float(g) for g in np.logspace(-8.5, -6.5, 21))


def transit_hours_drag(v0_kms, w_kms, gamma: float, dt_h: float = 0.25,
                       max_h: float = 400.0) -> np.ndarray:
    """Transit hours for arrays of (v0, w) in km/s at scalar gamma (1/km)."""
    v = np.asarray(v0_kms, dtype=float) * 3600.0   # km/h
    w = np.asarray(w_kms, dtype=float) * 3600.0
    x = np.zeros_like(v)
    t = np.zeros_like(v)
    out = np.full(v.shape, float(max_h))
    active = np.isfinite(v) & np.isfinite(w)
    steps = int(max_h / dt_h)
    for _ in range(steps):
        if not active.any():
            break
        a = -gamma * (v - w) * np.abs(v - w)
        x_new = x + v * dt_h
        crossed = active & (x_new >= AU_KM)
        if crossed.any():
            frac = (AU_KM - x[crossed]) / np.maximum(v[crossed] * dt_h, 1e-12)
            out[crossed] = t[crossed] + frac * dt_h
            active[crossed] = False
        v = v + a * dt_h
        x = x_new
        t = t + dt_h
    return out


def fit_gamma(v0_kms, w_kms, y_true_h, grid=GAMMA_GRID) -> dict:
    """Select gamma on TRAIN events only (min MAE); the curve travels with the result."""
    v0 = np.asarray(v0_kms, dtype=float)
    w = np.asarray(w_kms, dtype=float)
    y = np.asarray(y_true_h, dtype=float)
    curve = []
    best_gamma, best_mae = None, float("inf")
    for g in grid:
        pred = transit_hours_drag(v0, w, float(g))
        mae = float(np.mean(np.abs(y - pred)))
        curve.append({"gamma_per_km": float(g), "train_mae_h": mae})
        if mae < best_mae:
            best_mae, best_gamma = mae, float(g)
    return {"gamma": best_gamma, "train_mae_h": best_mae, "curve": curve}


CARRINGTON_DAYS = 27.2753


def ambient_profile_matrix(event_times, omni_times, omni_speed_kms,
                           dt_h: float = 0.25, max_h: float = 400.0,
                           shift_days: float = CARRINGTON_DAYS) -> np.ndarray:
    """Ambient wind along each trajectory from the previous Carrington rotation.

    ``w[i, k]`` is the OMNI speed at ``t_event[i] + k*dt_h - shift_days`` by
    linear interpolation of the hourly series (gaps interpolated linearly,
    edges clamped). Causal for transit ages < shift (every primary transit).
    """
    t_sec = pd.to_datetime(omni_times, utc=True).astype("int64") / 1e9
    v = np.asarray(omni_speed_kms, dtype=float)
    ok = np.isfinite(v)
    t_fill = np.interp(t_sec, t_sec[ok], v[ok])
    steps = int(max_h / dt_h)
    taus = np.arange(steps + 1) * dt_h * 3600.0
    ev_sec = pd.to_datetime(event_times, utc=True).astype("int64") / 1e9
    W = np.empty((len(ev_sec), steps + 1))
    shift_sec = shift_days * 86400.0
    for i, t0s in enumerate(ev_sec):
        W[i] = np.interp(t0s + taus - shift_sec, t_sec, t_fill)
    return W


def transit_hours_drag_profile(v0_kms, w_matrix_kms, gamma: float,
                               dt_h: float = 0.25, max_h: float = 400.0) -> np.ndarray:
    """Drag transit with a time-varying ambient profile (n_events, n_steps) km/s."""
    v = np.asarray(v0_kms, dtype=float) * 3600.0
    W = np.asarray(w_matrix_kms, dtype=float) * 3600.0
    x = np.zeros_like(v)
    t = np.zeros_like(v)
    out = np.full(v.shape, float(max_h))
    active = np.isfinite(v) & np.isfinite(W[:, 0])
    steps = W.shape[1] - 1
    for k in range(steps):
        if not active.any():
            break
        w = W[:, k]
        a = -gamma * (v - w) * np.abs(v - w)
        x_new = x + v * dt_h
        crossed = active & (x_new >= AU_KM)
        if crossed.any():
            frac = (AU_KM - x[crossed]) / np.maximum(v[crossed] * dt_h, 1e-12)
            out[crossed] = t[crossed] + frac * dt_h
            active[crossed] = False
        v = np.where(active, v + a * dt_h, v)
        x = x_new
        t = t + dt_h
    return out


def fit_gamma_profile(v0_kms, w_matrix_kms, y_true_h, grid=GAMMA_GRID) -> dict:
    """Select gamma on TRAIN events only for the ambient-profile model."""
    v0 = np.asarray(v0_kms, dtype=float)
    W = np.asarray(w_matrix_kms, dtype=float)
    y = np.asarray(y_true_h, dtype=float)
    curve = []
    best_gamma, best_mae = None, float("inf")
    for g in grid:
        pred = transit_hours_drag_profile(v0, W, float(g))
        mae = float(np.mean(np.abs(y - pred)))
        curve.append({"gamma_per_km": float(g), "train_mae_h": mae})
        if mae < best_mae:
            best_mae, best_gamma = mae, float(g)
    return {"gamma": best_gamma, "train_mae_h": best_mae, "curve": curve}
