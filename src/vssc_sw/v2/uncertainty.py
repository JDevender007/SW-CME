"""Split-conformal intervals and probability calibration for the v2 tasks."""
from __future__ import annotations

import numpy as np
import pandas as pd


def conformal_quantile(residuals: np.ndarray, alpha: float) -> float:
    """Finite-sample split-conformal quantile: ceil((n+1)(1-alpha))-th smallest |r|."""
    r = np.sort(np.abs(np.asarray(residuals, dtype=float)))
    r = r[np.isfinite(r)]
    n = r.size
    if n == 0:
        return float("nan")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    return float(r[min(k, n) - 1])


def conformal_report(val_true, val_pred, test_true, test_pred, alphas=(0.10, 0.20)) -> dict:
    out = {}
    for a in alphas:
        q = conformal_quantile(np.asarray(val_true) - np.asarray(val_pred), a)
        lo = np.asarray(test_pred) - q
        hi = np.asarray(test_pred) + q
        y = np.asarray(test_true)
        cov = float(np.mean((y >= lo) & (y <= hi)))
        out[f"{int((1 - a) * 100)}pct"] = {
            "nominal": float(1 - a), "q": q, "coverage": cov,
            "mean_width": float(np.mean(hi - lo)),
            "n_test": int(len(y)),
            "under_covered": bool(cov < (1 - a) - 0.02),
        }
    return out


def conformal_report_rolling(test_true, test_pred, alphas=(0.10, 0.20)) -> dict:
    """Adaptive variant: quantile from the first half of the test period, coverage on the
    second half. No future data is used for the evaluated half, so this measures how much
    of a coverage miss is slow drift rather than a wrong method."""
    y = np.asarray(test_true, dtype=float)
    p = np.asarray(test_pred, dtype=float)
    n = y.size
    cut = n // 2
    out = {}
    for a in alphas:
        q = conformal_quantile(y[:cut] - p[:cut], a)
        lo, hi = p[cut:] - q, p[cut:] + q
        cov = float(np.mean((y[cut:] >= lo) & (y[cut:] <= hi)))
        out[f"{int((1 - a) * 100)}pct"] = {
            "nominal": float(1 - a), "q": q, "coverage_second_half": cov,
            "mean_width": float(np.mean(hi - lo)), "n_eval": int(n - cut),
        }
    return out


def calibrate_isotonic(val_p, val_y, test_p):
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(val_p, val_y)
    return iso.predict(test_p), iso


def ece(y, p, n_bins: int = 10) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            total += m.sum() / len(p) * abs(y[m].mean() - p[m].mean())
    return float(total)
