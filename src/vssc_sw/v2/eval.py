"""Evaluation utilities for the ISW-CME v2 pipeline.

Regression metrics include MAPE (because a 98 % *percentage-error* reading is
defensible for Vsw even where a 98 % R^2 is not) and a blocking bootstrap CI.
Classification metrics report PR-AUC and calibration/Brier, never accuracy alone
(DEC-010, master prompt 13.2).
"""
from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------------------
# Regression
# --------------------------------------------------------------------------------------

def _arr(a):
    return np.asarray(a, dtype=float)


def mae(y, p) -> float:
    return float(np.mean(np.abs(_arr(y) - _arr(p))))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((_arr(y) - _arr(p)) ** 2)))


def r2(y, p) -> float:
    y, p = _arr(y), _arr(p)
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return float("nan") if ss_tot == 0 else 1.0 - ss_res / ss_tot


def bias(y, p) -> float:
    return float(np.mean(_arr(p) - _arr(y)))


def mape(y, p, eps: float = 1e-6) -> float:
    y, p = _arr(y), _arr(p)
    denom = np.maximum(np.abs(y), eps)
    return float(np.mean(np.abs(y - p) / denom) * 100.0)


def skill_score(y, p, y_ref) -> float:
    """1 - MAE(model)/MAE(reference); positive means better than the reference.

    All three series are masked to rows where every one of them is finite, so a single
    missing reference value cannot turn the whole skill score into NaN.
    """
    y, p, y_ref = _arr(y), _arr(p), _arr(y_ref)
    ok = np.isfinite(y) & np.isfinite(p) & np.isfinite(y_ref)
    if not ok.any():
        return float("nan")
    y, p, y_ref = y[ok], p[ok], y_ref[ok]
    ref = mae(y, y_ref)
    return float("nan") if ref == 0 else 1.0 - mae(y, p) / ref


def metrics(y, p) -> dict:
    y, p = _arr(y), _arr(p)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if y.size == 0:
        return {"n": 0}
    return {"n": int(y.size), "MAE": mae(y, p), "RMSE": rmse(y, p),
            "R2": r2(y, p), "Bias": bias(y, p), "MAPE": mape(y, p)}


def block_bootstrap_ci(y, p, block: int = 24, n_boot: int = 500, seed: int = 42,
                       metric: str = "MAE") -> tuple[float, float]:
    """Moving-block bootstrap CI. block=24 h preserves the diurnal/autocorrelation scale."""
    y, p = _arr(y), _arr(p)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    n = y.size
    if n < block * 4:
        return (float("nan"), float("nan"))
    fn = {"MAE": mae, "RMSE": rmse}[metric]
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts_max = n - block
    vals = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, starts_max + 1, size=n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        vals[i] = fn(y[idx], p[idx])
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def block_bootstrap_ci_generic(y, p, fn, block: int = 24, n_boot: int = 400,
                               seed: int = 42) -> tuple[float, float]:
    """Moving-block bootstrap CI for an arbitrary scorer ``fn(y, p) -> float``.

    Used for PR-AUC / ROC-AUC, whose labels are strongly autocorrelated hour to hour:
    resampling single rows would understate the interval badly.
    """
    y, p = _arr(y), _arr(p)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    n = y.size
    if n < block * 4:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts_max = n - block
    vals = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, starts_max + 1, size=n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        v = fn(y[idx], p[idx])
        vals[i] = v if np.isfinite(v) else np.nan
    finite = vals[np.isfinite(vals)]
    if finite.size < max(20, n_boot // 4):
        return (float("nan"), float("nan"))
    return (float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5)))


def block_bootstrap_ci_series(v, fn, block: int = 24, n_boot: int = 400,
                              seed: int = 42) -> tuple[float, float]:
    """Moving-block bootstrap CI for a statistic of a single series.

    Used for paired differences such as ``|e_arm| - |e_full|``, where the bootstrap has to
    resample the *pair* (one index series), not two independent arrays.
    """
    v = _arr(v)
    v = v[np.isfinite(v)]
    n = v.size
    if n < block * 4:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts_max = n - block
    vals = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, starts_max + 1, size=n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        vals[i] = fn(v[idx])
    finite = vals[np.isfinite(vals)]
    if finite.size < max(20, n_boot // 4):
        return (float("nan"), float("nan"))
    return (float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5)))


# --------------------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------------------

def pr_auc(y, s) -> float:
    from sklearn.metrics import average_precision_score
    y, s = _arr(y), _arr(s)
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return float(average_precision_score(y, s))


def roc_auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    y = _arr(y)
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return float(roc_auc_score(y, s))


def brier(y, p) -> float:
    return float(np.mean((_arr(y) - _arr(p)) ** 2))


def reliability(y, p, n_bins: int = 10) -> list[dict]:
    """Reliability table: bin by predicted probability, report mean p and observed rate."""
    y, p = _arr(y), _arr(p)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        out.append({
            "bin_lo": float(lo), "bin_hi": float(hi), "n": int(m.sum()),
            "mean_pred": float(p[m].mean()) if m.any() else None,
            "observed": float(y[m].mean()) if m.any() else None,
        })
    return out


def threshold_report(y, s, threshold: float) -> dict:
    y = _arr(y).astype(int)
    pred = (_arr(s) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec + rec and np.isfinite(prec) and np.isfinite(rec) else float("nan")
    return {"threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": float(prec), "recall": float(rec), "f1": float(f1),
            "accuracy": float((tp + tn) / max(1, len(y)))}
