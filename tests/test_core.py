"""Tests: CRIT-1 regression, split leakage, metrics, delay math, config paths, AIA sample."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths
from vssc_sw.data.alignment import tau_days
from vssc_sw.data.omni import load_splits, xy
from vssc_sw.evaluation.metrics import compute_metrics, mae, rmse


def _splits_or_skip():
    """v1 splits live in gitignored data/; a fresh checkout has none to test."""
    try:
        return load_splits()
    except FileNotFoundError as exc:
        pytest.skip(f"v1 splits not present in this checkout: {exc}")


def test_config_paths_resolve_inside_the_repo():
    """Every configured path is absolute and inside the project (portable config)."""
    P = paths()
    for key in ("dataset_root", "aia_193", "aia_211", "omni_lag_dir", "cme_dir"):
        p = Path(P[key])
        assert p.is_absolute(), f"{key} is not absolute: {p}"
        assert ROOT in p.parents, f"{key} resolves outside the project: {p}"


def test_config_paths_exist():
    P = paths()
    if not P["dataset_root"].exists():
        pytest.skip("corpus not present in this checkout (data/ is gitignored)")
    assert P["aia_193"].exists()
    assert P["aia_211"].exists()
    assert P["omni_lag_dir"].exists()
    assert P["cme_dir"].exists()


def test_horizon_targets_differ_crit1():
    """CRIT-1 regression: 1h/3h/6h targets must not be identical arrays."""
    splits = _splits_or_skip()
    df = splits["train"]["df"]
    a, b, c = (df[f"target_speed_{h}h"].to_numpy() for h in (1, 3, 6))
    assert not np.array_equal(a, b), "1h and 3h targets identical (CRIT-1)"
    assert not np.array_equal(a, c), "1h and 6h targets identical (CRIT-1)"


def test_split_chronological_no_leakage():
    s = _splits_or_skip()
    assert s["train"]["end"] < s["val"]["start"]
    assert s["val"]["end"] < s["test"]["start"]
    tr = set(s["train"]["df"]["timestamp_utc"])
    va = set(s["val"]["df"]["timestamp_utc"])
    te = set(s["test"]["df"]["timestamp_utc"])
    assert not (tr & va) and not (va & te) and not (tr & te)


def test_xy_uses_requested_horizon():
    s = _splits_or_skip()
    X1, y1 = xy(s["test"]["df"], s["meta"]["feature_cols"], 1)
    X6, y6 = xy(s["test"]["df"], s["meta"]["feature_cols"], 6)
    assert not np.allclose(y1.to_numpy(), y6.to_numpy())
    assert list(X1.columns) == list(X6.columns)
    assert "target_speed_1h" not in X1.columns


def test_metrics_pure_recompute():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    p = np.array([1.5, 2.5, 2.5, 4.5])
    assert abs(mae(y, p) - 0.5) < 1e-12
    assert abs(rmse(y, p) - np.sqrt(np.mean((y - p) ** 2))) < 1e-12
    m = compute_metrics(y, p)
    assert m["n"] == 4 and abs(m["Bias"] - np.mean(p - y)) < 1e-12


def test_tau_days_physics():
    # 400 km/s -> ~4.3 days; 800 km/s -> ~2.16 days
    t400 = float(tau_days(np.array([400.0]))[0])
    t800 = float(tau_days(np.array([800.0]))[0])
    assert 4.2 < t400 < 4.4
    assert 2.1 < t800 < 2.3
    assert t800 < t400
    # clamp at min speed
    t_too_slow = float(tau_days(np.array([5.0]), min_speed=50.0)[0])
    assert t_too_slow < float(tau_days(np.array([50.0]))[0]) + 1e-9


def test_aia_sample_extraction():
    from vssc_sw.data.aia import _discover, extract_one
    files = _discover()
    if not files:
        pytest.skip("AIA corpus not present in this checkout (data/ is gitignored)")
    assert len(files) > 11000, f"expected >11000 FITS, found {len(files)}"
    row = extract_one(files[0])
    assert row is not None
    keys = [k for k in row if k.startswith("c193_") or k.startswith("c211_")]
    assert len(keys) == 26, f"expected 26 features/file, got {len(keys)}"


def test_duplicate_column_fix():
    from vssc_sw.data.omni import load_lag_split
    try:
        df = load_lag_split("train")
    except FileNotFoundError as exc:
        pytest.skip(f"v1 lag split not present in this checkout: {exc}")
    cols = list(df.columns)
    assert len(cols) == len(set(cols)), "duplicate columns remain after MAJ-3 fix"
