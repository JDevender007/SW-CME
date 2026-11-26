"""Contract tests for the v2 dataset (leakage, embargo, causality).

These are the automated form of the nine leakage checks required by the protocol.
Run with:  python -m pytest tests/test_v2_contract.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.v2.dataset import GEOMAGNETIC_INDICES, load_omni  # noqa: E402

PROC = ROOT / "data" / "processed" / "v2"


def _load(name):
    p = PROC / f"ds_core_{name}.parquet"
    if not p.exists():
        pytest.skip("v2 dataset not built; run scripts/12_build_dataset_v2.py")
    return pd.read_parquet(p)


@pytest.fixture(scope="module")
def splits():
    return {s: _load(s) for s in ("train", "val", "test")}


@pytest.fixture(scope="module")
def feature_cols():
    p = PROC / "manifest_core.json"
    if not p.exists():
        pytest.skip("manifest missing")
    with open(p, encoding="utf-8") as f:
        return json.load(f)["feature_cols"]


def test_no_geomagnetic_features(feature_cols):
    assert not (set(feature_cols) & set(GEOMAGNETIC_INDICES))


def test_no_target_in_features(feature_cols):
    assert not any(c.startswith("target_") for c in feature_cols)


def test_chronological_order(splits):
    assert splits["train"]["timestamp_utc"].max() < splits["val"]["timestamp_utc"].min()
    assert splits["val"]["timestamp_utc"].max() < splits["test"]["timestamp_utc"].min()


def test_no_duplicate_timestamps(splits):
    for s in splits.values():
        assert not s["timestamp_utc"].duplicated().any()


@pytest.mark.parametrize("split", ["train", "val"])
@pytest.mark.parametrize("horizon", [1, 3, 6, 12, 24])
def test_embargo_blocks_cross_split_targets(splits, split, horizon):
    df = splits[split]
    end = df["timestamp_utc"].max()
    for col in [c for c in df.columns if c.startswith("target_") and c.endswith(f"_{horizon}h")]:
        beyond = df["timestamp_utc"] + pd.Timedelta(horizon, unit="h") > end
        assert df.loc[beyond, col].isna().all(), f"{col} crosses the {split} boundary"


def test_lag_features_are_past_only(splits, feature_cols):
    """lag_1h must equal the raw value one hour earlier."""
    df = splits["train"]
    omni = load_omni().set_index("timestamp_utc")
    raw = omni["flow_speed_kms"].reindex(df["timestamp_utc"]).to_numpy()
    lag = df["flow_speed_kms_lag_1h"].to_numpy()
    # rows where the previous hour exists
    ok = np.isfinite(lag) & np.isfinite(raw)
    shifted = pd.Series(raw).shift(1).to_numpy()
    both = ok & np.isfinite(shifted)
    assert np.allclose(lag[both], shifted[both], equal_nan=True)


def test_rolling_windows_are_trailing(splits):
    """rolling mean at t must not include the value at t."""
    df = splits["train"]
    s = df["flow_speed_kms"]
    recomputed = s.shift(1).rolling(6, min_periods=2).mean()
    got = df["flow_speed_kms_roll_mean_6h"]
    ok = got.notna()
    assert np.allclose(got[ok], recomputed[ok])


def test_calendar_features_are_deterministic(splits):
    df = splits["train"].head(500)
    hour = pd.to_datetime(df["timestamp_utc"]).dt.hour
    assert np.allclose(df["hour_sin"], np.sin(2 * np.pi * hour / 24.0))


def test_feature_columns_match_manifest(splits, feature_cols):
    for s in splits.values():
        assert set(feature_cols).issubset(set(s.columns))
