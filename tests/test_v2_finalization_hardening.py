"""Finalization hardening tests (master prompt Phase 13).

Edge-case behaviour that the research gates did not previously pin down:
missing/corrupt files raise loudly, empty and all-NaN inputs stay finite or
explicitly empty, duplicate timestamps cannot form deep windows, and
out-of-range inputs still produce finite predictions through the committed
pipelines. Everything here is read-only against the repository.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.v2 import deep as D  # noqa: E402
from vssc_sw.v2 import eval as E  # noqa: E402
from vssc_sw.v2.rate_features import add_rate_features  # noqa: E402
from vssc_sw.v2.unreachable_probe import add_longlags  # noqa: E402

MODEL = ROOT / "models/v2/trees/lightgbm_res_flow_speed_kms_1h.joblib"
MANIFEST = ROOT / "data/processed/v2/manifest_core.json"


def _feature_cols() -> list[str]:
    import json
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["feature_cols"]


def test_missing_model_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        joblib.load(tmp_path / "no_such_model.joblib")


def test_corrupt_fits_file_raises(tmp_path):
    astropy = pytest.importorskip("astropy.io.fits")
    bad = tmp_path / "corrupt.fits"
    bad.write_bytes(b"this is not a FITS file at all" * 40)
    with pytest.raises((OSError, ValueError)):
        astropy.open(bad)


def test_metrics_on_empty_input_report_zero_rows():
    out = E.metrics(np.array([]), np.array([]))
    assert out["n"] == 0


@pytest.mark.skipif(not MODEL.exists(), reason="stage-14 models not present")
def test_all_nan_and_out_of_range_rows_still_predict_finitely():
    model = joblib.load(MODEL)
    cols = _feature_cols()
    base = pd.DataFrame(np.zeros((2, len(cols))), columns=cols)
    base.iloc[0, :] = np.nan
    base.iloc[1, :] = 1e6
    pred = np.asarray(model.predict(base), dtype=float)
    assert np.all(np.isfinite(pred))


def test_duplicate_timestamps_cannot_form_deep_windows():
    ts = pd.Series(pd.to_datetime(
        ["2020-01-01 00:00", "2020-01-01 01:00", "2020-01-01 01:00",
         "2020-01-01 02:00", "2020-01-01 03:00"], utc=True))
    mask = D.hourly_window_mask(ts, 3)
    # windows ending at the duplicated hour or spanning it are invalid
    assert mask[2] is False or not mask[2]
    assert not mask[1]


def test_rate_features_missing_column_raises():
    frame = pd.DataFrame({"flow_speed_kms": [1.0, 2.0]})
    with pytest.raises(KeyError):
        add_rate_features(frame, params=("flow_speed_kms",), lags=(1,))


def test_longlags_nat_timestamp_stays_nan_not_crash():
    omni = pd.DataFrame({
        "timestamp_utc": pd.date_range("2020-01-01", periods=200, freq="h", tz="UTC"),
        "flow_speed_kms": np.arange(200, dtype=float),
    })
    frame = pd.DataFrame({"timestamp_utc": [pd.NaT, omni["timestamp_utc"].iloc[150]]})
    out, _ = add_longlags(frame, omni, params=("flow_speed_kms",), lags=(72,))
    assert np.isnan(out["flow_speed_kms_lag_72h"].iloc[0])
    assert out["flow_speed_kms_lag_72h"].iloc[1] == 78.0
