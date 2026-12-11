"""Contracts for the ambient-profile drag variant (stage 62, DEC-107)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.v2 import drag_model as DM  # noqa: E402

EXP = ROOT / "results" / "exp_49_drag_profile"
SUMMARY = EXP / "summary.json"


def test_constant_profile_reduces_to_constant_w_drag():
    v0 = np.array([800.0, 500.0])
    w = np.array([400.0, 450.0])
    W = np.repeat(w[:, None], 1601, axis=1)
    prof = DM.transit_hours_drag_profile(v0, W, 2e-8)
    const = DM.transit_hours_drag(v0, w, 2e-8)
    assert np.allclose(prof, const, rtol=2e-3, atol=0.05)


def test_profile_lookup_is_the_previous_rotation():
    times = pd.date_range("2020-01-01", periods=2000, freq="h", tz="UTC")
    speeds = np.arange(2000, dtype=float)
    ev = pd.Series([times[1000]])
    W = DM.ambient_profile_matrix(ev, times, speeds, dt_h=1.0, max_h=10.0)
    # tau=0 reads t - 27.2753d = hour 1000 - 654.607 = 345.393 (interpolated)
    assert W[0, 0] == pytest.approx(345.393, abs=0.01)
    assert W[0, 5] == pytest.approx(350.393, abs=0.01)


@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 62 not run")
def test_the_written_profile_result_uses_the_frozen_grid():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert s["decision"] == "DEC-107"
    assert s["result"]["gamma_per_km"] in DM.GAMMA_GRID
    assert s["result"]["splits"]["test"]["n"] == 89
    for arm in ("median", "lightgbm", "drag_const_w"):
        assert s["result"]["paired_test"][arm]["n"] == 89
