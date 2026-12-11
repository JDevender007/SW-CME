"""Contracts for the drag-based arrival baseline (stage 58, DEC-099).

The integrator is checked against its two analytic limits (gamma=0 →
constant speed; v0=w → AU/w), and the artefact test proves gamma was
selected from the frozen grid and scored on all 89 primary test events.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.v2 import drag_model as DM  # noqa: E402

EXP = ROOT / "results" / "exp_45_drag_model"
SUMMARY = EXP / "summary.json"


def test_zero_gamma_is_constant_speed():
    pred = DM.transit_hours_drag(np.array([500.0]), np.array([400.0]), 0.0)
    expect = DM.AU_KM / 500.0 / 3600.0
    assert pred[0] == pytest.approx(expect, rel=2e-3)


def test_equal_speeds_move_at_ambient_speed():
    pred = DM.transit_hours_drag(np.array([400.0]), np.array([400.0]), 1e-7)
    expect = DM.AU_KM / 400.0 / 3600.0
    assert pred[0] == pytest.approx(expect, rel=2e-3)


def test_more_drag_slows_a_fast_cme_monotonically():
    lo = DM.transit_hours_drag(np.array([1200.0]), np.array([400.0]), 1e-8)[0]
    hi = DM.transit_hours_drag(np.array([1200.0]), np.array([400.0]), 1e-6)[0]
    assert hi > lo


@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 58 not run")
def test_the_written_result_uses_the_frozen_grid_and_full_test_set():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert s["decision"] == "DEC-099"
    gamma = s["result"]["gamma_per_km"]
    assert gamma in DM.GAMMA_GRID
    assert len(s["result"]["gamma_curve"]) == len(DM.GAMMA_GRID)
    assert s["result"]["splits"]["test"]["n"] == 89
    for arm in ("median", "physics", "lightgbm"):
        assert s["result"]["paired_test"][arm]["n"] == 89
