"""Contracts for the optional outputs (stage 48, DEC-075/076).

The physics arm is pure arithmetic, so it can be checked exactly. The disturbance
table is checked for the one thing that must never happen: a post-arrival column
leaking into the design matrix.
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

from vssc_sw.v2 import optional_outputs as O  # noqa: E402

EXP = ROOT / "results" / "exp_35_optional_outputs"
SPEED = EXP / "speed.json"
DIST = EXP / "disturbance.json"


def _frame(v=500.0, a=0.0, tau=50.0, n=3):
    return pd.DataFrame({"linear_speed_kms": np.full(n, v),
                         "accel_mss": np.full(n, a),
                         "transit_hours": np.full(n, tau)})


# --------------------------------------------------------------------------------------
# physics geometry
# --------------------------------------------------------------------------------------

def test_zero_acceleration_reduces_to_constant_speed():
    df = _frame(v=450.0, a=0.0, tau=60.0)
    out = O.physics_arrival_speed(df, df["transit_hours"].to_numpy())
    assert np.allclose(out, 450.0)


def test_acceleration_term_uses_m_s2_and_hours():
    # 1 m/s^2 for 1000 s changes the speed by exactly 1 km/s
    df = _frame(v=400.0, a=1.0, tau=1000.0 / 3600.0)
    out = O.physics_arrival_speed(df, df["transit_hours"].to_numpy())
    assert out[0] == pytest.approx(401.0)


def test_negative_acceleration_slows_the_cme():
    df = _frame(v=600.0, a=-2.0, tau=30.0)
    out = O.physics_arrival_speed(df, df["transit_hours"].to_numpy())
    assert out[0] < 600.0


def test_missing_acceleration_is_treated_as_zero():
    df = _frame(v=500.0, a=np.nan, tau=50.0)
    out = O.physics_arrival_speed(df, df["transit_hours"].to_numpy())
    assert np.allclose(out, 500.0)


def test_speed_is_clipped_to_the_physical_range():
    df = _frame(v=2900.0, a=50.0, tau=100.0)
    out = O.physics_arrival_speed(df, df["transit_hours"].to_numpy())
    assert out[0] == O.SPEED_MAX_KMS
    df = _frame(v=150.0, a=-50.0, tau=100.0)
    out = O.physics_arrival_speed(df, df["transit_hours"].to_numpy())
    assert out[0] == O.SPEED_MIN_KMS


# --------------------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------------------

def test_score_speed_reports_medae_and_tolerance_hits():
    y = np.array([100.0, 200.0, 300.0, 400.0])
    p = np.array([110.0, 180.0, 300.0, 500.0])
    m = O.score_speed(y, p)
    assert m["n"] == 4
    assert m["MedAE"] == pytest.approx(15.0)
    assert m["within_50kms"] == pytest.approx(0.75)
    assert m["within_100kms"] == pytest.approx(1.0)


def test_score_speed_marks_a_tiny_sample_interval_unavailable():
    m = O.score_speed(np.zeros(4), np.ones(4))
    assert m["ci_mae"] == [None, None]


def test_paired_delta_is_positive_when_the_second_arm_is_closer():
    y = np.full(200, 400.0)
    a = y + 30.0   # MAE 30
    b = y + 5.0    # MAE 5
    d = O._paired_speed_delta(y, a, b, n_boot=200)
    assert d["delta_mae"] == pytest.approx(25.0)
    assert d["ci"][0] <= d["delta_mae"] <= d["ci"][1]


def test_paired_delta_refuses_a_sample_too_small_to_interval():
    d = O._paired_speed_delta(np.zeros(4), np.ones(4), np.full(4, 0.5))
    assert d["n"] == 4 and np.isnan(d["delta_mae"])


# --------------------------------------------------------------------------------------
# disturbance leak guard
# --------------------------------------------------------------------------------------

def test_the_label_columns_are_named_so_they_cannot_be_confused_with_inputs():
    assert "dst_min" in O.LABEL_COLUMNS
    assert "v_icme" in O.LABEL_COLUMNS


@pytest.mark.skipif(not (EXP / "disturbance_table.parquet").exists(),
                    reason="stage 48 not run")
def test_the_written_disturbance_table_has_no_post_arrival_input():
    t = pd.read_parquet(EXP / "disturbance_table.parquet")
    features = [c for c in t.columns
                if c not in ("timestamp_utc", "y", "dst_min", "split")]
    assert not (set(features) & set(O.LABEL_COLUMNS))
    assert set(t["y"].unique()) <= {0, 1}
    assert set(t["split"].unique()) <= {"train", "val", "test"}


# --------------------------------------------------------------------------------------
# written artefacts
# --------------------------------------------------------------------------------------

@pytest.mark.skipif(not SPEED.exists(), reason="stage 48 not run")
def test_the_written_speed_report_keeps_the_five_preregistered_arms():
    s = json.loads(SPEED.read_text(encoding="utf-8"))
    assert s["label"] == "v_icme (ICME speed measured at L1)"
    prereg = {k for k, v in s["arms"].items() if v["preregistered"]}
    assert prereg == {"median", "physics_observed", "physics_predicted",
                      "ridge", "lightgbm"}
    for rec in s["arms"].values():
        assert rec["test"]["n"] > 0
        assert np.isfinite(rec["test"]["MAE"])
    assert set(s["paired"]) >= {"physics_predicted_minus_median", "ridge_minus_median"}


@pytest.mark.skipif(not DIST.exists(), reason="stage 48 not run")
def test_the_written_disturbance_report_states_its_conditioning():
    d = json.loads(DIST.read_text(encoding="utf-8"))
    assert d["verdict"] in {"ESTIMABLE", "NOT ESTIMABLE"}
    if d["verdict"] == "ESTIMABLE":
        assert d["label"].startswith("dst_min <= -50")
        # the structural caveat must travel with the number
        assert "association" in d["conditioning"].lower()
        assert d["models"]
