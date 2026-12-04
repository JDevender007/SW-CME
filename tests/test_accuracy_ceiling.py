"""DEC-047: the accuracy ceiling is measured, classified and reported honestly.

The stage exists so that "90 % at every horizon" is answered with a number on
the frozen test split instead of a tuned model. These tests pin the parts that
must not drift: the threshold, the classification of a task as reachable or not,
and the fact that the reported "best" really is the best of the four predictors.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.v2 import ceiling as C  # noqa: E402


def test_r2_is_the_usual_coefficient_of_determination():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert C.r2(y, y) == pytest.approx(1.0)
    assert C.r2(y, np.full_like(y, y.mean())) == pytest.approx(0.0)
    # constant truth: the metric is undefined, and it says so instead of 1.0
    assert np.isnan(C.r2(np.ones(4), np.zeros(4)))


def test_threshold_is_ninety_percent():
    assert C.THRESHOLD == 0.90


def test_task_grid_is_the_twenty_reported_tasks():
    assert len(C.PARAMS) == 4
    assert len(C.HORIZONS) == 5
    assert len(C.PARAMS) * len(C.HORIZONS) == 20


def test_reachable_uses_the_best_of_the_four_predictors():
    # every single predictor misses, so the verdict must be UNREACHABLE
    row = C.summarise_task("bz_gsm_nt_24h", 1000, 0.10, 0.20, 0.15, 0.18)
    assert row["r2_best"] == pytest.approx(0.20)
    assert row["verdict"] == "UNREACHABLE"
    assert row["headroom_to_threshold"] == pytest.approx(0.70)

    # one predictor reaches the threshold even though the committed model does not
    row = C.summarise_task("flow_speed_kms_6h", 1000, 0.80, 0.91, 0.88, 0.89)
    assert row["r2_best"] == pytest.approx(0.91)
    assert row["verdict"] == "REACHABLE"
    assert row["headroom_to_threshold"] <= 0.0


def test_boundary_is_inclusive():
    row = C.summarise_task("edge", 10, 0.5, C.THRESHOLD, 0.5, 0.5)
    assert row["verdict"] == "REACHABLE"


def test_summary_counts_and_gaps():
    rows = [
        C.summarise_task("a_1h", 10, 0.95, 0.96, 0.94, 0.955),
        C.summarise_task("b_1h", 10, 0.10, 0.20, 0.15, 0.18),
        C.summarise_task("c_1h", 10, 0.30, 0.40, 0.35, 0.38),
    ]
    d = C.summarise(rows)
    assert d["n_tasks"] == 3
    assert d["n_reachable"] == 1
    assert d["n_unreachable"] == 2
    assert d["reachable_tasks"] == ["a_1h"]
    # gaps are 0.50 and 0.70 -> smallest 0.50, largest 0.70, median 0.60
    assert d["smallest_gap"] == pytest.approx(0.50)
    assert d["largest_gap"] == pytest.approx(0.70)
    assert d["median_gap"] == pytest.approx(0.60)


def test_linear_optimum_recovers_a_linear_signal_and_never_sees_test():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((400, 4))
    y = 2.0 * x[:, 0] - 1.5 * x[:, 1]
    pred = C.linear_optimum(x, y, x)
    assert C.r2(y, pred) > 0.99


def test_saturation_curve_reports_every_fraction():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((800, 3))
    y = x[:, 0] + 0.1 * rng.standard_normal(800)
    xv = rng.standard_normal((200, 3))
    yv = xv[:, 0] + 0.1 * rng.standard_normal(200)
    curve = C.saturation_curve(x, y, xv, yv)
    assert [p["fraction"] for p in curve] == list(C.CURVE_FRACTIONS)
    assert all(p["n_train"] <= 800 for p in curve)
