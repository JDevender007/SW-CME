"""Contract tests for the stage-22 coronagraph arm (DEC-072, S-08).

The arm is a *second look* at the same events, so its arithmetic and its
bookkeeping are what matter: the paired difference must have the sign it claims,
the covered counts must match the paired counts, and the four a-priori models
must keep their numbers. The fitted numbers live in
``results/exp_10_cme_arrival/arrival.json``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.v2.arrival import _paired_delta  # noqa: E402

ARRIVAL_JSON = ROOT / "results" / "exp_10_cme_arrival" / "arrival.json"


def test_paired_delta_is_positive_when_the_second_model_is_better():
    y = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    base = y + np.array([5.0, 5.0, 5.0, 5.0, 5.0, 5.0])       # MAE 5
    coro = y + np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])       # MAE 1
    d = _paired_delta(y, base, coro)
    assert d["n"] == 6
    assert d["mae_without_coronagraph"] == pytest.approx(5.0)
    assert d["mae_with_coronagraph"] == pytest.approx(1.0)
    assert d["delta_mae"] == pytest.approx(4.0)
    assert d["ci"][0] == pytest.approx(4.0) and d["ci"][1] == pytest.approx(4.0)


def test_paired_delta_is_negative_when_the_arm_is_worse():
    y = np.zeros(10)
    base = np.full(10, 2.0)
    coro = np.full(10, 6.0)
    assert _paired_delta(y, base, coro)["delta_mae"] == pytest.approx(-4.0)


def test_paired_delta_of_identical_models_is_zero():
    rng = np.random.default_rng(0)
    y = rng.normal(50, 15, 40)
    p = y + rng.normal(0, 5, 40)
    d = _paired_delta(y, p, p)
    assert d["delta_mae"] == 0.0
    assert d["ci"] == [0.0, 0.0]


def test_paired_delta_refuses_to_report_on_too_few_events():
    d = _paired_delta(np.ones(3), np.zeros(3), np.zeros(3))
    assert d["n"] == 3
    assert np.isnan(d["delta_mae"])


def test_paired_delta_ignores_events_missing_on_either_side():
    y = np.array([10.0, np.nan, 30.0, 40.0, 50.0, 60.0])
    d = _paired_delta(y, np.full(6, 12.0), np.full(6, 10.0))
    assert d["n"] == 5


@pytest.mark.skipif(not ARRIVAL_JSON.exists(), reason="stage 22 not run")
def test_the_written_arm_is_self_consistent_and_keeps_the_baseline_intact():
    out = json.loads(ARRIVAL_JSON.read_text(encoding="utf-8"))
    assert set(out) == {"primary", "all"}
    for _label_set, res in out.items():
        # the four a-priori models keep their schema and their selection rule
        assert set(res["models"]) == {"median", "physics", "ridge", "lightgbm"}
        assert "no test data" not in res["selection"].lower()
        assert res["n_features"] == len(res["features"])
        arm = res.get("coronagraph_arm")
        if arm is None:
            continue
        assert arm["n_features_added"] == len(arm["features"])
        assert arm["features"], "the arm must add at least one feature"
        for s in ("train", "val", "test"):
            assert 0 <= arm["n_covered"][s] <= res["n"][s]
            frac = arm["coverage_frac"][s]
            assert (res["n"][s] == 0 and np.isnan(frac)) or 0 <= frac <= 1
        for _name, rec in arm["models"].items():
            paired = rec["paired_test"]
            # the paired comparison runs on exactly the covered test events
            assert paired["n"] == arm["n_covered"]["test"]
            # not estimable is written as JSON null (strict JSON), never as NaN
            if paired["delta_mae"] is None:
                assert paired["n"] < 5
                assert paired["mae_without_coronagraph"] is None
            else:
                assert paired["mae_without_coronagraph"] >= 0
                assert paired["mae_with_coronagraph"] >= 0
                assert paired["ci"][0] <= paired["delta_mae"] <= paired["ci"][1] or \
                    abs(paired["delta_mae"]) < 1e-9
            assert np.isfinite(rec["test"]["MAE"])
