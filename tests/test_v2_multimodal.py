"""Contract tests for the stage-47 thin multimodal experiment (DEC-073).

The arithmetic is what matters here: a frame must reduce without inventing detail,
the join must never read a future or stale frame, the paired statistic must have
the sign it claims, and a cell must score both arms on exactly the same rows. The
fitted numbers live in ``results/exp_34_multimodal_thin/summary.json``.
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

from vssc_sw.v2 import multimodal as M  # noqa: E402

SUMMARY = ROOT / "results" / "exp_34_multimodal_thin" / "summary.json"


def _frame(value: float, size: int = 64) -> np.ndarray:
    return np.full((size, size), value, dtype=np.float32)


def _table(times, values):
    rows = [{"obs_time": pd.Timestamp(t, tz="UTC"), "aia_c0_g0": v}
            for t, v in zip(times, values, strict=True)]
    return pd.DataFrame(rows)


def test_reduce_grid_of_a_constant_frame_keeps_the_value():
    out = M.reduce_grid(_frame(7.0), grid=8)
    assert out.shape == (8, 8)
    assert np.allclose(out, 7.0)


def test_reduce_grid_averages_each_block_exactly():
    f = np.arange(64 * 64, dtype=np.float32).reshape(64, 64)
    out = M.reduce_grid(f, grid=8)
    assert out[0, 0] == pytest.approx(f[:8, :8].mean())
    assert out[7, 7] == pytest.approx(f[-8:, -8:].mean())


def test_reduce_grid_refuses_a_non_square_or_indivisible_frame():
    with pytest.raises(ValueError):
        M.reduce_grid(np.zeros((64, 32), dtype=np.float32), grid=8)
    with pytest.raises(ValueError):
        M.reduce_grid(np.zeros((60, 60), dtype=np.float32), grid=8)


def test_frame_features_give_means_then_differences_with_a_nan_first_row():
    pixels = np.stack([np.stack([_frame(3.0), _frame(4.0)])] * 2 + [
        np.stack([_frame(5.0), _frame(6.0)])])
    values, names = M.frame_features(pixels, grid=8)
    assert values.shape == (3, 2 * 2 * 8 * 8)   # means + diffs over 2 channels
    assert len(names) == values.shape[1]
    means = values[:, :128]
    assert np.allclose(means[0], [3.0] * 64 + [4.0] * 64)
    diffs = values[:, 128:]
    assert np.isnan(diffs[0]).all()                 # no predecessor
    assert np.allclose(diffs[1], [0.0] * 128)              # same frame twice
    assert np.allclose(diffs[2], [2.0] * 64 + [2.0] * 64)  # (5,6) - (3,4)
    assert names[0] == "aia_c0_g0" and names[128] == "aia_d0_g0"


def test_join_uses_the_latest_frame_at_or_before_the_row():
    tab = _table(["2015-01-01 00:00", "2015-01-02 00:00"], [1.0, 2.0])
    out = M.join_causal(tab, pd.to_datetime(["2015-01-02 12:00"], utc=True))
    assert out["aia_c0_g0"].iloc[0] == 2.0
    assert out["aia_age_hours"].iloc[0] == pytest.approx(12.0)


def test_join_never_reads_a_frame_from_the_future():
    tab = _table(["2015-01-02 00:00"], [9.0])
    out = M.join_causal(tab, pd.to_datetime(["2015-01-01 00:00"], utc=True))
    assert np.isnan(out["aia_c0_g0"].iloc[0])
    assert np.isnan(out["aia_age_hours"].iloc[0])


def test_join_refuses_a_stale_frame_and_reports_no_age():
    tab = _table(["2015-01-01 00:00"], [1.0])
    out = M.join_causal(tab, pd.to_datetime(["2015-01-03 00:00"], utc=True),
                        max_age_h=24.0)
    # 48 h old: outside the window, so it is not used and the age is not quoted
    assert np.isnan(out["aia_c0_g0"].iloc[0])
    assert np.isnan(out["aia_age_hours"].iloc[0])


def test_join_accepts_second_resolution_frame_times():
    # the cache stores datetime64[s]; the hourly rows are datetime64[ns]. merge_asof
    # raises on mismatched units, so the join must normalise them (regression test)
    obs = pd.Series(["2015-01-01 00:00", "2015-01-02 00:00"],
                    dtype="datetime64[s, UTC]")
    tab = pd.DataFrame({"obs_time": obs, "aia_c0_g0": [1.0, 2.0]})
    out = M.join_causal(tab, pd.to_datetime(["2015-01-02 12:00"], utc=True))
    assert out["aia_c0_g0"].iloc[0] == 2.0


def test_join_keeps_the_order_of_the_times_it_was_given():
    tab = _table(["2015-01-01 00:00", "2015-01-05 00:00"], [1.0, 5.0])
    times = pd.to_datetime(["2015-01-05 12:00", "2015-01-01 12:00"], utc=True)
    out = M.join_causal(tab, times)
    assert out["aia_c0_g0"].tolist() == [5.0, 1.0]


def test_paired_delta_is_positive_when_the_images_help():
    y = np.full(200, 100.0)
    omni = y + 10.0            # MAE 10
    fused = y + 4.0            # MAE 4
    d = M.paired_block_delta(y, omni, fused, block=24, n_boot=100)
    assert d["n"] == 200
    assert d["delta"] == pytest.approx(6.0)
    assert d["ci"][0] <= d["delta"] <= d["ci"][1]


def test_paired_delta_is_negative_when_the_images_hurt_and_zero_when_equal():
    y = np.zeros(200)
    assert M.paired_block_delta(y, np.full(200, 2.0), np.full(200, 5.0),
                                n_boot=50)["delta"] == pytest.approx(-3.0)
    assert M.paired_block_delta(y, np.full(200, 2.0), np.full(200, 2.0),
                                n_boot=50)["delta"] == pytest.approx(0.0)


def test_paired_delta_refuses_a_set_too_small_to_interval():
    d = M.paired_block_delta(np.zeros(12), np.ones(12), np.full(12, 0.5))
    assert d["n"] == 12 and np.isnan(d["delta"])


@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 47 not run")
def test_the_written_experiment_scores_both_arms_on_identical_rows():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert s["decision"] == "DEC-073"
    assert len(s["cells"]) == 20
    for _key, cell in s["cells"].items():
        assert set(cell["models"]) == {"ridge", "lightgbm"}
        for rec in cell["models"].values():
            # both arms are scored on exactly the same rows, and the paired
            # statistic uses those same rows
            assert rec["omni"]["test"]["n"] == rec["fused"]["test"]["n"]
            assert rec["omni"]["test"]["n"] == rec["paired"]["n"]
            assert rec["paired"]["n"] <= cell["n_rows"]["test"]
            for split in ("train", "val", "test"):
                assert 0 < cell["n_rows"][split] <= cell["n_omni_rows"][split]
            if np.isfinite(rec["paired"]["delta"]):
                assert rec["paired"]["ci"][0] <= rec["paired"]["delta"] <= \
                    rec["paired"]["ci"][1]
    cov = s["coverage"]["test"]
    assert 0.0 <= cov["coverage"] <= 1.0
