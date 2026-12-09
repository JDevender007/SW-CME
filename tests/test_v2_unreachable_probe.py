"""Contracts for the unreachable-cells attempt (stage 51, DEC-082).

Two things must hold. The long-lag builder must read the exact hour t-k (a
missing hour stays missing, nothing future ever enters), and the written
artefact must prove the test split was never read: no candidate record may
carry test metrics, and the cell set is exactly the 17 stage-33 unreachable
cells.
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

from vssc_sw.v2 import unreachable_probe as U  # noqa: E402

EXP = ROOT / "results" / "exp_38_unreachable_attempt"
SUMMARY = EXP / "summary.json"


def _omni(n=1000, gap_at=None):
    ts = pd.date_range("2020-01-01", periods=n, freq="h", tz="UTC")
    data = {"timestamp_utc": ts, "flow_speed_kms": np.arange(n, dtype=float)}
    df = pd.DataFrame(data)
    if gap_at is not None:
        df = df.drop(index=gap_at).reset_index(drop=True)
    return df


def _frame_at(hours):
    ts = pd.date_range("2020-01-01", periods=max(hours) + 1, freq="h", tz="UTC")
    return pd.DataFrame({"timestamp_utc": ts[list(hours)]})


# --------------------------------------------------------------------------------------
# long-lag builder
# --------------------------------------------------------------------------------------

def test_longlag_reads_the_exact_hour():
    omni = _omni()
    frame = _frame_at([100, 500])
    out, cols = U.add_longlags(frame, omni, params=("flow_speed_kms",), lags=(72, 168, 648))
    assert cols == ["flow_speed_kms_lag_72h", "flow_speed_kms_lag_168h",
                    "flow_speed_kms_lag_648h"]
    # series value at hour h is h itself, so lag k at hour 500 must read 500-k,
    # and hour 500-648 does not exist, so that lag must stay NaN
    row = out.iloc[1]
    assert row["flow_speed_kms_lag_72h"] == 428.0
    assert row["flow_speed_kms_lag_168h"] == 332.0
    assert np.isnan(row["flow_speed_kms_lag_648h"])
    assert np.isnan(out.iloc[0]["flow_speed_kms_lag_648h"])


def test_longlag_missing_hour_stays_missing():
    omni = _omni(gap_at=428)  # hour 500 - 72 = 428 removed from the series
    out, _ = U.add_longlags(_frame_at([500]), omni, params=("flow_speed_kms",), lags=(72,))
    assert np.isnan(out["flow_speed_kms_lag_72h"].iloc[0])


def test_longlag_never_reads_the_future():
    omni = _omni()
    out, _ = U.add_longlags(_frame_at([100]), omni, params=("flow_speed_kms",), lags=(72,))
    assert out["flow_speed_kms_lag_72h"].iloc[0] == 28.0


def test_a_missing_parameter_is_an_error():
    omni = _omni()
    with pytest.raises(KeyError):
        U.add_longlags(_frame_at([100]), omni, params=("proton_density_cm3",), lags=(72,))


# --------------------------------------------------------------------------------------
# candidate factories and ensemble
# --------------------------------------------------------------------------------------

def test_tuned_factory_parameters_are_the_preregistered_ones():
    lg = U.make_tuned_lightgbm().get_params()
    assert (lg["n_estimators"], lg["learning_rate"], lg["num_leaves"],
            lg["min_child_samples"]) == (1500, 0.03, 63, 20)
    xg = U.make_tuned_xgboost().get_params()
    assert (xg["n_estimators"], xg["learning_rate"], xg["max_depth"]) == (1200, 0.03, 8)
    hgb = U.make_hgb().get_params()
    assert (hgb["max_iter"], hgb["max_leaf_nodes"]) == (800, 63)


def test_ensemble_mean_is_the_unweighted_mean():
    a = np.array([1.0, 3.0])
    b = np.array([3.0, 5.0])
    assert np.allclose(U.ensemble_mean([a, b]), [2.0, 4.0])
    with pytest.raises(ValueError):
        U.ensemble_mean([a, np.ones(3)])


# --------------------------------------------------------------------------------------
# written artefacts
# --------------------------------------------------------------------------------------

def _walk_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _walk_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_keys(v)


@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 51 not run")
def test_the_attempt_covers_exactly_the_17_unreachable_cells_without_test_metrics():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert s["decision"] == "DEC-082"
    ceiling = json.loads((ROOT / "results" / "exp_20_ceiling" / "ceiling.json")
                         .read_text(encoding="utf-8"))
    all_cells = {f"{p}_{h}h" for p in ("flow_speed_kms", "proton_density_cm3",
                                       "b_field_mag_avg_nt", "bz_gsm_nt")
                 for h in (1, 3, 6, 12, 24)}
    unreachable = all_cells - set(ceiling["reachable_tasks"])
    assert set(s["cells"]) == unreachable
    assert len(s["cells"]) == 17
    # validation-only: no candidate record may carry a test split
    for cell in s["cells"].values():
        for rec in cell["candidates"].values():
            assert set(rec) == {"val", "improvement_pct", "promising"}
    assert "test" not in set(_walk_keys(s["cells"]))


@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 51 not run")
def test_the_tally_matches_the_cells_it_summarises():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    tal = s["tally"]
    assert tal["n_cells"] == 17
    assert tal["n_promising_cells"] == sum(1 for c in s["cells"].values() if c["promising"])
    for name, count in tal["promising_by_candidate"].items():
        expect = sum(1 for c in s["cells"].values() if c["candidates"][name]["promising"])
        assert count == expect
    for cell in s["cells"].values():
        best = cell["candidates"][cell["best_candidate"]]
        assert cell["best_improvement_pct"] == best["improvement_pct"]
        assert cell["promising"] == (best["improvement_pct"] >= U.PROMISING_PCT)
