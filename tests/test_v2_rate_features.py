"""Contracts for the rate-of-change experiment (stage 49, DEC-078).

The builder is pure arithmetic on columns the frozen dataset already carries,
so the contracts are exact: a difference is the instantaneous value minus the
lag value, a constant series has zero rates, a missing operand stays missing,
and the input frame is never mutated. The artefact tests pin the written
summary to the pre-registered design (20 cells, two forms, both arms on
identical rows, tally recomputed from the cells).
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

from vssc_sw.v2 import rate_features as R  # noqa: E402

EXP = ROOT / "results" / "exp_36_rate_of_change"
SUMMARY = EXP / "summary.json"


def _frame(n=4):
    """One parameter with hand-set instantaneous and lag values."""
    data = {"flow_speed_kms": np.array([100.0, 110.0, 130.0, 130.0])}
    for k, vals in ((1, [90.0, 100.0, 110.0, 130.0]),
                    (3, [80.0, 90.0, 100.0, 110.0])):
        data[f"flow_speed_kms_lag_{k}h"] = np.array(vals)
    return pd.DataFrame(data)


# --------------------------------------------------------------------------------------
# builder arithmetic
# --------------------------------------------------------------------------------------

def test_rate_columns_are_parameter_major_with_five_lags_each():
    cols = R.rate_columns()
    assert len(cols) == 20
    assert cols[0] == "diff_flow_speed_kms_1h"
    assert cols[4] == "diff_flow_speed_kms_24h"
    assert cols[5] == "diff_proton_density_cm3_1h"
    assert cols[-1] == "diff_bz_gsm_nt_24h"


def test_difference_is_instantaneous_minus_lag():
    out, cols = R.add_rate_features(_frame(), params=("flow_speed_kms",), lags=(1, 3))
    assert cols == ["diff_flow_speed_kms_1h", "diff_flow_speed_kms_3h"]
    assert out["diff_flow_speed_kms_1h"].tolist() == [10.0, 10.0, 20.0, 0.0]
    assert out["diff_flow_speed_kms_3h"].tolist() == [20.0, 20.0, 30.0, 20.0]


def test_a_constant_series_has_zero_rates():
    frame = _frame()
    frame["flow_speed_kms"] = 400.0
    for k in (1, 3):
        frame[f"flow_speed_kms_lag_{k}h"] = 400.0
    out, _ = R.add_rate_features(frame, params=("flow_speed_kms",), lags=(1, 3))
    assert (out["diff_flow_speed_kms_1h"] == 0.0).all()
    assert (out["diff_flow_speed_kms_3h"] == 0.0).all()


def test_a_missing_operand_stays_missing():
    frame = _frame()
    frame.loc[1, "flow_speed_kms_lag_1h"] = np.nan
    out, _ = R.add_rate_features(frame, params=("flow_speed_kms",), lags=(1,))
    assert np.isnan(out["diff_flow_speed_kms_1h"].iloc[1])
    assert out["diff_flow_speed_kms_1h"].iloc[0] == 10.0


def test_the_input_frame_is_not_mutated():
    frame = _frame()
    R.add_rate_features(frame, params=("flow_speed_kms",), lags=(1,))
    assert not any(c.startswith("diff_") for c in frame.columns)


def test_a_missing_column_is_an_error_not_a_silent_block():
    with pytest.raises(KeyError):
        R.add_rate_features(_frame(), params=("flow_speed_kms",), lags=(24,))


# --------------------------------------------------------------------------------------
# written artefacts
# --------------------------------------------------------------------------------------

@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 49 not run")
def test_the_written_experiment_scores_both_arms_on_identical_rows():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert s["decision"] == "DEC-078"
    assert s["n_features_base"] == 64
    assert s["n_features_rate"] == 20
    assert len(s["cells"]) == 20
    for _key, cell in s["cells"].items():
        assert set(cell["models"]) == {"ridge", "lightgbm"}
        for rec in cell["models"].values():
            assert rec["base"]["test"]["n"] == rec["plus"]["test"]["n"]
            assert keep_paired_row_counts(rec)


def keep_paired_row_counts(rec: dict) -> bool:
    return rec["paired"]["n"] == rec["base"]["test"]["n"]


@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 49 not run")
def test_the_tally_matches_the_cells_it_summarises():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    for form, tal in s["tally"].items():
        deltas = [c["models"][form]["paired"] for c in s["cells"].values()]
        sig = [d for d in deltas if not (d["ci"][0] <= 0.0 <= d["ci"][1])]
        assert tal["n_cells"] == len(deltas)
        assert tal["n_significant"] == len(sig)
        assert tal["n_rates_help"] == sum(1 for d in sig if d["delta"] > 0)
        assert tal["n_rates_hurt"] == sum(1 for d in sig if d["delta"] < 0)
        assert tal["n_rates_help"] + tal["n_rates_hurt"] == tal["n_significant"]
