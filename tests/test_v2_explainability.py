"""Contracts for the explainability polish (stage 59, DEC-100)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

EXP = ROOT / "results" / "exp_46_explainability"
SUMMARY = EXP / "summary.json"


@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 59 not run")
def test_mm_inference_reproduces_saved_predictions():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert s["decision"] == "DEC-100"
    for arch in ("lstm", "transformer"):
        rec = s["mm_inference"][arch]
        assert rec["n_compared"] == 3000
        assert rec["max_abs_diff_vs_saved"] < 1e-3


@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 59 not run")
def test_attribution_outputs_are_complete_and_sane():
    ig = pd.read_csv(EXP / "ig_feature_importance.csv")
    assert len(ig) == 64
    assert "flow_speed_kms_lag_1h" in set(ig["feature"])
    assert ig["mean_abs_ig"].min() >= 0
    assert ig.iloc[0]["feature"] == "flow_speed_kms"
    prof = pd.read_csv(EXP / "gradcam_timestep_profile.csv")
    assert len(prof) == 24 and prof["mean_cam_activation"].min() >= 0
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert s["attribution"]["note"].startswith("descriptive attribution only")
