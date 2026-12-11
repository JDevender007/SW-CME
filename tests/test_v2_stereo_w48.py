"""Contracts for the STEREO +48h/B arms (stage 57, DEC-098)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

EXP = ROOT / "results" / "exp_44_stereo_w48"
SUMMARY = EXP / "summary.json"


@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 57 not run")
def test_w48_and_ab_arms_use_their_evaluable_subsets():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert s["decision"] == "DEC-098"
    cov = s["coverage_primary"]["test"]
    for form in ("ridge", "lightgbm"):
        rec = s["models"][form]
        assert rec["stereo_a_w48"]["paired_vs_base"]["n"] == cov["n_evaluable_w48"]
        assert rec["stereo_ab_w24"]["paired_vs_base"]["n"] == cov["n_evaluable_w24"]
        pred = pd.read_parquet(EXP / "predictions" / f"primary_{form}_test.parquet")
        ev48 = pred[pred["evaluable_w48"]]
        assert (ev48["transit_hours"] > 48).all()
        ev24 = pred[pred["evaluable_w24"]]
        assert (ev24["transit_hours"] > 24).all()
