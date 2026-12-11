"""Contracts for the STEREO +72h/B arms (stage 63, DEC-105)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

EXP = ROOT / "results" / "exp_50_stereo_w72"
SUMMARY = EXP / "summary.json"


@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 63 not run")
def test_w72_subset_and_b_coverage_ceiling():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert s["decision"] == "DEC-105"
    cov = s["coverage_primary"]["test"]
    # B contact ended 2014-09-27: no test event can be B-covered at +24h issue
    assert cov["n_b_covered_w24"] == 0
    assert s["verdict_b_headline"] == "NOT ESTIMABLE"
    assert s["b_test_covered"] == 0
    assert s["verdict_w72"] == ("ESTIMABLE" if cov["n_evaluable_w72"] >= 30
                               else "NOT ESTIMABLE")
    for form in ("ridge", "lightgbm"):
        rec = s["models"][form]
        assert rec["stereo_a_w72"]["paired_vs_base"]["n"] == cov["n_evaluable_w72"]
        assert rec["stereo_b_w24"]["test_b_covered"] == 0
        pred = pd.read_parquet(EXP / "predictions" / f"primary_{form}_test.parquet")
        ev = pred[pred["evaluable_w72"]]
        assert (ev["transit_hours"] > 72).all()
        assert len(ev) == cov["n_evaluable_w72"]
        assert int(pred["b_covered_w24"].sum()) == 0
