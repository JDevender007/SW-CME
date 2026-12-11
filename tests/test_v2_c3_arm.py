"""Contracts for the C3 arm (stage 56, DEC-097)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

EXP = ROOT / "results" / "exp_43_c3_arm"
SUMMARY = EXP / "summary.json"


@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 56 not run")
def test_c3_arm_coverage_and_paired_rows():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert s["decision"] == "DEC-097"
    assert s["extraction"]["frames"] > 5000
    cov = s["coverage_primary"]["test"]
    assert cov["n_both"] >= 30 and s["verdict"] == "ESTIMABLE"
    for form in ("ridge", "lightgbm"):
        rec = s["models"][form]
        assert rec["paired_vs_lasco"]["n"] == cov["n_both"]
        pred = pd.read_parquet(EXP / "predictions" / f"primary_{form}_test.parquet")
        both = pred[pred["lasco_covered"] & pred["c3_covered"]]
        assert len(both) == cov["n_both"]
