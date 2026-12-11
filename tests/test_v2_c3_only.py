"""Contracts for the C3-only arm (stage 60, DEC-104)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

EXP = ROOT / "results" / "exp_47_c3_only"
SUMMARY = EXP / "summary.json"


@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 60 not run")
def test_c3_only_coverage_and_paired_rows():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert s["decision"] == "DEC-104"
    cov = s["coverage_primary"]["test"]
    assert cov["n_c3"] >= 30 and s["verdict"] == "ESTIMABLE"
    for form in ("ridge", "lightgbm"):
        rec = s["models"][form]
        assert rec["paired_vs_base"]["n"] == cov["n_c3"]
        assert rec["paired_vs_lasco_both"]["n"] == cov["n_both"]
        pred = pd.read_parquet(EXP / "predictions" / f"primary_{form}_test.parquet")
        assert int(pred["c3_covered"].sum()) == cov["n_c3"]
        assert int((pred["c3_covered"] & pred["lasco_covered"]).sum()) == cov["n_both"]
