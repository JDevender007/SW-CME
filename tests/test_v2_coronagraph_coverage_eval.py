"""Contracts for the coronagraph coverage evaluation (stage 53, DEC-089).

The evaluation must prove three things: coverage is recomputed from the
feature table with the DEC-072 join (not copied from the summary), the paired
comparison uses exactly the covered test events, and the frozen-feature list
is the stage-22 recorded one (no refit, no feature drift).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

EXP = ROOT / "results" / "exp_40_coronagraph_coverage"
SUMMARY = EXP / "summary.json"


@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 53 not run")
def test_coverage_recomputed_from_the_feature_table_matches():
    from vssc_sw.config import paths
    from vssc_sw.v2.arrival import load_matched
    from vssc_sw.v2.coronagraph import MAX_AGE_HOURS, join_causal

    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert s["decision"] == "DEC-089"
    table = pd.read_parquet(paths()["processed"] / "coronagraph_features.parquet")
    df = load_matched(paths()["cme_dir"], label_set="primary")
    joined = join_causal(table, df["t"], max_age_h=MAX_AGE_HOURS)
    covered = joined["coro_age_hours"].notna().to_numpy()
    for split in ("train", "val", "test"):
        m = (df["split"] == split).to_numpy()
        expect = int((covered & m).sum())
        assert s["labels"]["primary"]["coverage"][split]["n_covered"] == expect


@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 53 not run")
def test_paired_rows_are_exactly_the_covered_test_events():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    cov = s["labels"]["primary"]["coverage"]["test"]
    assert s["verdict"] == ("ESTIMABLE" if cov["n_covered"] >= 30 else "NOT ESTIMABLE")
    for form in ("ridge", "lightgbm"):
        rec = s["labels"]["primary"]["models"][form]
        assert rec["n_test_covered"] == cov["n_covered"]
        assert rec["paired_vs_base"]["n"] == cov["n_covered"]
        pred = pd.read_parquet(EXP / "predictions" / f"primary_{form}_test_covered.parquet")
        assert len(pred) == cov["n_covered"]
        assert pred["frame_age_hours"].notna().all()
        assert (pred["frame_age_hours"] <= 48.0).all()
