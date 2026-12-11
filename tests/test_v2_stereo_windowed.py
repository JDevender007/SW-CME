"""Contracts for the windowed STEREO arm (stage 55, DEC-095).

The evaluable subset definition (transit > 24 h AND both STEREO-A instruments
covered at eruption+24 h) is recomputed independently from the extracted
feature table; the artefact must match it exactly, which also proves no
post-arrival event entered the paired comparison.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

EXP = ROOT / "results" / "exp_42_stereo_windowed"
SUMMARY = EXP / "summary.json"


@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 55 not run")
def test_evaluable_subset_matches_independent_recomputation():
    from vssc_sw.config import paths
    from vssc_sw.v2.arrival import load_matched
    from vssc_sw.v2.coronagraph import MAX_AGE_HOURS, join_causal
    from vssc_sw.v2.stereo_features import INSTRUMENTS_A

    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert s["decision"] == "DEC-095"
    df = load_matched(paths()["cme_dir"], label_set="primary")
    tab = pd.read_parquet(paths()["processed"] / "stereo_features.parquet")
    issue = pd.DatetimeIndex(pd.to_datetime(df["t"], utc=True)) + pd.Timedelta(hours=24)
    cov = pd.Series(True, index=df.index)
    for inst in INSTRUMENTS_A:
        sub = tab[tab["instrument"] == inst]
        j = join_causal(sub, issue, max_age_h=MAX_AGE_HOURS, prefix=f"{inst}_")
        cov &= j[f"{inst}_age_hours"].notna()
    evaluable = cov & (df["transit_hours"] > 24)
    for split in ("train", "val", "test"):
        expect = int((evaluable & (df["split"] == split)).sum())
        assert s["coverage_primary"][split]["n_evaluable"] == expect
    assert s["verdict"] == ("ESTIMABLE" if s["coverage_primary"]["test"]["n_evaluable"] >= 30
                             else "NOT ESTIMABLE")


@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 55 not run")
def test_paired_rows_are_exactly_the_evaluable_events():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    pred = pd.read_parquet(EXP / "predictions" / "primary_lightgbm_test.parquet")
    ev = pred[pred["evaluable"]]
    assert (ev["transit_hours"] > 24).all()
    for form in ("ridge", "lightgbm"):
        rec = s["models"][form]
        assert rec["stereo_a_w24"]["paired_vs_base"]["n"] == len(ev)
        p = pd.read_parquet(EXP / "predictions" / f"primary_{form}_test.parquet")
        assert (p[p["evaluable"]]["transit_hours"] > 24).all()
