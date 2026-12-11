"""Contracts for the STEREO arm (stage 54, DEC-093).

The resize step is checked on a synthetic frame (exact output shape), and the
artefact tests recompute stereo coverage independently from the extracted
feature table rather than trusting the summary's own counts.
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

from vssc_sw.v2 import stereo_features as SF  # noqa: E402

EXP = ROOT / "results" / "exp_41_stereo_arm"
SUMMARY = EXP / "summary.json"


@pytest.mark.parametrize("shape", [(128, 128), (512, 512), (2048, 2048), (1024, 1024)])
def test_resize_always_lands_on_the_dec072_frame_size(shape):
    img = np.random.default_rng(0).integers(0, 60000, shape, dtype=np.uint16)
    out = SF.resize_array(img)
    assert out.shape == (1024, 1024)
    assert out.dtype == img.dtype


def test_resize_of_already_sized_frame_is_identity():
    img = np.arange(1024 * 1024, dtype=np.float32).reshape(1024, 1024)
    assert np.array_equal(SF.resize_array(img), img)


@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 54 not run")
def test_the_written_arm_matches_independent_coverage():
    from vssc_sw.config import paths
    from vssc_sw.v2.arrival import load_matched
    from vssc_sw.v2.coronagraph import MAX_AGE_HOURS, join_causal

    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert s["decision"] == "DEC-093"
    df = load_matched(paths()["cme_dir"], label_set="primary")
    tab = pd.read_parquet(paths()["processed"] / "stereo_features.parquet")
    cov = np.ones(len(df), dtype=bool)
    for inst in SF.INSTRUMENTS_A:
        sub = tab[tab["instrument"] == inst]
        joined = join_causal(sub, df["t"], max_age_h=MAX_AGE_HOURS, prefix=f"{inst}_")
        cov &= joined[f"{inst}_age_hours"].notna().to_numpy()
    expect_test = int((cov & (df["split"] == "test").to_numpy()).sum())
    assert s["coverage_primary"]["test"]["n_stereo_a"] == expect_test
    assert s["verdict"] == ("ESTIMABLE" if expect_test >= 30 else "NOT ESTIMABLE")


@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 54 not run")
def test_paired_rows_are_the_covered_test_events():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    for form in ("ridge", "lightgbm"):
        rec = s["models"][form]
        assert rec["stereo_a"]["paired_vs_base"]["n"] == rec["stereo_a"]["n_test_covered"]
        pred = pd.read_parquet(EXP / "predictions" / f"primary_{form}_test.parquet")
        n_cov = int(pred["stereo_covered"].sum())
        assert rec["stereo_a"]["n_test_covered"] == n_cov
        assert rec["lasco_stereo_a"]["paired_vs_lasco"]["n"] == int(
            (pred["stereo_covered"] & pred["lasco_covered"]).sum())
