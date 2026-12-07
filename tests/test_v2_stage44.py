"""Contract tests for stage 44 (DEC-068): Task C and the section-8 supplement.

Cheap by design: a synthetic two-class table exercises the whole runner, the saved
predictions are re-scored to prove the reported confusion matrix is the one the
frozen threshold produces, and the label-defining columns are asserted out of the
nowcast arm. Fitted numbers live in `results/exp_31_earth_directed/`.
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


def _synthetic_table() -> tuple[pd.DataFrame, list[str], list[str]]:
    """Three chronological blocks, a learnable label, both classes everywhere."""
    rng = np.random.default_rng(7)
    blocks = [pd.date_range("2010-01-01", periods=700, freq="D", tz="UTC"),
              pd.date_range("2017-01-01", periods=300, freq="D", tz="UTC"),
              pd.date_range("2020-01-01", periods=400, freq="D", tz="UTC")]
    ts = pd.concat([pd.Series(b) for b in blocks], ignore_index=True)
    n = len(ts)
    f0 = rng.normal(size=n)
    y = (f0 + 0.5 * rng.normal(size=n) > 0).astype(int)
    # one feature with missing values, to exercise the imputer
    f1 = rng.normal(size=n)
    f1[rng.choice(n, size=n // 10, replace=False)] = np.nan
    df = pd.DataFrame({"timestamp_utc": ts, "f0": f0, "f1": f1,
                       "f2": rng.normal(size=n), "f3": rng.normal(size=n),
                       "f4": rng.normal(size=n), "f5": rng.normal(size=n)})
    for c in ("linear_speed_kms", "speed2_final_kms", "speed2_20rs_kms",
              "accel_mss", "mass_g"):
        df[c] = rng.normal(size=n)
    df["is_halo"] = y
    cols = ["f0", "f1", "f2", "f3", "f4", "f5"]
    from vssc_sw.v2.earth_directed import nowcast_columns
    return df, cols, nowcast_columns(cols)


def test_nowcast_arm_cannot_read_the_label_definition():
    from vssc_sw.v2.earth_directed import EXCLUDED_FROM_NOWCAST, NOWCAST_COLS, nowcast_columns

    cols = nowcast_columns(["pre_flow_speed_kms_mean", "month_sin"])
    assert cols[-len(NOWCAST_COLS):] == NOWCAST_COLS
    # the columns CDAW derives `is_halo` from are absent, by construction
    assert not set(cols) & set(EXCLUDED_FROM_NOWCAST)

    # and the guard fires if anyone tries to add them
    with pytest.raises(ValueError, match="label's own definition"):
        nowcast_columns(["width_deg"])
    with pytest.raises(ValueError, match="already in the forecast arm"):
        nowcast_columns(["linear_speed_kms"])


def test_best_threshold_is_the_validation_f1_maximum():
    from vssc_sw.v2.earth_directed import best_threshold

    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.4, 0.35, 0.9])
    # threshold 0.35 -> tp=2 fp=1 f1=0.8 ; 0.9 -> tp=1 fp=0 f1=0.667 ; 0.4 -> 0.5
    assert best_threshold(y, s) == pytest.approx(0.35)
    # the threshold is a value of the score vector, never 0.5 by default
    assert best_threshold(y, s) in set(s.tolist())


def test_split_years_is_strictly_chronological():
    from vssc_sw.v2.earth_directed import split_years

    df, _, _ = _synthetic_table()
    parts = split_years(df)
    assert {k: len(v) for k, v in parts.items()} == {"train": 700, "val": 300,
                                                     "test": 400}
    assert pd.to_datetime(parts["train"]["timestamp_utc"]).max().year <= 2016
    assert pd.to_datetime(parts["val"]["timestamp_utc"]).max().year <= 2019
    assert pd.to_datetime(parts["test"]["timestamp_utc"]).min().year >= 2020
    # train ends before val begins, val before test: no row is shared
    assert (parts["train"]["timestamp_utc"].max()
            < parts["val"]["timestamp_utc"].min())
    assert (parts["val"]["timestamp_utc"].max()
            < parts["test"]["timestamp_utc"].min())


def test_runner_end_to_end_and_confusion_matches_saved_predictions(tmp_path):
    from vssc_sw.v2 import earth_directed as ED

    df, cols_f, cols_n = _synthetic_table()
    res = ED.run_earth_directed(df, cols_f, cols_n, tmp_path,
                                block=10, n_boot=40, seed=42)

    assert res["decision"] == "DEC-068" and res["label"] == "is_halo"
    assert set(res["arms"]) == {"forecast", "nowcast"}
    assert res["n"] == {"train": 700, "val": 300, "test": 400}

    for arm, d in res["arms"].items():
        if arm == "nowcast":
            assert d["features"] == cols_f + ED.NOWCAST_COLS
        else:
            assert d["features"] == cols_f
        assert not set(d["features"]) & set(ED.EXCLUDED_FROM_NOWCAST)
        assert d["selected"] in ED.CANDIDATES
        for mname in ED.CANDIDATES:
            r = d["models"][mname]
            tt = r["test"]
            assert tt["tp"] + tt["fp"] + tt["fn"] + tt["tn"] == 400
            assert 0.0 <= r["threshold"] <= 1.0
            assert 0.0 <= tt["accuracy"] <= 1.0
            # the CI is a bracket around the point estimate or explicitly absent
            for k in ("pr_auc", "roc_auc"):
                lo, hi = r["test_ci"][k]
                if lo is not None:
                    assert lo <= tt[k] <= hi

            # the threshold must be the one fixed on validation, and the reported
            # confusion matrix must be what it produces on the saved test rows
            val = pd.read_parquet(tmp_path / f"ed_{arm}_{mname}_val.parquet")
            test = pd.read_parquet(tmp_path / f"ed_{arm}_{mname}_test.parquet")
            assert len(test) == 400 and len(val) == 300
            assert ED.best_threshold(val["y_true"].to_numpy(),
                                     val["y_pred"].to_numpy()) == pytest.approx(
                r["threshold"], abs=1e-12)
            again = ED.E.threshold_report(test["y_true"].to_numpy(),
                                          test["y_pred"].to_numpy(), r["threshold"])
            for k in ("tp", "fp", "fn", "tn"):
                assert again[k] == tt[k]
            assert again["accuracy"] == pytest.approx(tt["accuracy"])
        # climatology carries no threshold metrics and scores at the base rate
        clim = d["models"]["climatology"]["test"]
        assert "tp" not in clim and "threshold" not in d["models"]["climatology"]

    # the artefact on disk is strict JSON (no NaN/Infinity tokens)
    ED.dump_strict(res, tmp_path / "ed.json")
    raw = (tmp_path / "ed.json").read_text(encoding="utf-8")
    json.loads(raw, parse_constant=lambda t: (_ for _ in ()).throw(
        ValueError(t)))
    assert "NaN" not in raw and "Infinity" not in raw

    md = ED.earth_directed_markdown(res)
    counts = {ln.replace("\\|", "").count("|") for ln in md.splitlines()
              if ln.startswith("|") and not ln.startswith("|---")}
    assert counts <= {13, 7}, f"unexpected table shapes: {counts}"


def test_occurrence_confusion_reads_the_saved_cells():
    from vssc_sw.v2.earth_directed import occurrence_confusion

    occ = {"halo": {"6h": {"models": {
        "lightgbm": {"threshold": 0.31, "n_test": 10,
                     "test": {"accuracy": 0.9, "base_rate": 0.25,
                              "tp": 1, "fp": 2, "fn": 3, "tn": 4,
                              "precision": 0.5, "recall": 0.5, "f1": 0.5}},
        "climatology": {"test": {"pr_auc": 0.12}}}}}}
    out = occurrence_confusion(occ)
    r = out["halo"]["6h"]["lightgbm"]
    assert r["accuracy"] == 0.9 and (r["tp"], r["fp"], r["fn"], r["tn"]) == (1, 2, 3, 4)
    assert r["threshold"] == 0.31 and r["n_test"] == 10
    assert r["base_rate"] == 0.25
    # the no-skill row has no confusion matrix to render
    assert "climatology" not in out["halo"]["6h"]


def test_parameter_medae_is_the_median_of_absolute_errors(tmp_path):
    from vssc_sw.v2.earth_directed import parameter_medae

    pd.DataFrame({"y_true": [1.0, 2.0, 3.0], "y_pred": [1.0, 2.0, 5.0]}
                 ).to_parquet(tmp_path / "ridge_y_speed_test.parquet", index=False)
    pd.DataFrame({"y_true": [1.0], "y_pred": [4.0]}
                 ).to_parquet(tmp_path / "median_y_width_test.parquet", index=False)
    # not a test prediction: must be ignored
    pd.DataFrame({"y_true": [1.0], "y_pred": [9.0]}
                 ).to_parquet(tmp_path / "other.parquet", index=False)

    out = parameter_medae(tmp_path)
    assert set(out) == {"ridge_y_speed", "median_y_width"}
    # |0|, |0|, |2| -> median 0 while MAE is 2/3: the two are not interchangeable
    assert out["ridge_y_speed"]["medae"] == pytest.approx(0.0)
    assert out["ridge_y_speed"]["mae"] == pytest.approx(2 / 3)
    assert out["ridge_y_speed"]["n"] == 3
    assert out["median_y_width"]["medae"] == pytest.approx(3.0)


def test_supplement_markdown_keeps_every_table_rectangular():
    from vssc_sw.v2.earth_directed import supplement_markdown

    occ = {"halo": {"6h": {"lightgbm": {"threshold": 0.3, "accuracy": 0.9,
                                        "base_rate": 0.25,
                                        "tp": 1, "fp": 2, "fn": 3, "tn": 4,
                                        "precision": 0.5, "recall": 0.5, "f1": 0.5}}}}
    med = {"lightgbm_y_speed": {"medae": 1.5, "mae": 2.0, "n": 100}}
    md = supplement_markdown(occ, med)
    rows = [ln for ln in md.splitlines() if ln.startswith("|")]
    counts = {ln.replace("\\|", "").count("|") for ln in rows
              if not ln.startswith("|---")}
    assert counts <= {11, 6}, f"unexpected table shapes: {counts}"
    assert "1.5000" in md and "0.9000" in md
    # the base rate travels with the accuracy, and the range is read from the data
    assert "0.2500" in md and "base rates from 0.250 to 0.250" in md


def test_stage_44_is_registered_before_the_reports():
    import importlib.util

    p = ROOT / "scripts" / "run_all_v2.py"
    spec = importlib.util.spec_from_file_location("run_all_v2", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    labels = [lab for _, lab, _ in mod.STAGES]
    assert labels[labels.index("44") + 1] == "45"
    assert mod._start_index("44") < mod._start_index("20")
