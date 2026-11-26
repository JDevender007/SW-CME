"""Contract tests for the stage 22–28 additions plus pipeline hygiene.

These are cheap by design: they check the causal, arithmetic and provenance properties
that the new modules rely on, not the fitted numbers (those live in `results/` and are
covered by the claim ledger).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CME_DIR = ROOT / "data" / "raw" / "cme"


def test_physics_transit_is_one_au_over_speed():
    from vssc_sw.v2.arrival import AU_KM, physics_transit

    cmes = pd.DataFrame({"linear_speed_kms": [500.0, 1000.0, 0.0, np.nan]})
    tau = physics_transit(cmes)
    assert tau[0] == pytest.approx(AU_KM / 500.0 / 3600.0)
    assert tau[1] == pytest.approx(AU_KM / 1000.0 / 3600.0)
    # a zero or missing speed is clamped to the physical floor, never divided by zero
    assert tau[2] == pytest.approx(AU_KM / 50.0 / 3600.0)
    assert np.isnan(tau[3])


def test_primary_label_set_is_documented_associations_only():
    f = CME_DIR / "matched_events.parquet"
    if not f.exists():
        pytest.skip("CME matches not present")
    from vssc_sw.v2.arrival import load_matched

    d = load_matched(CME_DIR, label_set="primary")
    assert set(d["match_method"].unique()) <= {"catalog_association"}
    assert (d["transit_hours"] > 0).all()
    all_labels = load_matched(CME_DIR, label_set="all")
    assert len(all_labels) > len(d)


def test_in_transit_features_respect_the_reporting_lag():
    from vssc_sw.v2.cme_aware import CME_LAG_H, CME_FEATURES, in_transit_features

    times = pd.date_range("2020-01-01T00:00Z", periods=20, freq="1h")
    events = pd.DataFrame({
        "t_obs": [pd.Timestamp("2020-01-01T00:00Z")],
        "pred_arrival": [pd.Timestamp("2020-01-01T10:00Z")],
        "linear_speed_kms": [600.0],
        "width_deg": [360.0],
        "is_halo": [True],
    })
    f = in_transit_features(times, events).set_index("timestamp_utc")
    assert list(f.columns) == CME_FEATURES

    # before the reporting lag the CME must be invisible
    for h in range(CME_LAG_H):
        t = pd.Timestamp("2020-01-01T00:00Z") + pd.Timedelta(h, unit="h")
        assert f.loc[t, "cme_n_active"] == 0
        assert f.loc[t, "cme_halo_n_active"] == 0
        assert np.isnan(f.loc[t, "cme_halo_hours_to_next"])

    # inside the transit window it is visible, and the countdown is exact
    t = pd.Timestamp("2020-01-01T00:00Z") + pd.Timedelta(CME_LAG_H, unit="h")
    assert f.loc[t, "cme_n_active"] == 1
    assert f.loc[t, "cme_halo_hours_to_next"] == pytest.approx(10.0 - CME_LAG_H)
    assert f.loc[t, "cme_halo_speed_next"] == pytest.approx(600.0)

    # after the predicted arrival it is gone
    t = pd.Timestamp("2020-01-01T10:00Z")
    assert f.loc[t, "cme_n_active"] == 0


def test_halo_is_robust_to_object_dtype_and_missing():
    from vssc_sw.v2.arrival import _halo_mask

    s = pd.Series([True, False, None], dtype=object)
    out = _halo_mask(s)
    assert out.tolist() == [True, False, False]
    assert out.dtype == bool


def test_figure_index_stores_no_drive_letters():
    idx = ROOT / "results" / "exp_09_figures" / "figure_index.json"
    if not idx.exists():
        pytest.skip("figures not generated")
    data = json.loads(idx.read_text(encoding="utf-8"))

    def walk(node):
        if isinstance(node, dict):
            for v in node.values():
                yield from walk(v)
        elif isinstance(node, list):
            for v in node:
                yield from walk(v)
        elif isinstance(node, str):
            yield node

    bad = [s for s in walk(data) if len(s) > 1 and s[1] == ":" and s[0].isalpha()]
    assert not bad, f"absolute drive-letter paths in figure index: {bad[:3]}"


def test_model_manifest_covers_models_and_predictions():
    f = ROOT / "data" / "manifests" / "model_manifest.json"
    if not f.exists():
        pytest.skip("manifest not generated")
    d = json.loads(f.read_text(encoding="utf-8"))
    assert d["n_files"] > 0
    assert d["n_models"] > 0
    for rec in d["files"][:5]:
        assert len(rec["sha256"]) == 64
        assert not rec["path"].startswith("E:")


def test_dataset_manifest_is_portable():
    for f in [ROOT / "data" / "manifests" / "dataset_manifest_core.json",
              ROOT / "data" / "processed" / "v2" / "manifest_core.json"]:
        if not f.exists():
            pytest.skip("dataset manifest not generated")
        d = json.loads(f.read_text(encoding="utf-8"))
        paths = [d["source"]] + [rec["path"] for rec in d["splits"].values()]
        bad = [p for p in paths if len(p) > 1 and p[1] == ":"]
        assert not bad, f"{f.name} stores absolute paths: {bad}"
        # the dataset itself must still be found from the relative path
        for rec in d["splits"].values():
            assert (ROOT / rec["path"]).exists(), rec["path"]


def _script_module(name: str):
    import importlib.util

    p = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(p.stem, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_all_module():
    return _script_module("run_all_v2.py")


def test_orchestrator_resume_follows_execution_order():
    m = _run_all_module()
    labels = [lab for _, lab, _ in m.STAGES]
    # `--from 20` is a figures-and-reports-only resume, not "22..26 then 20,21"
    i20 = m._start_index("20")
    assert labels[i20:-1] == ["20", "21"]

    # resuming after a failed stage 24 must still reach the figures and reports
    i24 = m._start_index("24")
    assert labels[i24:] == ["24", "25", "26", "28", "20", "21", "27"]

    # labels and numbers resolve to the same place
    assert m._start_index("18b") == m._start_index("18.5")
    assert labels[m._start_index("18b")] == "18b"

    # past the end is a no-op; an unknown stage in the middle is an error
    assert m._start_index("30") == len(m.STAGES)
    assert m._start_index("21.5") is None


def test_claim_ledger_matches_the_artefacts():
    """The committed Part D must be exactly what stage 21 would render right now."""
    r = _script_module("21_reports_v2.py")
    v = _script_module("27_verify_claims.py")
    a = r.load_artifacts()
    expected = [ln.rstrip() for ln in r.build_claim_rows(a)]

    text = (ROOT / "docs" / "CLAIM_LEDGER.md").read_text(encoding="utf-8")
    rest = text.split(r.CLAIM_MARKER, 1)[1]
    rest = rest[2:] if rest.startswith("\r\n") else rest[1:]
    actual = [r.CLAIM_MARKER] + [ln.rstrip() for ln in rest.splitlines()]

    cmp = v.compare_rows(expected, actual)
    assert cmp["n_claim_rows"] >= 70
    assert not cmp["drifted_ids"], f"stale claims: {cmp['drifted_ids'][:5]}"
    assert not cmp["missing_ids"] and not cmp["extra_ids"]
    assert cmp["prose_header_matches"] and cmp["ids_contiguous"]


def test_claim_verifier_detects_a_changed_number():
    r = _script_module("21_reports_v2.py")
    v = _script_module("27_verify_claims.py")
    a = r.load_artifacts()
    expected = [ln.rstrip() for ln in r.build_claim_rows(a)]

    doctored = list(expected)
    target = next(i for i, ln in enumerate(doctored) if ln.startswith("| C-"))
    cid = doctored[target].split("|")[1].strip()
    changed = re.sub(r"MAE ([\d.]+)", "MAE 99.999", doctored[target], count=1)
    assert changed != doctored[target]
    doctored[target] = changed

    cmp = v.compare_rows(expected, doctored)
    assert cmp["drifted_ids"] == [cid]
    assert cmp["n_matched"] == cmp["n_claim_rows"] - 1


# ---------------------------------------------------------------------------------------
# Stage 28: feature-family ablation
# ---------------------------------------------------------------------------------------

def _ablation_module():
    from vssc_sw.v2 import ablation as A
    return A


def test_ablation_arms_remove_exactly_one_family():
    A = _ablation_module()
    fam = {"instantaneous": ["a", "b"], "lag": ["c"], "rolling": ["d"],
           "calendar": ["e"]}
    cols = ["a", "b", "c", "d", "e"]
    assert A.arm_columns(cols, fam, None) == cols
    for name, dropped in fam.items():
        kept = A.arm_columns(cols, fam, name)
        assert set(cols) - set(kept) == set(dropped)
        assert len(kept) == len(cols) - len(dropped)


def test_feature_ablation_artefact_is_complete_and_self_consistent():
    p = ROOT / "results" / "exp_15_feature_ablation" / "feature_ablation.csv"
    d = pd.read_csv(p)
    A = _ablation_module()
    # every horizon x family x seed cell is present; nothing was dropped from the report
    assert sorted(d["horizon_h"].unique()) == sorted(A.HORIZONS)
    assert sorted(d["family_removed"].unique()) == sorted(A.FAMILIES)
    assert sorted(d["seed"].unique()) == sorted(A.SEEDS)
    assert len(d) == len(A.HORIZONS) * len(A.FAMILIES) * len(A.SEEDS)
    # the arm really dropped the family's features, and the row counts are shared
    for _, r in d.iterrows():
        assert r["n_features_arm"] < r["n_features_full"]
        assert np.isfinite(r["delta_test"]) and np.isfinite(r["delta_val"])
        assert r["ci_low_test"] <= r["delta_test"] <= r["ci_high_test"]
    # the row set is identical for every arm and seed at a given horizon
    for h, g in d.groupby("horizon_h"):
        assert g["n_test"].nunique() == 1, h
        assert g["n_val"].nunique() == 1, h
        assert g["n_features_full"].nunique() == 1, h
    # dMAE is defined against the full set on the same rows
    for (h, seed), g in d.groupby(["horizon_h", "seed"]):
        assert g["mae_full_test"].nunique() == 1, (h, seed)

