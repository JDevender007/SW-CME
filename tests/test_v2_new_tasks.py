"""Contract tests for the stage 22–29 additions plus pipeline hygiene.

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
    from vssc_sw.v2.cme_aware import CME_FEATURES, CME_LAG_H, in_transit_features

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
    # the dataset itself is gitignored; a fresh checkout can still verify that
    # the manifest stores relative paths, but cannot verify files it does not have
    for f in [ROOT / "data" / "manifests" / "dataset_manifest_core.json",
              ROOT / "data" / "processed" / "v2" / "manifest_core.json"]:
        if not f.exists():
            pytest.skip("dataset manifest not generated")
        d = json.loads(f.read_text(encoding="utf-8"))
        paths = [d["source"]] + [rec["path"] for rec in d["splits"].values()]
        bad = [p for p in paths if len(p) > 1 and p[1] == ":"]
        assert not bad, f"{f.name} stores absolute paths: {bad}"
        # the dataset must be found from the relative path -- when it is present
        present = [rec["path"] for rec in d["splits"].values()
                   if (ROOT / rec["path"]).exists()]
        if not present:
            continue
        assert len(present) == len(d["splits"]), (
            f"{f.name} references splits that are not on disk: "
            f"{sorted({r['path'] for r in d['splits'].values()} - set(present))}")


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
    scripts = [s for _, _, s in m.STAGES]
    # `--from 20` is a regenerate-the-outputs resume: figures, reports, ledger
    # check, completion report
    i20 = m._start_index("20")
    assert labels[i20:] == ["20", "21", "27", "30"]

    # resuming after a failed stage 24 must still reach the figures and reports
    # (stages 31/32 feed the figures, so they run before 20)
    i24 = m._start_index("24")
    assert labels[i24:] == ["24", "25", "26", "28", "29", "31", "32", "33", "34",
                            "35", "36", "37", "38", "39", "40", "41", "42", "43",
                            "44", "45", "47", "48", "49", "50", "51", "52", "53", "54", "55",
                            "56", "57", "58", "59", "60", "61", "62", "63", "64", "20", "21", "27", "30"]

    # labels and numbers resolve to the same place
    assert m._start_index("18b") == m._start_index("18.5")
    assert labels[m._start_index("18b")] == "18b"

    # the pre-registered stages are registered and resumeable
    assert labels[m._start_index("31")] == "31"
    assert labels[m._start_index("32")] == "32"
    assert m._start_index("31") < m._start_index("20")
    # stage 43 (DEC-066 wavelength gate) joins the plan before the reports, so a
    # resume that reaches 20 also re-runs it and no report can cite a plan
    # without it
    assert labels[m._start_index("43")] == "43"
    assert m._start_index("43") < m._start_index("20")

    # stage 30 is last; past the end is a no-op; an unknown stage is an error
    assert labels[m._start_index("30")] == "30"
    assert m._start_index("30") == len(m.STAGES) - 1
    assert m._start_index("36") == m._start_index("35") + 1
    assert m._start_index("37") == m._start_index("36") + 1
    assert m._start_index("38") == m._start_index("37") + 1
    assert m._start_index("39") == m._start_index("38") + 1
    assert m._start_index("40") == m._start_index("39") + 1
    assert m._start_index("41") == m._start_index("40") + 1
    assert m._start_index("42") == m._start_index("41") + 1
    # stage 44 (DEC-068 Task C) and stage 45 (DEC-069 CNN-LSTM) join the plan
    # before the reports too, and the past-the-end probe moves to 48
    assert labels[m._start_index("44")] == "44"
    assert m._start_index("44") == m._start_index("43") + 1
    assert m._start_index("44") < m._start_index("20")
    assert labels[m._start_index("45")] == "45"
    assert m._start_index("45") == m._start_index("44") + 1
    assert m._start_index("45") < m._start_index("20")
    # stage 46 (DEC-072 coronagraph features) sits before stage 22 because the
    # arrival model joins its table; a resume that reaches 22 must rebuild it first
    assert labels[m._start_index("46")] == "46"
    assert scripts[m._start_index("46")] == "46_coronagraph_features.py"
    assert m._start_index("46") < m._start_index("22")
    # stage 47 (DEC-073 thin multimodal) runs after the deep comparison and before
    # the figures, so a resume that reaches 20 renders its table too
    assert labels[m._start_index("47")] == "47"
    assert m._start_index("47") == m._start_index("45") + 1
    assert m._start_index("47") < m._start_index("20")
    # stage 48 (DEC-075 optional outputs) reads the stage-22 arrival model, so it
    # runs after 47 and before the reports that render it
    assert labels[m._start_index("48")] == "48"
    assert scripts[m._start_index("48")] == "48_optional_outputs.py"
    assert m._start_index("48") == m._start_index("47") + 1
    assert m._start_index("48") < m._start_index("20")
    # stage 49 (DEC-078 rate-of-change, W-06) runs after 48 and before the reports
    assert labels[m._start_index("49")] == "49"
    assert scripts[m._start_index("49")] == "49_rate_of_change.py"
    assert m._start_index("49") == m._start_index("48") + 1
    assert m._start_index("49") < m._start_index("20")
    # stage 50 (DEC-080 capacity probe) runs after 49 and before the reports
    assert labels[m._start_index("50")] == "50"
    assert scripts[m._start_index("50")] == "50_capacity_probe.py"
    assert m._start_index("50") == m._start_index("49") + 1
    assert m._start_index("50") < m._start_index("20")
    # stage 51 (DEC-082 unreachable-cells attempt) runs after 50 and before the reports
    assert labels[m._start_index("51")] == "51"
    assert scripts[m._start_index("51")] == "51_unreachable_attempt.py"
    assert m._start_index("51") == m._start_index("50") + 1
    assert m._start_index("51") < m._start_index("20")
    # stage 52 (DEC-085 multimodal ablations) runs after 51 and before the reports
    assert labels[m._start_index("52")] == "52"
    assert scripts[m._start_index("52")] == "52_multimodal_ablations.py"
    assert m._start_index("52") == m._start_index("51") + 1
    assert m._start_index("52") < m._start_index("20")
    # stage 53 (DEC-089 coronagraph coverage evaluation) runs after 52
    assert labels[m._start_index("53")] == "53"
    assert scripts[m._start_index("53")] == "53_coronagraph_coverage_eval.py"
    assert m._start_index("53") == m._start_index("52") + 1
    assert m._start_index("53") < m._start_index("20")
    # stage 54 (DEC-093 STEREO arm) runs after 53 and before the reports
    assert labels[m._start_index("54")] == "54"
    assert scripts[m._start_index("54")] == "54_stereo_arm.py"
    assert m._start_index("54") == m._start_index("53") + 1
    assert m._start_index("54") < m._start_index("20")
    # stage 55 (DEC-095 windowed STEREO arm) runs after 54 and before the reports
    assert labels[m._start_index("55")] == "55"
    assert scripts[m._start_index("55")] == "55_stereo_windowed.py"
    assert m._start_index("55") == m._start_index("54") + 1
    assert m._start_index("55") < m._start_index("20")
    # stages 56-59 (DEC-097..100) follow in numeric order before the reports
    for a, b in (("55", "56"), ("56", "57"), ("57", "58"), ("58", "59"),
                 ("59", "60"), ("60", "61"), ("61", "62"), ("62", "63")):
        assert labels[m._start_index(b)] == b
        assert m._start_index(b) == m._start_index(a) + 1
        assert m._start_index(b) < m._start_index("20")
    assert scripts[m._start_index("56")] == "56_c3_arm.py"
    assert scripts[m._start_index("57")] == "57_stereo_w48.py"
    assert scripts[m._start_index("58")] == "58_drag_model.py"
    assert scripts[m._start_index("59")] == "59_explainability_probe.py"
    assert scripts[m._start_index("60")] == "60_c3_only_arm.py"
    assert scripts[m._start_index("61")] == "61_stereo_w48.py"
    assert scripts[m._start_index("62")] == "62_drag_profile.py"
    assert scripts[m._start_index("63")] == "63_stereo_w72.py"
    assert scripts[m._start_index("64")] == "64_improvement_probe.py"
    # a number past the newest stage still resolves past the end
    assert m._start_index("65") == len(m.STAGES)
    assert m._start_index("21.5") is None


def test_completion_report_rows_are_all_sourced():
    """Stage 30 attestations must be recomputed from artefacts (DEC-038)."""
    from vssc_sw.v2 import completion as C

    rep = C.collect()

    # verdict is a pure function of the checks, never asserted independently
    assert rep["verdict"] in {"PASS", "FAIL"}
    assert rep["verdict"] == ("PASS" if all(c["ok"] for c in rep["checks"])
                              else "FAIL")
    # the ablation stages add one check each, and only when their artefact exists
    # (a fresh clone has them; a partial tree may not) - the count is derived, not
    # pinned, so the assertion tracks what stage 30 can actually attest
    n_expected = 14 + sum(
        1 for rel in ("exp_22_aia_cadence/aia_cadence.json",
                      "exp_23_aia_window/aia_window.json",
                      "exp_24_aia_resolution/aia_resolution.json",
                      "exp_25_aia_association/aia_association.json",
                      "exp_26_aia_launch/aia_launch.json",
                      "exp_27_aia_content/aia_content.json",
                      "exp_28_aia_capacity/aia_capacity.json",
                      "exp_29_aia_fov/aia_fov.json")
        if (ROOT / "results" / rel).exists())
    assert rep["n_checks"] == len(rep["checks"]) == n_expected
    assert rep["n_attestations"] == len(rep["attestations"]) >= 10
    ids = {c["id"] for c in rep["checks"]}
    assert "K-12" in ids and "K-13" in ids and "K-14" in ids and "K-15" in ids
    if (ROOT / "results" / "exp_23_aia_window" / "aia_window.json").exists():
        assert "K-16" in ids
    if (ROOT / "results" / "exp_24_aia_resolution" / "aia_resolution.json").exists():
        assert "K-17" in ids
    if (ROOT / "results" / "exp_25_aia_association" / "aia_association.json").exists():
        assert "K-18" in ids
    if (ROOT / "results" / "exp_26_aia_launch" / "aia_launch.json").exists():
        assert "K-19" in ids
    if (ROOT / "results" / "exp_27_aia_content" / "aia_content.json").exists():
        assert "K-20" in ids
    if (ROOT / "results" / "exp_28_aia_capacity" / "aia_capacity.json").exists():
        assert "K-21" in ids
    if (ROOT / "results" / "exp_29_aia_fov" / "aia_fov.json").exists():
        assert "K-22" in ids

    att_ids = [a["id"] for a in rep["attestations"]]
    chk_ids = [c["id"] for c in rep["checks"]]
    assert len(att_ids) == len(set(att_ids))
    assert len(chk_ids) == len(set(chk_ids))

    allowed = {"Governance", "Execution", "Data", "Results"}
    assert allowed == {a["section"] for a in rep["attestations"]}

    # every row names an evidence label and a project-relative source
    for row in rep["attestations"] + rep["gaps"]:
        assert row["label"] in C.LABELS
        assert row["statement"] and row["source"]
        assert not re.search(r"[A-Za-z]:\\", row["source"])
    for c in rep["checks"]:
        assert c["source"] and not re.search(r"[A-Za-z]:\\", c["source"])

    # documented gaps are stated, never silently dropped
    gap_ids = {g["id"] for g in rep["gaps"]}
    assert {"G-01", "G-03", "G-04", "G-05"} <= gap_ids

    # the markdown is a rendering of the same JSON: same verdict, no drive letters
    md = C.render(rep)
    assert "PROJECT COMPLETION REPORT" in md
    assert f"**Verdict: {rep['verdict']}**" in md
    assert not re.search(r"[A-Za-z]:\\", md)


def test_six_hour_paths_are_configured_and_separate_from_daily():
    """DEC-037: the 6 h corpus must never be discoverable by the daily extractor."""
    from vssc_sw.config import load_config, paths

    P = paths()
    cfg = load_config()
    assert cfg["paths"]["aia_193_6h"] == "raw/SWP_193_6h"
    assert cfg["paths"]["aia_211_6h"] == "raw/SWP_211_6h"
    for key, daily in (("aia_193_6h", "aia_193"), ("aia_211_6h", "aia_211")):
        assert P[key] != P[daily]
        assert P[key].parent == P[daily].parent     # same raw/ corpus, own subtree
        assert P["dataset_root"] in P[key].parents  # resolved from config, not hardcoded

    # _discover() rglobs only the daily keys; no 6 h file may ever appear in it
    from vssc_sw.data.aia import _discover

    six_roots = (str(P["aia_193_6h"]), str(P["aia_211_6h"]))
    leaked = [f for f in _discover() if any(f.startswith(s) for s in six_roots)]
    assert not leaked, f"6 h files leaking into the daily discovery: {leaked[:3]}"


def test_six_hour_downloader_contract():
    """DEC-037: URL, layout and manifest contract of scripts/download_aia_6h.py."""
    import csv as _csv
    import tempfile
    from datetime import date

    m = _script_module("download_aia_6h.py")

    assert m.SLOTS == (0, 6, 12, 18)
    assert m.CHANNELS == ("0193", "0211")

    # deterministic archive URL, same shape as the daily manifest's own URLs
    assert m.url_for(date(2015, 6, 1), 6, "0193") == (
        "https://jsoc1.stanford.edu/data/aia/synoptic/2015/06/01/H0600/"
        "AIA20150601_0600_0193.fits")

    # layout mirrors the daily tree: raw/SWP_193_6h/193/YYYY/M/D/<file>, unpadded M/D
    from vssc_sw.config import paths

    P = paths()
    p = m.local_path(P["dataset_root"], date(2015, 6, 1), 6, "0193")
    assert p.name == "AIA20150601_0600_0193.fits"
    assert p.parent.name == "1" and p.parent.parent.name == "6"
    assert P["aia_193_6h"] in p.parents
    assert P["aia_193"] not in p.parents

    # one tool must be able to read both manifests: identical columns
    daily_manifest = P["dataset_root"] / "download_manifest_daily.csv"
    if not daily_manifest.exists():
        pytest.skip("daily download manifest not present in this checkout")
    with open(daily_manifest, newline="", encoding="utf-8") as f:
        assert m.MANIFEST_COLUMNS == next(_csv.reader(f))

    # every (date, slot, channel) is one job with a globally unique filename
    jobs = m.build_jobs(date(2015, 1, 1), date(2015, 1, 2))
    assert len(jobs) == 2 * len(m.SLOTS) * len(m.CHANNELS)
    names = {m.filename_for(d, h, c) for d, h, c in jobs}
    assert len(names) == len(jobs)

    # content check used on every downloaded byte: FITS magic, nothing else assumed
    with tempfile.TemporaryDirectory() as td:
        bad = Path(td) / "bad.fits"
        bad.write_bytes(b"definitely not a FITS file")
        good = Path(td) / "good.fits"
        good.write_bytes(b"SIMPLE  =" + b" " * 71)
        assert not m.fits_magic_ok(bad)
        assert m.fits_magic_ok(good)


def test_donki_downloader_contract():
    """DEC-012 -> DEC-039: chunking, key handling and manifest of download_donki.py."""
    import csv as _csv
    import tempfile
    from datetime import date, timedelta

    m = _script_module("download_donki.py")

    # --- chunking: inclusive windows, never over the API's 60-day ceiling ------
    spans = m.chunk_ranges(date(2010, 1, 1), date(2026, 1, 10))
    assert spans[0] == (date(2010, 1, 1), date(2010, 3, 1))
    assert spans[-1][1] == date(2026, 1, 10)
    for i, (s, e) in enumerate(spans):
        assert (e - s).days + 1 <= 60, f"chunk {i} exceeds the 60-day limit"
        if i:                       # contiguous and non-overlapping
            assert s == spans[i - 1][1] + timedelta(days=1)
    # the union must cover every day of the window exactly once
    total = sum((e - s).days + 1 for s, e in spans)
    assert total == (date(2026, 1, 10) - date(2010, 1, 1)).days + 1

    # --- key handling: stored URLs are keyless, the key rides only at request --
    keyless = m.url_for(date(2015, 6, 1), date(2015, 7, 30))
    assert keyless == ("https://api.nasa.gov/DONKI/CME"
                       "?startDate=2015-06-01&endDate=2015-07-30")
    assert "api_key" not in keyless
    assert "api_key" in m.authenticated(keyless, "SECRET-KEY")
    assert m.authenticated(keyless, "SECRET-KEY").endswith("&api_key=SECRET-KEY")
    assert m.scrub("boom SECRET-KEY while fetching", "SECRET-KEY") == (
        "boom *** while fetching")

    # --- payload validation: a list, every activityID inside the window -------
    ok, err = m.validate_records([{"activityID": "2015-06-15-CME-001"}],
                                 date(2015, 6, 1), date(2015, 7, 30))
    assert err == "" and len(ok) == 1
    _, err = m.validate_records([{"activityID": "2015-08-02-CME-001"}],
                                date(2015, 6, 1), date(2015, 7, 30))
    assert "outside window" in err
    _, err = m.validate_records({"not": "a list"},
                                date(2015, 6, 1), date(2015, 7, 30))
    assert "expected a JSON list" in err

    # --- layout: one JSON per chunk under donki_dir, portable relative paths ---
    from vssc_sw.config import paths

    P = paths()
    p = m.local_path(P["donki_dir"], date(2015, 6, 1), date(2015, 7, 30))
    assert p.name == "2015-06-01_2015-07-30.json"
    assert p.parent.name == "CME"
    assert P["donki_dir"] in p.parents
    assert not m.rel(p).startswith(("E:", "C:", "/")), m.rel(p)
    assert m.MANIFEST_COLUMNS == ["chunk_id", "endpoint", "start", "end", "url",
                                  "file", "records", "bytes", "status", "error",
                                  "timestamp"]

    # --- resume rule: only `verified` with the file at the recorded size ------
    with tempfile.TemporaryDirectory() as td:
        dest = Path(td) / "chunk.json"
        dest.write_bytes(b"x" * 10)
        row = {"status": "verified", "bytes": "10"}
        assert m.already_verified(row, dest)
        assert not m.already_verified({"status": "failed", "bytes": "10"}, dest)
        assert not m.already_verified({"status": "verified", "bytes": "99"}, dest)
        assert not m.already_verified(None, dest)

    # --- the artefact on disk must obey the same no-key contract --------------
    mf = P["donki_dir"] / m.MANIFEST_NAME
    if not mf.exists():
        pytest.skip("DONKI manifest not generated")
    with open(mf, newline="", encoding="utf-8") as f:
        rows = list(_csv.DictReader(f))
    assert rows, "empty DONKI manifest"
    assert {r["status"] for r in rows} <= {"verified", "failed"}
    for r in rows:
        assert "api_key" not in r["url"], "key leaked into the manifest URL"
        assert r["url"].startswith("https://api.nasa.gov/DONKI/CME?")
        assert r["file"].startswith("data/raw/donki/")
        assert ":" not in r["file"][:2], f"drive letter in {r['file']}"
    # the whole directory must be free of the key value
    from vssc_sw.config import nasa_api_key

    k = nasa_api_key()
    if k:
        for f in list(P["donki_dir"].rglob("*.csv")) + \
                list(P["donki_dir"].rglob("*.log")):
            assert k not in f.read_text(encoding="utf-8", errors="ignore"), (
                f"API key present in {f.name}")


def test_six_hour_manifest_flush_survives_reader_lock():
    """DEC-037: a concurrent reader must not abort the run's progress loop.

    Regression for 2026-11-29 17:00:41 -- `os.replace` raised PermissionError
    because another process held the manifest open, the exception escaped the
    progress loop, and the run kept downloading while recording nothing.
    """
    import tempfile

    m = _script_module("download_aia_6h.py")

    rows = {"a.fits": {"filename": "a.fits", "channel": "0193",
                       "date": "2015-06-01", "url": "u",
                       "expected_size": "10", "actual_size": "10",
                       "status": "verified", "error": "",
                       "timestamp": "2026-11-29T00:00:00Z"}}

    with tempfile.TemporaryDirectory() as td:
        dest = Path(td) / m.MANIFEST_NAME

        # two readers block the first replace, the third succeeds: no raise
        real_replace, calls = m.os.replace, {"n": 0}

        def flaky(src, dst):
            calls["n"] += 1
            if calls["n"] <= 2:
                raise PermissionError(13, "file in use", str(dst))
            return real_replace(src, dst)

        m.os.replace = flaky
        try:
            m.save_manifest(dest, rows)          # must not raise
        finally:
            m.os.replace = real_replace
        assert calls["n"] == 3, "replace was not retried"
        assert dest.exists()
        assert "api_key" not in dest.read_text(encoding="utf-8")

        # it gives up cleanly rather than looping forever
        def always_locked(src, dst):
            raise PermissionError(13, "file in use", str(dst))

        m.os.replace = always_locked
        try:
            with pytest.raises(PermissionError, match="after 10 attempts"):
                m.save_manifest(dest, rows)
        finally:
            m.os.replace = real_replace
        # the complete manifest is left behind for the next attempt to publish
        assert dest.with_name(m.MANIFEST_NAME + ".tmp").exists()


def test_six_hour_resume_accepts_unrecorded_but_verified_files():
    """A file that landed while the manifest was stuck must not be re-fetched."""
    import tempfile

    m = _script_module("download_aia_6h.py")

    with tempfile.TemporaryDirectory() as td:
        dest = Path(td) / "AIA20150601_0000_0193.fits"
        assert not m.already_verified(None, dest)          # absent: fetch it

        dest.write_bytes(b"SIMPLE  =" + b" " * 71 + b"\0" * 8192)
        assert m.fits_magic_ok(dest)
        # on disk, verified by construction (os.replace runs post-checks),
        # but no manifest row: the bug would have re-downloaded this
        assert m.already_verified(None, dest)

        # a manifest row still wins, in both directions
        assert not m.already_verified({"status": "failed"}, dest)
        assert not m.already_verified({"status": "missing"}, dest)
        assert not m.already_verified({"status": "verified", "actual_size": "99"},
                                      dest)
        assert m.already_verified(
            {"status": "verified", "actual_size": str(dest.stat().st_size)},
            dest)

        # a truncated file at the final path is not waved through
        tiny = Path(td) / "tiny.fits"
        tiny.write_bytes(b"SIMPLE  =" + b" " * 71)
        assert not m.already_verified(None, tiny)


def test_download_status_interface_reconciles():
    """The status view must add up and stay portable (DEC-037)."""
    m = _script_module("download_status.py")
    from vssc_sw.config import paths

    if not (paths()["dataset_root"] / "download_manifest_6h.csv").exists():
        pytest.skip("6 h download manifest not present in this checkout")
    s = m.collect()

    assert s["status"] in {"not_started", "running", "complete"}
    assert s["health"] in {"ok", "stale", "n/a"}
    assert s["total"] > 0

    c = s["counts"]
    assert set(c) == {"verified", "missing", "failed"}
    assert sum(c.values()) == s["resolved"]
    assert s["resolved"] + s["pending"] == s["total"]
    assert 0.0 <= s["progress"] <= 1.0
    assert 0.0 <= s["bytes_progress"] <= 1.0 or s["bytes_done"] > s["bytes_estimate"]
    assert s["bytes_estimate"] > 0

    if s["session_start"] is not None:
        assert s["elapsed_s"] >= 0
    if s["eta_s"] is not None:
        assert s["eta_s"] >= 0
        assert s["finish_at"] is not None

    # both views must render, agree, and carry project-relative paths only
    text = m.render(s)
    assert "progress" in text and f"{100 * s['progress']:.1f}%" in text
    blob = json.dumps(s, default=str)
    assert not re.search(r"[A-Za-z]:\\", blob), "absolute path leaked into --json"
    assert not re.search(r"[A-Za-z]:\\", text), "absolute path leaked into render()"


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


def test_claim_verifier_flags_an_unescaped_pipe_as_a_malformed_row():
    """A bare `|` inside a claim text splits the markdown row into extra cells.

    Text-diffing cannot catch it because the same bug regenerates the same broken
    row; the cell count can. Regression for the `|delta MAE|` rows.
    """
    v = _script_module("27_verify_claims.py")
    good = ("| C-900 | claim | `artefact.json` | detail with \\|B\\| escaped "
            "| 2010-05-13 | `[VERIFIED-RESULT]` | VERIFIED |")
    assert v.n_cells(good) == 8  # 7 columns + the trailing pipe

    broken = good.replace("\\|B\\|", "|B|")
    assert v.n_cells(broken) == 10
    cmp = v.compare_rows([good], [broken], header_pipes=8)
    assert cmp["n_bad_shape"] == 1
    assert cmp["bad_shape_ids"] == ["C-900"]

    # the shape check is independent of the text diff: the same broken row on both
    # sides is "not drifted" and still malformed
    broken2 = broken.replace("C-900", "C-901")
    good2 = good.replace("C-900", "C-902")
    same_bad = v.compare_rows([good2, broken2], [good2, broken2], header_pipes=8)
    assert same_bad["n_drifted"] == 0 and same_bad["n_bad_shape"] == 1
    assert same_bad["bad_shape_ids"] == ["C-901"]

    # without a header, the narrowest row is the reference (escaping only adds pipes)
    no_header = v.compare_rows([good2, broken2], [good2, broken2])
    assert no_header["n_bad_shape"] == 1 and no_header["n_cells_expected"] == 8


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


# ---------------------------------------------------------------------------------------
# Stage 29: model-choice sensitivity
# ---------------------------------------------------------------------------------------

def _selection_module():
    from vssc_sw.v2 import selection as S
    return S


def test_selection_common_frame_keeps_only_rows_every_model_has():
    S = _selection_module()
    # three candidates, one of which is missing the last timestamp: the join must drop
    # that row for every model, because a paired dMAE over unequal rows is not paired
    ts = pd.date_range("2020-01-01", periods=4, freq="D", tz="UTC")
    frames = {
        "a": pd.DataFrame({"timestamp": ts, "y_true": [1.0, 2.0, 3.0, 4.0],
                           "y_pred": [1.1, 2.1, 3.1, 4.1]}),
        "b": pd.DataFrame({"timestamp": ts, "y_true": [1.0, 2.0, 3.0, 4.0],
                           "y_pred": [1.2, 2.2, 3.2, 4.2]}),
        "c": pd.DataFrame({"timestamp": ts[:3], "y_true": [1.0, 2.0, 3.0],
                           "y_pred": [1.3, 2.3, 3.3]}),
    }
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for m, f in frames.items():
            f.to_parquet(d / f"{m}_p_1h_test.parquet", index=False)
        out = S.common_frame(d, ["a", "b", "c"], "p", 1, "test")
        assert len(out) == 3            # the fourth row is dropped for all three
        assert list(out["timestamp"]) == list(ts[:3])
        # every candidate is a column, and the shared y_true is not duplicated
        assert set(out.columns) == {"timestamp", "y_true", "a", "b", "c"}
        maes = S.common_maes(d, ["a", "b", "c"], "p", 1, "test")
        assert maes["n"] == 3
        # a is the closest on the shared rows, so it ranks first
        assert S.rank_on(maes, ["a", "b", "c"])["a"] == 1
        # a model that has no file at all makes the whole frame unavailable
        assert S.common_frame(d, ["a", "b", "absent"], "p", 1, "test") is None


def test_selection_artefact_is_complete_and_decisive_rule_is_consistent():
    _selection_module()  # the module must import; artefacts checked below
    tab = pd.read_csv(ROOT / "results" / "exp_16_selection_sensitivity"
                      / "selection_sensitivity.csv")
    summary = json.loads((ROOT / "results" / "exp_16_selection_sensitivity"
                          / "selection_sensitivity.json").read_text(encoding="utf-8"))

    # all 20 tasks, six candidates each, exactly one selected model per task
    assert len(tab) == 20
    assert (tab["n_candidates"] == 6).all()
    assert tab["selected_model"].notna().all()
    assert set(tab["param"]) == set(pd.read_csv(
        ROOT / "results" / "exp_03_trees" / "tree_models.csv")["param"])

    # the runner-up is a different model from the one selected
    assert (tab["runner_up_model"] != tab["selected_model"]).all()

    # decisive <=> the 95 % CI of dMAE excludes zero, exactly as documented
    excludes_zero = ~((tab["ci_low"] <= 0) & (tab["ci_high"] >= 0))
    assert (tab["decisive"].astype(bool) == excludes_zero).all()
    assert (tab["ci_low"] <= tab["delta_mae"]).all()
    assert (tab["delta_mae"] <= tab["ci_high"]).all()

    # the summary is a summary of the table, not an independent number
    assert summary["n_tasks"] == len(tab)
    assert summary["n_decisive"] == int(tab["decisive"].astype(bool).sum())
    assert summary["n_not_decisive"] == len(tab) - summary["n_decisive"]
    assert summary["n_selected_is_test_best_common"] == int(
        tab["selected_is_test_best_common"].astype(bool).sum())
    assert summary["n_val_ranking_changed_by_fair_rows"] == int(
        tab["val_ranking_changed_by_fair_rows"].astype(bool).sum())
    assert summary["mean_abs_delta_mae"] == pytest.approx(
        tab["delta_mae"].abs().mean())

    # pairing: every comparison ran on rows both models actually predict. The pair is a
    # two-way intersection and the all-candidate frame a six-way one, so the pair can
    # only be a superset of it — never smaller.
    assert (tab["n_common_pair"] > 0).all()
    assert (tab["n_common_pair"] >= tab["n_common_all_test"]).all()
    assert (tab["mae_selected_common"] > 0).all() and (tab["mae_runnerup_common"] > 0).all()

    # the headline conclusion this stage was built to test: no selection could have
    # turned "beats persistence" into "loses to persistence"
    assert summary["n_selection_flips_beats_persistence"] == 0
    assert summary["n_runner_up_beats_persistence"] == len(tab)
    assert (tab["selection_flips_beats_persistence"].astype(bool) == False).all()  # noqa: E712
    # and the selection effect is small relative to the margin it is measured against
    assert summary["max_selection_effect_vs_margin"] < 1.0
    assert summary["max_selection_effect_pct_of_persistence"] < 5.0


def _cadence_doc(wins_day: int, kept_day: bool) -> dict:
    """Minimal stage-35 summary: two parameters, five horizons each."""
    params = ["flow_speed_kms", "b_field_mag_avg_nt"]
    tasks, vtab, vday = {}, {}, {}
    for p in params:
        for h in (1, 3, 6, 12, 24):
            task = f"{p}_{h}h"
            tasks[task] = {
                "param": p, "horizon_h": h, "n_test": 100,
                "mae_tabular": 10.0, "mae_daily": 10.1, "mae_six": 10.0,
                "r2_tabular": 0.9, "r2_daily": 0.9, "r2_six": 0.9,
                "six_vs_tabular": {"delta_mae": 0.0, "ci95": [0.0, 0.0],
                                   "significant": False, "favours": "neither"},
                "six_vs_daily": {"delta_mae": -0.1, "ci95": [-0.2, -0.1],
                                 "significant": True, "favours": "six_hourly"},
                "material_vs_tabular": "neither",
                "material_vs_daily": "six_hourly",
                "pct_vs_tabular": 0.0, "pct_vs_daily": -1.0,
                "epochs": {"tabular": 10.0, "daily": 10.0, "six_hourly": 10.0},
            }
            vtab[task] = {"param": p, "horizon_h": h, "mae_tabular": 10.0,
                          "delta_mae": 0.0, "ci95": [0.0, 0.0],
                          "significant": False, "favours": "neither"}
            vday[task] = {"param": p, "horizon_h": h, "mae_tabular": 10.1,
                          "delta_mae": -0.1, "ci95": [-0.2, -0.1],
                          "significant": True, "favours": "six_hourly"}

    def verdicts(block: dict, wins: int, kept: bool) -> dict:
        out = {}
        for i, p in enumerate(params):
            w = wins if (i == 0 or kept) else 0
            out[p] = {"significant_wins": w, "significant_losses": 0,
                      "verdict": "no_significant_gain",
                      "material_wins": w, "material_losses": 0,
                      "verdict_material": ("keep_image_input" if kept and w >= 2
                                           else "no_material_effect")}
        return out

    return {
        "stage": 35, "decision": "DEC-049",
        "design": {"conv_params": 1, "max_epochs": 30, "patience": 5},
        "caches": {"daily": {"frames": 1, "first": "2020-01-01",
                             "last": "2020-01-02"},
                   "six_hourly": {"frames": 4, "first": "2020-01-01T00:00",
                                  "last": "2020-01-02T18:00"}},
        "rows": {"kept": {"train": 10, "val": 10, "test": 10},
                 "dropped": {"train": 0, "val": 0, "test": 0}},
        "reproduction": {"available": True, "source": "x.csv", "n_matched": 4,
                         "max_abs_delta_mae": 0.0, "median_abs_delta_mae": 0.0},
        "tasks": tasks,
        "six_vs_tabular": {"verdicts": verdicts(vtab, 0, False),
                           "materiality": {"floor_pct": 0.5, "n_wins": 0,
                                           "n_losses": 0, "tasks_wins": [],
                                           "tasks_losses": [],
                                           "max_win_pct": 0.0,
                                           "max_loss_pct": 0.0}},
        "six_vs_daily": {"verdicts": verdicts(vday, wins_day, kept_day),
                         "materiality": {"floor_pct": 0.5, "n_wins": wins_day,
                                         "n_losses": 0, "tasks_wins": [],
                                         "tasks_losses": [],
                                         "max_win_pct": -1.0,
                                         "max_loss_pct": 0.0}},
        "compute": {"device": "cpu", "fits": 120, "total_train_seconds": 60.0},
    }


def test_cadence_report_says_nothing_stronger_than_the_counts(tmp_path):
    """DEC-049: the report's verdict sentence is chosen from the measured counts.

    Two scattered material wins that do not cluster on a parameter must not be
    rendered as "cadence does matter"; with no wins at all the report must say so.
    """
    m = _script_module("35_aia_cadence.py")

    scattered = tmp_path / "scattered.md"
    m._write_report(_cadence_doc(wins_day=2, kept_day=False), scattered)
    text = scattered.read_text(encoding="utf-8")
    assert "removes part of the damage without repairing it" in text
    assert "cadence does matter" not in text.lower()

    kept = tmp_path / "kept.md"
    m._write_report(_cadence_doc(wins_day=3, kept_day=True), kept)
    assert "carries the image input part of the way" in kept.read_text(encoding="utf-8")

    nothing = tmp_path / "nothing.md"
    m._write_report(_cadence_doc(wins_day=0, kept_day=False), nothing)
    assert "both readings are negative" in nothing.read_text(encoding="utf-8")


def test_cadence_report_escapes_the_pipe_in_the_b_field_label() -> None:
    """A bare |B| would split the markdown row into two cells."""
    m = _script_module("35_aia_cadence.py")
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "r.md"
        m._write_report(_cadence_doc(wins_day=2, kept_day=False), out)
        rows = [ln for ln in out.read_text(encoding="utf-8").splitlines()
                if ln.startswith("| ") and not ln.startswith("|---")]
    assert rows, "no table rows written"
    for row in rows:
        bare = row.replace("\\|", "").count("|")
        assert bare == 9, row


def _window_doc(wins_sin: int, kept_sin: bool, losses_sin: int = 0) -> dict:
    """Minimal stage-36 summary: two parameters, five horizons, three arms."""
    params = ["flow_speed_kms", "b_field_mag_avg_nt"]
    tasks, vtab, vsin = {}, {}, {}
    for p in params:
        for h in (1, 3, 6, 12, 24):
            task = f"{p}_{h}h"
            tasks[task] = {
                "param": p, "horizon_h": h, "n_test": 100,
                "mae_tabular": 10.0, "mae_single": 10.1, "mae_stack": 10.0,
                "r2_tabular": 0.9, "r2_single": 0.9, "r2_stack": 0.9,
                "stack_vs_tabular": {"delta_mae": 0.0, "ci95": [0.0, 0.0],
                                     "significant": False, "favours": "neither"},
                "stack_vs_single": {"delta_mae": -0.1, "ci95": [-0.2, -0.1],
                                    "significant": True, "favours": "stack"},
                "epochs": {"tabular": 10.0, "single": 10.0, "stack": 10.0},
            }
            vtab[task] = {"param": p, "horizon_h": h, "mae_tabular": 10.0,
                          "delta_mae": 0.0, "ci95": [0.0, 0.0],
                          "significant": False, "favours": "neither"}
            vsin[task] = {"param": p, "horizon_h": h, "mae_tabular": 10.1,
                          "delta_mae": -0.1, "ci95": [-0.2, -0.1],
                          "significant": True, "favours": "stack"}

    def verdicts(wins: int, losses: int, kept: bool) -> dict:
        out = {}
        for i, p in enumerate(params):
            w = wins if (i == 0 or kept) else 0
            losses_here = losses if i == 0 else 0
            out[p] = {"significant_wins": w, "significant_losses": losses_here,
                      "verdict": "no_significant_gain",
                      "material_wins": w, "material_losses": losses_here,
                      "verdict_material": ("keep_image_input" if kept and w >= 2
                                           else "reject_image_input" if losses_here >= 2
                                           else "no_material_effect")}
        return out

    return {
        "stage": 36, "decision": "DEC-050",
        "design": {"k": 3, "seeds": [42, 43], "max_epochs": 30, "patience": 5,
                   "batch": 512, "lr": 1e-3, "floor_pct": 0.5, "conv_params": 1,
                   "arms": ["tabular", "single", "stack"], "row_rule": "x"},
        "window": {"k": 3, "median_step_hours": 6.0, "median_span_hours": 12.0,
                   "p95_span_hours": 18.0, "max_span_hours": 36.0,
                   "share_wider_than_nominal": 0.03, "n_clamped": 2, "n_rows": 10},
        "caches": {"daily": {"frames": 1, "first": "2020-01-01", "last": "2020-01-02"},
                   "six_hourly": {"frames": 4, "first": "2020-01-01T00:00",
                                  "last": "2020-01-02T18:00"}},
        "rows": {"kept": {"train": 10, "val": 10, "test": 10},
                 "dropped": {"train": 0, "val": 0, "test": 0}},
        "reproduction": {"available": True, "source": "x.csv", "arm": "a",
                         "n_matched": 4, "max_abs_delta_mae": 0.0,
                         "median_abs_delta_mae": 0.0},
        "tasks": tasks,
        "stack_vs_tabular": {
            "verdicts": verdicts(0, 0, False),
            "materiality": {"floor_pct": 0.5, "n_wins": 0, "n_losses": 0,
                            "tasks_wins": [], "tasks_losses": [],
                            "max_win_pct": 0.0, "max_loss_pct": 0.0}},
        "stack_vs_single": {
            "verdicts": verdicts(wins_sin, losses_sin, kept_sin),
            "materiality": {"floor_pct": 0.5, "n_wins": wins_sin,
                            "n_losses": losses_sin, "tasks_wins": [],
                            "tasks_losses": [],
                            "max_win_pct": -1.0,
                            "max_loss_pct": 1.0 if losses_sin else 0.0}},
        "compute": {"device": "cpu", "fits": 120, "total_train_seconds": 60.0,
                    "median_epochs": {"tabular": 10.0, "single": 10.0,
                                      "stack": 10.0}},
    }


def test_window_report_says_nothing_stronger_than_the_counts(tmp_path):
    """DEC-050/051: the verdict sentence is chosen from the measured counts."""
    m = _script_module("36_aia_window.py")

    flat = tmp_path / "flat.md"
    m._write_report(_window_doc(wins_sin=0, kept_sin=False), flat)
    text = flat.read_text(encoding="utf-8")
    assert "both readings are flat" in text
    assert "does not hold" in text

    scattered = tmp_path / "scattered.md"
    m._write_report(_window_doc(wins_sin=2, kept_sin=False), scattered)
    text = scattered.read_text(encoding="utf-8")
    assert "removes part of the damage without repairing it" in text
    assert "carries the image input part of the way" not in text

    kept = tmp_path / "kept.md"
    m._write_report(_window_doc(wins_sin=3, kept_sin=True), kept)
    assert "carries the image input part of the way" in kept.read_text(encoding="utf-8")


def test_window_report_says_tabular_only_when_that_is_the_measurement(tmp_path):
    """With material losses but no wins the report must not call the window helpful."""
    m = _script_module("36_aia_window.py")
    out = tmp_path / "loss.md"
    m._write_report(_window_doc(wins_sin=0, kept_sin=False, losses_sin=2), out)
    text = out.read_text(encoding="utf-8")
    assert "both readings are negative" in text
    assert "carries the image input" not in text


def test_window_report_escapes_the_pipe_in_the_b_field_label(tmp_path):
    m = _script_module("36_aia_window.py")
    out = tmp_path / "r.md"
    m._write_report(_window_doc(wins_sin=2, kept_sin=False), out)
    rows = [ln for ln in out.read_text(encoding="utf-8").splitlines()
            if ln.startswith("| ") and not ln.startswith("|---")]
    assert rows, "no table rows written"
    for row in rows:
        bare = row.replace("\\|", "").count("|")
        assert bare == 9, row


def test_window_single_arm_reproduces_stage_35_six_hourly_arm():
    """`single` must be stage 35's `six_hourly` arm, or `stack - single` is not a
    window comparison (DEC-050).

    A first build of this stage standardised the frames over the window's frame
    set instead of the single-frame arm's own set, and the two arms then
    disagreed by up to 6.5 % of MAE (Vsw +24 h). The agreement is measured in
    the stage's own cross-check, so this test fails on a regression rather than
    letting the report quote a stale number.
    """
    path = ROOT / "results" / "exp_23_aia_window" / "aia_window.json"
    if not path.exists():
        pytest.skip(f"missing artefact {path.relative_to(ROOT)}")
    repro = json.loads(path.read_text(encoding="utf-8"))["reproduction"]
    assert repro["available"], "stage 35's arm was not available to compare against"
    assert repro["arm"] == "stage-35 six_hourly"
    assert repro["n_matched"] == 40          # 20 tasks x 2 seeds
    assert repro["max_abs_delta_mae"] < 1e-9, (
        f"single arm drifted from stage 35 by {repro['max_abs_delta_mae']:.3g} of MAE"
    )


def _res_doc(wins_res: int, kept_res: bool, losses_res: int = 0,
             wins_tab: int = 0, losses_tab: int = 0) -> dict:
    """Minimal stage-37 summary: two parameters, five horizons, three arms."""
    params = ["flow_speed_kms", "b_field_mag_avg_nt"]
    tasks, vtab, vres = {}, {}, {}
    for p in params:
        for h in (1, 3, 6, 12, 24):
            task = f"{p}_{h}h"
            tasks[task] = {
                "param": p, "horizon_h": h, "n_test": 100,
                "mae_tabular": 10.0, "mae_res64": 10.1, "mae_res128": 10.0,
                "r2_tabular": 0.9, "r2_res64": 0.9, "r2_res128": 0.9,
                "res128_vs_tabular": {"delta_mae": 0.0, "ci95": [0.0, 0.0],
                                      "significant": False, "favours": "neither"},
                "res128_vs_res64": {"delta_mae": -0.1, "ci95": [-0.2, -0.1],
                                    "significant": True, "favours": "res128"},
                "epochs": {"tabular": 10.0, "res64": 10.0, "res128": 10.0},
            }
            vtab[task] = {"param": p, "horizon_h": h, "mae_tabular": 10.0,
                          "delta_mae": 0.0, "ci95": [0.0, 0.0],
                          "significant": False, "favours": "neither"}
            vres[task] = {"param": p, "horizon_h": h, "mae_tabular": 10.1,
                          "delta_mae": -0.1, "ci95": [-0.2, -0.1],
                          "significant": True, "favours": "res128"}

    def verdicts(wins: int, losses: int, kept: bool) -> dict:
        """Per-parameter material counts that follow `aia_image._rule` exactly.

        `wins` is spread one per parameter - the real rule needs two wins on the
        *same* parameter to keep anything, so piling them onto one parameter and
        then switching the verdict off by hand would describe a state that cannot
        occur. `kept` puts two of them on the first parameter, which is how a keep
        actually arises. Losses sit on the first parameter, so two of them are a
        rejection. The materiality totals below stay the sum of these counts, the
        way `classify` computes them.
        """
        w_counts = [0] * len(params)
        left, j = wins, (1 if kept else 0)
        if kept and left:
            w_counts[0] = min(left, 2)
            left -= w_counts[0]
        while left > 0:
            w_counts[j % len(params)] += 1
            left -= 1
            j += 1
        l_counts = [0] * len(params)
        if losses:
            l_counts[0] = losses

        out = {}
        for i, p in enumerate(params):
            wins_here, losses_here = w_counts[i], l_counts[i]
            if wins_here >= 2 and losses_here >= 2:
                rule = "mixed"
            elif wins_here >= 2:
                rule = "keep_image_input"
            elif losses_here >= 2:
                rule = "reject_image_input"
            else:
                rule = "no_material_effect"
            out[p] = {"significant_wins": wins_here,
                      "significant_losses": losses_here,
                      "verdict": "no_significant_gain",
                      "material_wins": wins_here,
                      "material_losses": losses_here,
                      "verdict_material": rule}
        return out

    model = {"branch_params": 38288, "total_params": 63121, "first_filters": 16,
             "first_kernel": 5}
    return {
        "stage": 37, "decision": "DEC-052",
        "design": {"question": "x", "arms": {"tabular": "a"}, "row_rule": "x",
                   "target": "x", "seeds": [42, 43], "max_epochs": 30,
                   "patience": 5, "batch": 512, "lr": 1e-3, "floor_pct": 0.5,
                   "res64": {**model, "first_stride": 2},
                   "res128": {**model, "first_stride": 4},
                   "arms_list": ["tabular", "res64", "res128"],
                   "alignment": "x", "comparisons": {}, "significance": "x"},
        "cache_parity": {"identical_timestamps": True, "n_only_in_64": 0,
                         "n_only_in_128": 0},
        "caches": {"res64": {"frames": 22540, "first": "2010-10-10T00:00",
                             "last": "2026-01-01T18:00", "pixels": 64},
                   "res128": {"frames": 22540, "first": "2010-10-10T00:00",
                              "last": "2026-01-01T18:00", "pixels": 128}},
        "rows": {"kept": {"train": 10, "val": 10, "test": 10},
                 "dropped": {"train": 0, "val": 0, "test": 0}},
        "reproduction": {"available": True, "source": "x.csv", "arm": "a",
                         "n_matched": 4, "max_abs_delta_mae": 0.0,
                         "median_abs_delta_mae": 0.0},
        "tasks": tasks,
        "res128_vs_tabular": {
            "per_param": verdicts(wins_tab, losses_tab, False),
            "materiality": {"floor_pct": 0.5, "n_wins": wins_tab,
                            "n_losses": losses_tab, "tasks_wins": [],
                            "tasks_losses": [], "max_win_pct": 0.0,
                            "max_loss_pct": 1.0 if losses_tab else 0.0}},
        "res128_vs_res64": {
            "per_param": verdicts(wins_res, losses_res, kept_res),
            "materiality": {"floor_pct": 0.5, "n_wins": wins_res,
                            "n_losses": losses_res, "tasks_wins": [],
                            "tasks_losses": [], "max_win_pct": -1.0,
                            "max_loss_pct": 1.0 if losses_res else 0.0}},
        "compute": {"device": "cpu", "fits": 120, "total_train_seconds": 60.0,
                    "median_epochs": {"tabular": 10.0, "res64": 10.0,
                                      "res128": 10.0}},
    }


def test_resolution_report_says_nothing_stronger_than_the_counts(tmp_path):
    """DEC-052: the verdict sentence is chosen from the measured counts."""
    m = _script_module("37_aia_resolution.py")

    flat = tmp_path / "flat.md"
    m._write_report(_res_doc(wins_res=0, kept_res=False), flat)
    text = flat.read_text(encoding="utf-8")
    assert "both readings are flat" in text
    assert "does not hold" in text

    neg = tmp_path / "neg.md"
    m._write_report(_res_doc(wins_res=0, kept_res=False, losses_res=2), neg)
    text = neg.read_text(encoding="utf-8")
    assert "both readings are negative" in text
    assert "carry the image input" not in text

    partial = tmp_path / "partial.md"
    m._write_report(_res_doc(wins_res=2, kept_res=False), partial)
    text = partial.read_text(encoding="utf-8")
    assert "removes part of the damage without repairing it" in text
    assert "carry the image input part of the way" not in text

    kept = tmp_path / "kept.md"
    m._write_report(_res_doc(wins_res=3, kept_res=True), kept)
    assert "carry the image input part of the way" in kept.read_text(encoding="utf-8")


def test_resolution_report_distinguishes_a_tabular_only_reading(tmp_path):
    """Material against tabular but not against 64 px must be said as exactly that.

    The fourth branch is the easy one to get wrong: the counts look positive
    (there are wins), so a report written from the shape of the data would call
    the higher resolution helpful. The measurement says the gain comes from
    imagery being present at all, and the text has to say that instead.
    """
    m = _script_module("37_aia_resolution.py")
    out = tmp_path / "tab_only.md"
    # one material win on one parameter: n_wins > 0, but no parameter reaches the
    # two-win threshold, which is the state the branch exists to describe
    m._write_report(_res_doc(wins_res=0, kept_res=False, wins_tab=1), out)
    text = out.read_text(encoding="utf-8")
    assert "material only against the tabular baseline" in text
    assert "is not what was missing" in text
    assert "carry the image input" not in text
    assert "does not hold" not in text      # it is not a flat or negative reading


def test_resolution_report_escapes_the_pipe_in_the_b_field_label(tmp_path):
    """A label of `|B|` must not split the 11-column results table."""
    m = _script_module("37_aia_resolution.py")
    out = tmp_path / "r.md"
    m._write_report(_res_doc(wins_res=2, kept_res=False), out)
    rows = [ln for ln in out.read_text(encoding="utf-8").splitlines()
            if ln.startswith("| ") and not ln.startswith("|---")]
    assert rows, "no table rows written"
    for row in rows:
        bare = row.replace("\\|", "").count("|")
        assert bare == 12, row


def test_resolution_arm_reproduces_stage_35_six_hourly_arm():
    """`res64` must be stage 35's `six_hourly` arm, or `res128 - res64` is not a
    resolution comparison (DEC-052).

    The row rule deliberately includes the daily cache so that the kept rows are
    exactly the ones stage 35 kept; if a frame read failed at one resolution, or
    the rule drifted, this cross-check is where it shows up.
    """
    path = ROOT / "results" / "exp_24_aia_resolution" / "aia_resolution.json"
    if not path.exists():
        pytest.skip(f"missing artefact {path.relative_to(ROOT)}")
    repro = json.loads(path.read_text(encoding="utf-8"))["reproduction"]
    assert repro["available"], "stage 35's arm was not available to compare against"
    assert repro["arm"] == "stage-35 six_hourly"
    assert repro["n_matched"] == 40          # 20 tasks x 2 seeds
    assert repro["max_abs_delta_mae"] < 1e-9, (
        f"res64 arm drifted from stage 35 by {repro['max_abs_delta_mae']:.3g} of MAE"
    )


def test_resolution_ablation_holds_capacity_rows_and_frame_set():
    """The three claims DEC-052 rests on, read off the artefact rather than prose.

    Equal parameter counts (or the ablation is a capacity comparison), identical
    timestamps between the two caches (or the arms see different corpora), and
    the same row set as stage 36 (or the arms are not fitted on the same rows).
    """
    res_path = ROOT / "results" / "exp_24_aia_resolution" / "aia_resolution.json"
    if not res_path.exists():
        pytest.skip(f"missing artefact {res_path.relative_to(ROOT)}")
    d = json.loads(res_path.read_text(encoding="utf-8"))

    m64, m128 = d["design"]["res64"], d["design"]["res128"]
    assert m64["total_params"] == m128["total_params"]
    assert m64["branch_params"] == m128["branch_params"]
    assert (m64["first_stride"], m128["first_stride"]) == (2, 4)
    assert (m64["first_filters"], m64["first_kernel"]) == \
           (m128["first_filters"], m128["first_kernel"])

    assert d["cache_parity"]["identical_timestamps"] is True
    assert d["cache_parity"]["n_only_in_64"] == 0
    assert d["cache_parity"]["n_only_in_128"] == 0

    win_path = ROOT / "results" / "exp_23_aia_window" / "aia_window.json"
    if win_path.exists():
        win = json.loads(win_path.read_text(encoding="utf-8"))
        assert d["rows"]["kept"] == win["rows"]["kept"], (
            "the row set moved relative to stage 36, so the two stages are not "
            "comparable"
        )


def _assoc_doc(wins_now: int, kept: bool, losses_now: int = 0,
               wins_tab: int = 0, losses_tab: int = 0,
               kept_tab: bool = False) -> dict:
    """Minimal stage-38 summary: two parameters, five horizons, three arms."""
    params = ["flow_speed_kms", "b_field_mag_avg_nt"]
    tasks, vtab, vnow = {}, {}, {}
    for p in params:
        for h in (1, 3, 6, 12, 24):
            task = f"{p}_{h}h"
            tasks[task] = {
                "param": p, "horizon_h": h, "n_test": 100,
                "mae_tabular": 10.0, "mae_align_now": 10.1, "mae_align_fc": 10.0,
                "r2_tabular": 0.9, "r2_align_now": 0.9, "r2_align_fc": 0.9,
                "align_fc_vs_tabular": {"delta_mae": 0.0, "ci95": [0.0, 0.0],
                                        "significant": False, "favours": "neither"},
                "align_fc_vs_align_now": {"delta_mae": -0.1,
                                          "ci95": [-0.2, -0.1],
                                          "significant": True,
                                          "favours": "align_fc"},
                "epochs": {"tabular": 10.0, "align_now": 10.0, "align_fc": 10.0},
            }
            vtab[task] = {"param": p, "horizon_h": h, "mae_tabular": 10.0,
                          "delta_mae": 0.0, "ci95": [0.0, 0.0],
                          "significant": False, "favours": "neither"}
            vnow[task] = {"param": p, "horizon_h": h, "mae_tabular": 10.1,
                          "delta_mae": -0.1, "ci95": [-0.2, -0.1],
                          "significant": True, "favours": "align_fc"}

    def verdicts(wins: int, losses: int, keep: bool) -> dict:
        """Per-parameter material counts that follow `aia_image._rule` exactly.

        `wins` is spread one per parameter - the real rule needs two wins on the
        *same* parameter to keep anything, so piling them onto one parameter and
        then switching the verdict off by hand would describe a state that
        cannot occur. `keep` puts two of them on the first parameter, which is
        how a keep actually arises. Losses sit on the first parameter, so two of
        them are a rejection. The materiality totals below stay the sum of these
        counts, the way `classify` computes them.
        """
        w_counts = [0] * len(params)
        left, j = wins, (1 if keep else 0)
        if keep and left:
            w_counts[0] = min(left, 2)
            left -= w_counts[0]
        while left > 0:
            w_counts[j % len(params)] += 1
            left -= 1
            j += 1
        l_counts = [0] * len(params)
        if losses:
            l_counts[0] = losses

        out = {}
        for i, p in enumerate(params):
            wins_here, losses_here = w_counts[i], l_counts[i]
            if wins_here >= 2 and losses_here >= 2:
                rule = "mixed"
            elif wins_here >= 2:
                rule = "keep_image_input"
            elif losses_here >= 2:
                rule = "reject_image_input"
            else:
                rule = "no_material_effect"
            out[p] = {"significant_wins": wins_here,
                      "significant_losses": losses_here,
                      "verdict": "no_significant_gain",
                      "material_wins": wins_here,
                      "material_losses": losses_here,
                      "verdict_material": rule}
        return out

    model = {"branch_params": 38288, "total_params": 63121, "first_filters": 16,
             "first_kernel": 5, "first_stride": 2}
    return {
        "stage": 38, "decision": "DEC-054",
        "design": {"question": "x", "arms": {"tabular": "a"}, "row_rule": "x",
                   "target": "x", "seeds": [42, 43], "max_epochs": 30,
                   "patience": 5, "batch": 512, "lr": 1e-3, "floor_pct": 0.5,
                   "align_now": dict(model), "align_fc": dict(model),
                   "arms_list": ["tabular", "align_now", "align_fc"],
                   "alignment_now": "x", "alignment_fc": "x",
                   "standardisation": "x", "comparisons": {},
                   "significance": "x"},
        "alignment": {
            "horizons_h": [1, 3, 6, 12, 24],
            "min_tau_h": 38.1, "max_horizon_h": 24,
            "causal_all_horizons": True,
            "rows_moved_pct": {"1": 0.167, "3": 0.492, "6": 0.979,
                               "12": 0.990, "24": 0.995},
            "median_offset_frames": {"1": 0.0, "3": 1.0, "6": 2.0,
                                     "12": 4.0, "24": 4.0},
            "median_offset_hours": {"1": 0.0, "3": 6.0, "6": 12.0,
                                    "12": 24.0, "24": 24.0},
            "fallbacks": {"1": 0, "3": 0, "6": 0, "12": 7, "24": 18},
            "fallbacks_total": 25, "index_values": 685440,
            "fallback_pct": 0.0036,
        },
        "caches": {"daily": {"frames": 5625, "first": "x", "last": "y",
                             "pixels": 64},
                   "six_hourly": {"frames": 22540, "first": "x", "last": "y",
                                  "pixels": 64, "shape": [22540, 2, 64, 64]}},
        "rows": {"kept": {"train": 57969, "val": 26280, "test": 52839},
                 "dropped": {"train": 3399, "val": 0, "test": 9}},
        "reproduction": {"available": True, "source": "x.csv", "arm": "a",
                         "n_matched": 4, "max_abs_delta_mae": 0.0,
                         "median_abs_delta_mae": 0.0},
        "tasks": tasks,
        "align_fc_vs_tabular": {
            "per_param": verdicts(wins_tab, losses_tab, kept_tab),
            "materiality": {"floor_pct": 0.5, "n_wins": wins_tab,
                            "n_losses": losses_tab, "tasks_wins": [],
                            "tasks_losses": [], "max_win_pct": 0.0,
                            "max_loss_pct": 1.0 if losses_tab else 0.0}},
        "align_fc_vs_align_now": {
            "per_param": verdicts(wins_now, losses_now, kept),
            "materiality": {"floor_pct": 0.5, "n_wins": wins_now,
                            "n_losses": losses_now, "tasks_wins": [],
                            "tasks_losses": [], "max_win_pct": -1.0,
                            "max_loss_pct": 1.0 if losses_now else 0.0}},
        "compute": {"device": "cpu", "fits": 120, "total_train_seconds": 60.0,
                    "median_epochs": {"tabular": 10.0, "align_now": 10.0,
                                      "align_fc": 10.0}},
    }


def test_association_report_says_nothing_stronger_than_the_counts(tmp_path):
    """DEC-054: the verdict sentence is chosen from the measured counts."""
    m = _script_module("38_aia_association.py")

    flat = tmp_path / "flat.md"
    m._write_report(_assoc_doc(wins_now=0, kept=False), flat)
    text = flat.read_text(encoding="utf-8")
    assert "both readings are flat" in text
    assert "does not hold" in text

    neg = tmp_path / "neg.md"
    m._write_report(_assoc_doc(wins_now=0, kept=False, losses_now=2), neg)
    text = neg.read_text(encoding="utf-8")
    assert "both readings are negative" in text
    assert "carries the image input" not in text

    partial = tmp_path / "partial.md"
    m._write_report(_assoc_doc(wins_now=2, kept=False), partial)
    text = partial.read_text(encoding="utf-8")
    assert "removes part of the damage without repairing it" in text
    assert "carries the image input part of the way" not in text

    # Kept against the current alignment only - the state stage 38 actually
    # measured. Imagery still loses to tabular, so the report must not claim
    # the image input was carried anywhere: what improved is one image arm
    # relative to the other.
    kept = tmp_path / "kept.md"
    m._write_report(_assoc_doc(wins_now=2, kept=True), kept)
    text = kept.read_text(encoding="utf-8")
    assert "helps the image arm without rescuing it" in text
    assert "still rejected" in text
    assert "carries the image input part of the way" not in text
    assert "can be made to work" not in text

    # Kept against tabular as well: only then is the positive claim supported.
    both = tmp_path / "both.md"
    m._write_report(_assoc_doc(wins_now=2, kept=True, wins_tab=2,
                               kept_tab=True), both)
    text = both.read_text(encoding="utf-8")
    assert "carries the image input part of the way" in text
    assert "can be made to work" in text


def test_association_report_distinguishes_a_tabular_only_reading(tmp_path):
    """Material against tabular but not against the current arm = say exactly that.

    The fourth branch is the easy one to get wrong: the counts look positive
    (there are wins), so a report written from the shape of the data would call
    the corrected centring helpful. The measurement says the gain comes from
    imagery being present at all, and the text has to say that instead.
    """
    m = _script_module("38_aia_association.py")
    out = tmp_path / "tab_only.md"
    # one material win on one parameter: n_wins > 0, but no parameter reaches
    # the two-win threshold, which is the state the branch exists to describe
    m._write_report(_assoc_doc(wins_now=0, kept=False, wins_tab=1), out)
    text = out.read_text(encoding="utf-8")
    assert "material only against the tabular baseline" in text
    assert "is not what was missing" in text
    assert "carries the image input" not in text
    assert "does not hold" not in text      # it is not a flat or negative reading


def test_association_report_escapes_the_pipe_in_the_b_field_label(tmp_path):
    """A label of `|B|` must not split either markdown table.

    Stage 38 has two tables (the horizon table and the results table), so the
    check is that every table is internally consistent rather than that one
    fixed column count holds everywhere - a ragged table is the defect either
    way.
    """
    m = _script_module("38_aia_association.py")
    out = tmp_path / "r.md"
    m._write_report(_assoc_doc(wins_now=2, kept=True), out)
    text = out.read_text(encoding="utf-8")
    assert "\\|B\\|" in text, "the |B| label was not escaped"

    tables, cur = [], []
    for ln in text.splitlines():
        if ln.startswith("|"):
            cur.append(ln)
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    assert len(tables) >= 2, f"expected two tables, got {len(tables)}"
    for tbl in tables:
        counts = {row.replace("\\|", "").count("|") for row in tbl}
        assert len(counts) == 1, f"ragged table with pipe counts {counts}"
    # the 11-column results table must survive with all 12 of its separators
    assert any(next(iter({r.replace("\\|", "").count("|") for r in t})) == 12
               for t in tables), "the results table lost a column"


def test_align_now_arm_reproduces_stage_35_six_hourly_arm():
    """`align_now` must be stage 35's `six_hourly` arm, or `align_fc - align_now`
    is not an association comparison (DEC-054).

    The row rule deliberately keeps the daily cache in play so that the kept
    rows are exactly the ones stage 35 kept; the standardisation is taken from
    `align_now`'s own training frames for the same reason. If either drifted,
    this cross-check is where it shows up.
    """
    path = ROOT / "results" / "exp_25_aia_association" / "aia_association.json"
    if not path.exists():
        pytest.skip(f"missing artefact {path.relative_to(ROOT)}")
    repro = json.loads(path.read_text(encoding="utf-8"))["reproduction"]
    assert repro["available"], "stage 35's arm was not available to compare against"
    assert repro["arm"] == "stage-35 six_hourly"
    assert repro["n_matched"] == 40          # 20 tasks x 2 seeds
    assert repro["max_abs_delta_mae"] < 1e-9, (
        f"align_now arm drifted from stage 35 by "
        f"{repro['max_abs_delta_mae']:.3g} of MAE"
    )


def test_association_ablation_holds_capacity_rows_and_causality():
    """The four claims DEC-054 rests on, read off the artefact rather than prose.

    Equal parameter counts (or the ablation is a capacity comparison), causality
    of the corrected instant (or the arm reads the future), the same row set as
    stages 35-37 (or the arms are not fitted on the same population), and a
    correction that actually moves frames (or `align_fc` is a no-op and the
    stage measured nothing).
    """
    path = ROOT / "results" / "exp_25_aia_association" / "aia_association.json"
    if not path.exists():
        pytest.skip(f"missing artefact {path.relative_to(ROOT)}")
    d = json.loads(path.read_text(encoding="utf-8"))

    m_now, m_fc = d["design"]["align_now"], d["design"]["align_fc"]
    assert m_now["total_params"] == m_fc["total_params"]
    assert m_now["branch_params"] == m_fc["branch_params"]
    assert (m_now["first_stride"], m_fc["first_stride"]) == (2, 2)
    assert (m_now["first_filters"], m_now["first_kernel"]) == \
           (m_fc["first_filters"], m_fc["first_kernel"])

    al = d["alignment"]
    assert al["causal_all_horizons"] is True
    assert al["min_tau_h"] > al["max_horizon_h"], (
        "t + h - tau would read a future frame"
    )
    # the correction must change which frame is read, or the stage is a no-op
    assert al["rows_moved_pct"]["24"] > 0.9
    assert al["index_values"] == sum(d["rows"]["kept"].values()) * len(
        al["horizons_h"])
    # fallbacks are counted, not silently absorbed; they must stay negligible
    assert al["fallbacks_total"] <= 100
    assert al["fallback_pct"] < 0.01

    prev_path = ROOT / "results" / "exp_24_aia_resolution" / "aia_resolution.json"
    if prev_path.exists():
        prev = json.loads(prev_path.read_text(encoding="utf-8"))
        assert d["rows"]["kept"] == prev["rows"]["kept"], (
            "the row set moved relative to stage 37, so the two stages are not "
            "comparable"
        )


# --------------------------------------------------------------------------
# stage 39 - launch-time association (DEC-056)
# --------------------------------------------------------------------------
def _launch_doc(wins_fc: int, kept_fc: bool, losses_fc: int = 0,
                wins_tab: int = 0, losses_tab: int = 0,
                kept_tab: bool = False) -> dict:
    """Minimal stage-39 summary: two parameters, five horizons, three arms."""
    params = ["flow_speed_kms", "b_field_mag_avg_nt"]
    tasks, vtab, vfc = {}, {}, {}
    for p in params:
        for h in (1, 3, 6, 12, 24):
            task = f"{p}_{h}h"
            tasks[task] = {
                "param": p, "horizon_h": h, "n_test": 100,
                "mae_tabular": 10.0, "mae_align_fc": 10.1,
                "mae_align_launch": 10.0,
                "r2_tabular": 0.9, "r2_align_fc": 0.9, "r2_align_launch": 0.9,
                "align_launch_vs_tabular": {"delta_mae": 0.0, "ci95": [0.0, 0.0],
                                            "significant": False,
                                            "favours": "neither"},
                "align_launch_vs_align_fc": {"delta_mae": -0.1,
                                             "ci95": [-0.2, -0.1],
                                             "significant": True,
                                             "favours": "align_launch"},
                "epochs": {"tabular": 10.0, "align_fc": 10.0,
                           "align_launch": 10.0},
                "covered_subset": {"n_test_covered": 8,
                                   "mae_align_fc": 10.1,
                                   "mae_align_launch": 9.9,
                                   "delta_mae": -0.2,
                                   "r2_align_fc": 0.9, "r2_align_launch": 0.91},
            }
            vtab[task] = {"param": p, "horizon_h": h, "mae_tabular": 10.0,
                          "delta_mae": 0.0, "ci95": [0.0, 0.0],
                          "significant": False, "favours": "neither"}
            vfc[task] = {"param": p, "horizon_h": h, "mae_tabular": 10.1,
                         "delta_mae": -0.1, "ci95": [-0.2, -0.1],
                         "significant": True, "favours": "align_launch"}

    def verdicts(wins: int, losses: int, keep: bool) -> dict:
        """Per-parameter material counts that follow `aia_image._rule` exactly.

        Same construction as stage 38's fixture: `wins` is spread one per
        parameter unless `keep` puts two on the first, because two wins on the
        *same* parameter is what the rule actually requires.
        """
        w_counts = [0] * len(params)
        left, j = wins, (1 if keep else 0)
        if keep and left:
            w_counts[0] = min(left, 2)
            left -= w_counts[0]
        while left > 0:
            w_counts[j % len(params)] += 1
            left -= 1
            j += 1
        l_counts = [0] * len(params)
        if losses:
            l_counts[0] = losses

        out = {}
        for i, p in enumerate(params):
            w_here, l_here = w_counts[i], l_counts[i]
            if w_here >= 2 and l_here >= 2:
                rule = "mixed"
            elif w_here >= 2:
                rule = "keep_image_input"
            elif l_here >= 2:
                rule = "reject_image_input"
            else:
                rule = "no_material_effect"
            out[p] = {"significant_wins": w_here,
                      "significant_losses": l_here,
                      "verdict": "no_significant_gain",
                      "material_wins": w_here, "material_losses": l_here,
                      "verdict_material": rule}
        return out

    model = {"branch_params": 38288, "total_params": 63121, "first_filters": 16,
             "first_kernel": 5, "first_stride": 2}
    per_horizon = {}
    for h in (1, 3, 6, 12, 24):
        per_horizon[str(h)] = {
            "coverage": 11034, "coverage_pct": 8.0, "ambiguous": 4226,
            "ambiguous_pct": 38.3, "shift_p10_h": -14.0,
            "shift_median_h": 18.1, "shift_p90_h": 48.0,
            "frame_differs_pct": 92.7, "rows_moved_pct": 0.074,
            "fallbacks": 5, "fallbacks_fc": 0, "no_association": 126054,
        }
    return {
        "stage": 39, "decision": "DEC-056",
        "design": {"question": "x", "arms": {"tabular": "a"}, "row_rule": "x",
                   "target": "x", "seeds": [42, 43], "max_epochs": 30,
                   "patience": 5, "batch": 512, "lr": 1e-3, "floor_pct": 0.5,
                   "align_fc": dict(model), "align_launch": dict(model),
                   "arms_list": ["tabular", "align_fc", "align_launch"],
                   "alignment_fc": "x", "alignment_launch": "x",
                   "association_rules": "x", "standardisation": "x",
                   "comparisons": {}, "significance": "x"},
        "catalogue": {
            "source": "data/raw/donki/CME", "selector": "isEarthGB",
            "n_arrivals": 768,
            "audit": {"earth_flagged": 786, "parent_launch_missing": 0,
                      "arrival_missing": 0, "completion_missing": 0,
                      "arrival_not_after_launch": 1, "exact_duplicates": 17,
                      "distinct_runs": 768, "reconciles": True},
            "arrival_first": "2010-01-04T06:00:00+00:00",
            "arrival_last": "2026-01-04T12:00:00+00:00",
            "transit_h": {"p5": 57.8, "median": 80.6, "p95": 113.0},
            "prediction_lead_h": {"p5": 12.0, "median": 65.9, "p95": 120.0},
            "prediction_available_before_arrival_pct": 99.1,
            "run_hours_after_launch_median": 13.7,
            "window_h": 12.0,
        },
        "association": {
            "horizons_h": [1, 3, 6, 12, 24],
            "causal_all_horizons": True, "max_inst_offset_h": -9.8,
            "min_tau_h": 38.1, "max_horizon_h": 24,
            "per_horizon": per_horizon,
            "coverage_pct_min": 8.0, "coverage_pct_max": 8.1,
            "ambiguous_pct_max": 38.3, "frame_differs_pct_max": 93.4,
            "shift_median_h_max_abs": 18.1,
            "fallbacks_total": 25, "index_values": 685440,
            "fallback_pct": 0.0036,
        },
        "caches": {"daily": {"frames": 5625, "first": "x", "last": "y",
                             "pixels": 64},
                   "six_hourly": {"frames": 22540, "first": "x", "last": "y",
                                  "pixels": 64, "shape": [22540, 2, 64, 64]}},
        "rows": {"kept": {"train": 57969, "val": 26280, "test": 52839},
                 "dropped": {"train": 3399, "val": 0, "test": 9}},
        "reproduction": {"available": True, "source": "x.csv",
                         "index_max_rows_differing": 0, "n_matched": 80,
                         "max_abs_delta_mae": 0.0,
                         "arms": [{"arm": "tabular", "vs": "stage-38 tabular",
                                   "n_matched": 40, "max_abs_delta_mae": 0.0,
                                   "median_abs_delta_mae": 0.0},
                                  {"arm": "align_fc", "vs": "stage-38 align_fc",
                                   "n_matched": 40, "max_abs_delta_mae": 0.0,
                                   "median_abs_delta_mae": 0.0}]},
        "tasks": tasks,
        "align_launch_vs_tabular": {
            "per_param": verdicts(wins_tab, losses_tab, kept_tab),
            "materiality": {"floor_pct": 0.5, "n_wins": wins_tab,
                            "n_losses": losses_tab, "tasks_wins": [],
                            "tasks_losses": [], "max_win_pct": 0.0,
                            "max_loss_pct": 1.0 if losses_tab else 0.0}},
        "align_launch_vs_align_fc": {
            "per_param": verdicts(wins_fc, losses_fc, kept_fc),
            "materiality": {"floor_pct": 0.5, "n_wins": wins_fc,
                            "n_losses": losses_fc, "tasks_wins": [],
                            "tasks_losses": [], "max_win_pct": -1.0,
                            "max_loss_pct": 1.0 if losses_fc else 0.0}},
        "compute": {"device": "cpu", "fits": 120, "total_train_seconds": 60.0,
                    "median_epochs": {"tabular": 10.0, "align_fc": 10.0,
                                      "align_launch": 10.0}},
    }


def test_launch_report_says_nothing_stronger_than_the_counts(tmp_path):
    """DEC-056: the verdict sentence is chosen from the measured counts."""
    m = _script_module("39_aia_launch.py")

    flat = tmp_path / "flat.md"
    m._write_report(_launch_doc(wins_fc=0, kept_fc=False), flat)
    text = flat.read_text(encoding="utf-8")
    assert "both readings are flat" in text
    assert "does not hold" in text

    neg = tmp_path / "neg.md"
    m._write_report(_launch_doc(wins_fc=0, kept_fc=False, losses_fc=2), neg)
    text = neg.read_text(encoding="utf-8")
    assert "both readings are negative" in text
    assert "rescues the image input" not in text

    partial = tmp_path / "partial.md"
    m._write_report(_launch_doc(wins_fc=2, kept_fc=False), partial)
    text = partial.read_text(encoding="utf-8")
    assert "removes part of the damage without repairing it" in text
    assert "rescues the image input" not in text

    # Kept against the point estimate only: imagery still loses to tabular, so
    # the report must not claim the image input was rescued - what improved is
    # one image arm relative to the other.
    kept = tmp_path / "kept.md"
    m._write_report(_launch_doc(wins_fc=2, kept_fc=True), kept)
    text = kept.read_text(encoding="utf-8")
    assert "helps the image arm without rescuing it" in text
    assert "still rejected" in text
    assert "rescues the image input" not in text
    assert "can be made to work" not in text

    # Kept against tabular as well: only then is the positive claim supported.
    both = tmp_path / "both.md"
    m._write_report(_launch_doc(wins_fc=2, kept_fc=True, wins_tab=2,
                                kept_tab=True), both)
    text = both.read_text(encoding="utf-8")
    assert "rescues the image input" in text
    assert "can be made to work" in text


def test_launch_report_calls_a_net_worse_arm_worse(tmp_path):
    """A win count alone does not say which way the arm went.

    The stage-39 result is 1 material win and 2 material losses against the
    anchor: the arm comes out *behind* the point estimate. A sentence written
    from the win count alone would say the launch "removes part of the damage",
    which is a claim of improvement the counts do not support.
    """
    m = _script_module("39_aia_launch.py")
    out = tmp_path / "behind.md"
    m._write_report(_launch_doc(wins_fc=1, losses_fc=2, kept_fc=False), out)
    text = out.read_text(encoding="utf-8")
    assert "comes out behind" in text
    assert "removes part of the damage" not in text
    assert "rescues the image input" not in text
    # the counts themselves must still be on the page
    assert "1 material wins, 2 material losses" in text


def test_launch_report_distinguishes_a_tabular_only_reading(tmp_path):
    """Material against tabular but not against the point estimate = say that.

    The fourth branch is the easy one to get wrong: the counts look positive
    (there are wins), so a report written from the shape of the data would call
    the observed launch helpful. The measurement says the gain comes from
    imagery being present at all, and the text has to say that instead.
    """
    m = _script_module("39_aia_launch.py")
    out = tmp_path / "tab_only.md"
    m._write_report(_launch_doc(wins_fc=0, kept_fc=False, wins_tab=1), out)
    text = out.read_text(encoding="utf-8")
    assert "material only against the tabular baseline" in text
    assert "is not what was missing" in text
    assert "rescues the image input" not in text
    assert "does not hold" not in text      # it is not a flat or negative reading


def test_launch_report_escapes_the_pipe_and_keeps_tables_ragged(tmp_path):
    """A label of `|B|` must not split either markdown table."""
    m = _script_module("39_aia_launch.py")
    out = tmp_path / "r.md"
    m._write_report(_launch_doc(wins_fc=2, kept_fc=True), out)
    text = out.read_text(encoding="utf-8")
    assert "\\|B\\|" in text, "the |B| label was not escaped"

    tables, cur = [], []
    for ln in text.splitlines():
        if ln.startswith("|"):
            cur.append(ln)
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    # horizon table, results table, covered-subset table
    assert len(tables) >= 3, f"expected three tables, got {len(tables)}"
    for tbl in tables:
        counts = {row.replace("\\|", "").count("|") for row in tbl}
        assert len(counts) == 1, f"ragged table with pipe counts {counts}"
    # the 11-column results table must survive with all 12 of its separators
    assert any(next(iter({r.replace("\\|", "").count("|") for r in t})) == 12
               for t in tables), "the results table lost a column"


def test_launch_report_renders_the_covered_subset_as_description(tmp_path):
    """The covered-subset table is a declared mechanism reading, not a verdict.

    It must appear (so the effect on the rows the catalogue covers is visible)
    and it must be labelled as non-decisive, so a reader cannot mistake it for
    the pre-registered all-rows verdict.
    """
    m = _script_module("39_aia_launch.py")
    out = tmp_path / "cov.md"
    m._write_report(_launch_doc(wins_fc=0, kept_fc=False), out)
    text = out.read_text(encoding="utf-8")
    assert "Covered rows only (descriptive, not a verdict)" in text
    assert "does not decide the verdict" in text
    assert "| 8 |" in text, "the covered row count is missing from the table"


def test_launch_association_window_sits_on_the_target_but_rules_at_t():
    """DEC-056: the window is on `t + h`; both knowability rules are at `t`.

    This is the defect a single-instant signature would introduce. A run that
    completes between `t` and `t + h` sits inside the window and would be
    admitted by `done <= t + h`, but at `t` its prediction did not exist, so the
    row must fall back. The window itself must also ignore an arrival near `t`
    when `t + h` is far away, or the association is anchored on the wrong
    instant.
    """
    m = _script_module("39_aia_launch.py")
    t = np.array(["2024-06-01T00:00:00"], dtype="datetime64[ns]")
    tgt = (pd.to_datetime(t) + pd.to_timedelta(24, unit="h")).to_numpy(
        "datetime64[ns]")

    def row(launch, arr, done):
        return {"launch": np.datetime64(launch), "arr": np.datetime64(arr),
                "done": np.datetime64(done)}

    # completes at t+6h: inside the window on t+h, but unknown at t
    late = pd.DataFrame([row("2024-05-29T00:00:00", "2024-06-02T00:00:00",
                             "2024-06-01T06:00:00")])
    launch, known, _ = m.association(t, tgt, late, 12.0)
    assert not known[0], "a run not yet complete at t was admitted"

    # the same run, completed before t: known
    early = pd.DataFrame([row("2024-05-29T00:00:00", "2024-06-02T00:00:00",
                              "2024-05-31T12:00:00")])
    launch, known, _ = m.association(t, tgt, early, 12.0)
    assert known[0], "a run complete at t was rejected"

    # an arrival near t but 24 h from t+h is outside the window on the target
    near_t = pd.DataFrame([row("2024-05-29T00:00:00", "2024-06-01T06:00:00",
                               "2024-05-31T12:00:00")])
    _, known, _ = m.association(t, tgt, near_t, 12.0)
    assert not known[0], "the window sat on t instead of t + h"

    # both rules at t: an eruption not yet observed is unknown even if the
    # prediction exists
    unobserved = pd.DataFrame([row("2024-06-01T06:00:00", "2024-06-02T00:00:00",
                                   "2024-05-31T12:00:00")])
    _, known, _ = m.association(t, tgt, unobserved, 12.0)
    assert not known[0], "startTime <= t was not enforced"


def test_launch_catalogue_audit_reconciles_every_flagged_row():
    """786 Earth-flagged rows must account to the distinct runs actually used.

    A headline count that does not reconcile with the input is an error, not a
    detail: the reader has to be able to walk from the catalogue on disk to the
    frame this stage associates against. Skipped on a clone, where `data/raw/`
    is gitignored - the reconciliation itself lives in the artefact's `audit`,
    which `test_launch_ablation_is_causal_fallback_counted_and_covered` checks
    against a committed file.
    """
    root = ROOT / "data" / "raw" / "donki" / "CME"
    if not root.exists():
        pytest.skip(f"missing {root.relative_to(ROOT)} (data/raw/ is gitignored)")
    m = _script_module("39_aia_launch.py")
    df, audit = m.load_enlil_arrivals(root)
    assert audit["reconciles"] is True, audit
    assert (audit["earth_flagged"]
            == audit["arrival_missing"] + audit["completion_missing"]
            + audit["arrival_not_after_launch"] + audit["exact_duplicates"]
            + audit["distinct_runs"])
    assert audit["earth_flagged"] == 786
    assert audit["distinct_runs"] == len(df) == 768
    assert audit["arrival_not_after_launch"] == 1
    # sorted by arrival, so `merge_asof` gets the ordering it requires
    arr = m._ns(df["arr"])
    assert np.all(np.diff(arr.astype("int64")) >= 0)
    # arrival always follows the launch that produced it
    assert np.all(m._ns(df["arr"]) > m._ns(df["launch"]))
    # ...but `done` has no such guarantee, and the catalogue does not honour
    # one: a handful of runs complete before their own launch or after their
    # own predicted arrival. Neither breaks causality, because the gate is
    # `done <= t` and `launch <= t` at the forecast instant - so the anomalies
    # are counted in the audit and reported, not filtered out behind the
    # reader's back (filtering would change the frame the probe registered).
    assert audit["completion_not_after_launch"] >= 0
    assert audit["completion_after_arrival"] >= 0
    assert (audit["completion_not_after_launch"]
            + audit["completion_after_arrival"]) > 0, (
        "expected the catalogue's known ordering anomalies to be counted"
    )


def test_launch_arms_reproduce_stage_38_and_hold_capacity():
    """`tabular` and `align_fc` must be stage 38's, or the delta is a re-run.

    The row rule, the standardisation and the two shared arms are all copied
    from stage 38 so that `align_launch - align_fc` isolates the catalogue. If
    either anchor drifts, the comparison measures the drift instead.
    """
    path = ROOT / "results" / "exp_26_aia_launch" / "aia_launch.json"
    if not path.exists():
        pytest.skip(f"missing artefact {path.relative_to(ROOT)}")
    d = json.loads(path.read_text(encoding="utf-8"))

    repro = d["reproduction"]
    assert repro["available"], "the stage-38 anchors were not compared"
    assert {a["arm"] for a in repro["arms"]} == {"tabular", "align_fc"}
    for a in repro["arms"]:
        assert a["n_matched"] == 40, f"{a['arm']} did not match 20 tasks x 2 seeds"
        assert a["max_abs_delta_mae"] < 1e-9, (
            f"{a['arm']} drifted from stage 38 by "
            f"{a['max_abs_delta_mae']:.3g} of MAE"
        )
    assert repro["n_matched"] == 80
    assert repro["index_max_rows_differing"] == 0, (
        "align_fc's index disagrees with stage 38's corrected_image_index"
    )

    m_fc, m_lau = d["design"]["align_fc"], d["design"]["align_launch"]
    assert m_fc["total_params"] == m_lau["total_params"]
    assert m_fc["branch_params"] == m_lau["branch_params"]
    assert (m_fc["first_stride"], m_lau["first_stride"]) == (2, 2)
    assert d["design"]["arms_list"] == ["tabular", "align_fc", "align_launch"]


def test_launch_ablation_is_causal_fallback_counted_and_covered():
    """The four claims DEC-056 rests on, read off the artefact rather than prose."""
    path = ROOT / "results" / "exp_26_aia_launch" / "aia_launch.json"
    if not path.exists():
        pytest.skip(f"missing artefact {path.relative_to(ROOT)}")
    d = json.loads(path.read_text(encoding="utf-8"))

    assoc = d["association"]
    # causality: the association must not read an instant after t, and the
    # propagation delay itself must exceed the longest horizon
    assert assoc["causal_all_horizons"] is True
    assert assoc["max_inst_offset_h"] <= 0.0, (
        "a row reads an instant later than the forecast time"
    )
    assert assoc["min_tau_h"] > assoc["max_horizon_h"]

    # fallbacks counted, not absorbed, and negligible
    assert assoc["index_values"] == sum(d["rows"]["kept"].values()) * len(
        assoc["horizons_h"])
    assert assoc["fallbacks_total"] <= 100
    assert assoc["fallback_pct"] < 0.01

    # the catalogue must actually cover some rows, or the stage measured nothing
    assert assoc["coverage_pct_min"] > 0.0
    assert assoc["coverage_pct_max"] >= assoc["coverage_pct_min"]
    assert assoc["frame_differs_pct_max"] > 0.0, (
        "the launch instant never changes which frame is read"
    )

    # the audit has to survive into the artefact, not just the log
    audit = d["catalogue"]["audit"]
    assert audit["reconciles"] is True
    assert d["catalogue"]["n_arrivals"] == audit["distinct_runs"]

    # both comparisons are present and scored under the pre-registered floor
    for key in ("align_launch_vs_tabular", "align_launch_vs_align_fc"):
        mt = d[key]["materiality"]
        assert mt["floor_pct"] == 0.5
        assert len(d[key]["per_param"]) == 4     # one entry per parameter

    # the row set must not have moved relative to stage 38
    prev_path = ROOT / "results" / "exp_25_aia_association" / "aia_association.json"
    if prev_path.exists():
        prev = json.loads(prev_path.read_text(encoding="utf-8"))
        assert d["rows"]["kept"] == prev["rows"]["kept"], (
            "the row set moved relative to stage 38, so the two stages are not "
            "comparable"
        )

    assert d["compute"]["fits"] == 120


# stage 40 - content probe, shuffle control (DEC-058)
def _content_doc(wins_c: int, kept_c: bool, losses_c: int = 0,
                 mixed_c: bool = False, wins_t: int = 0, losses_t: int = 0,
                 kept_t: bool = False) -> dict:
    """Minimal stage-40 summary: two parameters, five horizons, three arms."""
    params = ["flow_speed_kms", "b_field_mag_avg_nt"]
    tasks, vshu, vtab = {}, {}, {}
    for p in params:
        for h in (1, 3, 6, 12, 24):
            task = f"{p}_{h}h"
            tasks[task] = {
                "param": p, "horizon_h": h, "n_test": 100,
                "mae_tabular": 10.0, "mae_align_fc": 10.1,
                "mae_shuffle": 10.2,
                "r2_tabular": 0.9, "r2_align_fc": 0.9, "r2_shuffle": 0.9,
                "align_fc_vs_tabular": {"delta_mae": 0.1, "ci95": [0.0, 0.2],
                                        "significant": True,
                                        "favours": "tabular"},
                "align_fc_vs_shuffle": {"delta_mae": -0.1,
                                        "ci95": [-0.2, -0.1],
                                        "significant": True,
                                        "favours": "align_fc"},
                "epochs": {"tabular": 10.0, "align_fc": 10.0,
                           "shuffle": 10.0},
            }
            vtab[task] = {"param": p, "horizon_h": h, "mae_tabular": 10.0,
                          "delta_mae": 0.1, "ci95": [0.0, 0.2],
                          "significant": True, "favours": "tabular"}
            vshu[task] = {"param": p, "horizon_h": h, "mae_tabular": 10.2,
                          "delta_mae": -0.1, "ci95": [-0.2, -0.1],
                          "significant": True, "favours": "align_fc"}

    def verdicts(wins: int, losses: int, keep: bool, mixed: bool = False
                 ) -> dict:
        """Per-parameter material counts that follow `aia_image._rule` exactly.

        Two wins on the *same* parameter is what the rule actually requires, so
        `keep` concentrates them; `mixed` forces both thresholds on the first
        parameter, which is the branch the report has to name rather than hide.
        """
        w_counts = [0] * len(params)
        left, j = wins, (1 if keep else 0)
        if keep and left:
            w_counts[0] = min(left, 2)
            left -= w_counts[0]
        while left > 0:
            w_counts[j % len(params)] += 1
            left -= 1
            j += 1
        l_counts = [0] * len(params)
        if losses:
            l_counts[1 if keep else 0] = losses

        out = {}
        for i, p in enumerate(params):
            w_here, l_here = w_counts[i], l_counts[i]
            if i == 0 and mixed:
                w_here, l_here = 2, 2
            if w_here >= 2 and l_here >= 2:
                rule = "mixed"
            elif w_here >= 2:
                rule = "keep_image_input"
            elif l_here >= 2:
                rule = "reject_image_input"
            else:
                rule = "no_material_effect"
            out[p] = {"significant_wins": w_here, "significant_losses": l_here,
                      "verdict": "no_significant_gain",
                      "material_wins": w_here, "material_losses": l_here,
                      "verdict_material": rule}
        return out

    model = {"branch_params": 38288, "total_params": 63121, "first_filters": 16,
             "first_kernel": 5, "first_stride": 2}
    split = {"rows": 57969, "fixed_points": 1, "fixed_pct": 0.0017,
             "changed_pct": 99.9983, "unique_frames": 500,
             "unique_frames_after": 500, "multiset_preserved": True}
    per_h = {str(h): {"per_split": {k: dict(split) for k in
                                    ("train", "val", "test")},
                      "rows": 137088, "fixed_points": 3, "changed_pct": 99.9978,
                      "unique_frames_true": 21346,
                      "unique_frames_shuffled": 21346,
                      "multiset_preserved": True}
             for h in (1, 3, 6, 12, 24)}
    return {
        "stage": 40, "decision": "DEC-058",
        "design": {"question": "x",
                   "arms": {"tabular": "a", "align_fc": "b", "shuffle": "c"},
                   "row_rule": "x", "target": "x", "seeds": [42, 43],
                   "max_epochs": 30, "patience": 5, "batch": 512, "lr": 1e-3,
                   "floor_pct": 0.5, "align_fc": dict(model),
                   "shuffle_model": dict(model),
                   "arms_list": ["tabular", "align_fc", "shuffle"],
                   "alignment_fc": "x",
                   "shuffle": {"seed": 40, "scope": "x", "drawn_once": True,
                               "same_for_both_model_seeds": True,
                               "one_position_permutation_for_all_horizons":
                                   True,
                               "multiset_preserved": True,
                               "fixed_points_total": 3,
                               "changed_pct_min": 99.9962,
                               "min_changed_pct_threshold": 99.0},
                   "standardisation": "x", "comparisons": {},
                   "significance": "x"},
        "shuffle": {"seed": 40, "per_horizon": per_h,
                    "fixed_points_total": 3, "changed_pct_min": 99.9962,
                    "multiset_preserved_all": True, "rows_permuted": 137088},
        "alignment": {"horizons_h": [1, 3, 6, 12, 24],
                      "causal_all_horizons": True, "max_inst_offset_h": -14.1,
                      "min_tau_h": 38.1, "max_horizon_h": 24,
                      "fallbacks_total": 25, "index_values": 685440,
                      "fallback_pct": 0.0036, "per_horizon_fallbacks": {}},
        "caches": {"daily": {"frames": 5625, "first": "x", "last": "y",
                             "pixels": 64},
                   "six_hourly": {"frames": 22540, "first": "x", "last": "y",
                                  "pixels": 64, "shape": [22540, 2, 64, 64]}},
        "rows": {"kept": {"train": 57969, "val": 26280, "test": 52839},
                 "dropped": {"train": 3399, "val": 0, "test": 9}},
        "reproduction": {"available": True, "source": "x.csv",
                         "index_max_rows_differing": 0, "n_matched": 80,
                         "max_abs_delta_mae": 0.0,
                         "arms": [{"arm": "tabular", "vs": "stage-39 tabular",
                                   "n_matched": 40, "max_abs_delta_mae": 0.0,
                                   "median_abs_delta_mae": 0.0},
                                  {"arm": "align_fc", "vs": "stage-39 align_fc",
                                   "n_matched": 40, "max_abs_delta_mae": 0.0,
                                   "median_abs_delta_mae": 0.0}]},
        "tasks": tasks,
        "align_fc_vs_shuffle": {
            "per_param": verdicts(wins_c, losses_c, kept_c, mixed_c),
            "materiality": {"floor_pct": 0.5, "n_wins": wins_c,
                            "n_losses": losses_c, "tasks_wins": [],
                            "tasks_losses": [], "max_win_pct": -1.0,
                            "max_loss_pct": 1.0 if losses_c else 0.0}},
        "align_fc_vs_tabular": {
            "per_param": verdicts(wins_t, losses_t, kept_t),
            "materiality": {"floor_pct": 0.5, "n_wins": wins_t,
                            "n_losses": losses_t, "tasks_wins": [],
                            "tasks_losses": [], "max_win_pct": -1.0,
                            "max_loss_pct": 1.0 if losses_t else 0.0}},
        "compute": {"device": "cpu", "fits": 120, "total_train_seconds": 60.0,
                    "median_epochs": {"tabular": 10.0, "align_fc": 10.0,
                                      "shuffle": 10.0}},
    }


def test_content_report_says_nothing_stronger_than_the_counts(tmp_path):
    """DEC-058: the verdict sentence is chosen from the measured counts.

    The three readings that matter are flat (content carries nothing), negative
    (destroying the pairing *helps*) and positive (content carries signal). A
    report written from the shape of the experiment would call any movement
    evidence for content; only the counts may decide.
    """
    m = _script_module("40_aia_content.py")

    flat = tmp_path / "flat.md"
    m._write_report(_content_doc(wins_c=0, kept_c=False), flat)
    text = flat.read_text(encoding="utf-8")
    assert "content probe is flat" in text
    assert "inference into a measurement" in text
    assert "does carry usable signal" not in text
    assert "binding limit is the encoder" not in text

    neg = tmp_path / "neg.md"
    m._write_report(_content_doc(wins_c=0, losses_c=2, kept_c=False), neg)
    text = neg.read_text(encoding="utf-8")
    assert "destroying the pairing helps" in text
    assert "opposite of usable signal" in text
    assert "does carry usable signal" not in text
    # the direction must follow the counts: 0 wins, 2 losses means the paired
    # frame is the worse one on 2 tasks, never the other way round
    assert "materially worse than a shuffled one on 2 of 10 tasks and better on 0" in text
    assert "materially better on 2 of 10 tasks and worse on 0" in text

    pos = tmp_path / "pos.md"
    m._write_report(_content_doc(wins_c=2, kept_c=True), pos)
    text = pos.read_text(encoding="utf-8")
    assert "does carry usable signal" in text
    assert "binding limit is the encoder" in text
    assert "content probe is flat" not in text
    assert "destroying the pairing helps" not in text


def test_content_report_splits_the_probe_when_both_thresholds_fire(tmp_path):
    """A parameter that wins twice and loses twice is `mixed`, not a win.

    The stage-18 rule makes 2 wins and 2 losses satisfy both conditions
    (DEC-048). The report has to name that instead of picking whichever
    condition its branch reached first, and the parameter-level split has to be
    visible as a split rather than flattened into one direction.
    """
    m = _script_module("40_aia_content.py")

    split = tmp_path / "split.md"
    m._write_report(_content_doc(wins_c=2, losses_c=2, kept_c=True), split)
    text = split.read_text(encoding="utf-8")
    assert "splits rather than answering" in text
    assert "winning and losing on the same parameter" not in text
    assert "content probe is flat" not in text
    assert "does carry usable signal" not in text

    both = tmp_path / "both.md"
    m._write_report(_content_doc(wins_c=0, losses_c=0, kept_c=False,
                                 mixed_c=True), both)
    text = both.read_text(encoding="utf-8")
    assert "splits rather than answering" in text
    assert "winning and losing on the same parameter" in text


def test_content_report_calls_a_one_win_probe_no_threshold(tmp_path):
    """One material win is not a finding: no parameter reaches two."""
    m = _script_module("40_aia_content.py")
    out = tmp_path / "move.md"
    m._write_report(_content_doc(wins_c=1, kept_c=False), out)
    text = out.read_text(encoding="utf-8")
    assert "moves some tasks but no parameter reaches" in text
    assert "does carry usable signal" not in text
    assert "content probe is flat" not in text


def test_content_report_escapes_the_pipe_and_keeps_tables_ragged(tmp_path):
    """A label of `|B|` must not split any of the three markdown tables."""
    m = _script_module("40_aia_content.py")
    out = tmp_path / "r.md"
    m._write_report(_content_doc(wins_c=2, losses_c=2, kept_c=True), out)
    text = out.read_text(encoding="utf-8")
    assert "\\|B\\|" in text, "the |B| label was not escaped"

    tables, cur = [], []
    for ln in text.splitlines():
        if ln.startswith("|"):
            cur.append(ln)
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    # shuffle audit, results, comparison summary
    assert len(tables) >= 3, f"expected three tables, got {len(tables)}"
    for tbl in tables:
        counts = {row.replace("\\|", "").count("|") for row in tbl}
        assert len(counts) == 1, f"ragged table with pipe counts {counts}"
    # the 11-column results table must survive with all 12 of its separators
    assert any(next(iter({r.replace("\\|", "").count("|") for r in t})) == 12
               for t in tables), "the results table lost a column"


def test_content_shuffle_is_within_split_deterministic_and_preserves_frames():
    """The control is only a control if the move is exactly what DEC-058 says.

    Permuting globally would leak frames across the split boundary; permuting
    the values rather than the positions would change which frames exist; a
    fresh permutation per model seed would make the two seeds measure different
    things. None of that may happen, and none of it needs the dataset to check.
    """
    m = _script_module("40_aia_content.py")
    rng = np.random.default_rng(7)
    sizes = {"train": 500, "val": 200, "test": 300}
    offsets, start = {}, 0
    for k in sizes:
        offsets[k] = start
        start += sizes[k]
    kept = {k: np.arange(sizes[k]) + offsets[k] for k in sizes}
    total = start + 50                      # 50 rows belong to no split
    idx = rng.integers(0, 1000, size=total)
    idx[-50:] = -1                          # unkept rows may legitimately be -1

    a = m.position_permutation(kept, m.SHUFFLE_SEED)
    b = m.position_permutation(kept, m.SHUFFLE_SEED)
    assert all(np.array_equal(a[k], b[k]) for k in sizes), (
        "the permutation is not deterministic")
    assert not np.array_equal(a["train"],
                              m.position_permutation(kept, m.SHUFFLE_SEED + 1)
                              ["train"]), "the seed had no effect"

    shuf, stats = m.apply_permutation(idx, kept, a)
    for k in sizes:
        rows = kept[k]
        # same frames, same split - only the pairing moved
        assert np.array_equal(np.sort(idx[rows]), np.sort(shuf[rows])), k
        assert stats[k]["multiset_preserved"] is True
        assert stats[k]["rows"] == sizes[k]
        assert stats[k]["unique_frames"] == stats[k]["unique_frames_after"]
        assert 0.0 <= stats[k]["changed_pct"] <= 100.0
    assert np.array_equal(idx[-50:], shuf[-50:]), "an unkept row was permuted"
    assert (shuf[np.concatenate([kept[k] for k in sizes])] >= 0).all(), (
        "a kept row lost its frame")

    # one position map for every horizon: applying it to a different index
    # array must move each row to the same destination row
    other = idx * 3
    shuf2, _ = m.apply_permutation(other, kept, a)
    assert np.array_equal(shuf2[kept["train"]], shuf[kept["train"]] * 3), (
        "the position map is not shared across horizons")


def test_content_probe_is_equal_capacity_and_reproduces_stage_39():
    """`tabular` and `align_fc` must be stage 39's, or the delta is a re-run.

    The row rule, the standardisation and the two shared arms are copied from
    stage 39 so that `align_fc - shuffle` isolates the pairing. If either anchor
    drifts, the content probe measures the drift instead.
    """
    path = ROOT / "results" / "exp_27_aia_content" / "aia_content.json"
    if not path.exists():
        pytest.skip(f"missing artefact {path.relative_to(ROOT)}")
    d = json.loads(path.read_text(encoding="utf-8"))

    repro = d["reproduction"]
    assert repro["available"], "the stage-39 anchors were not compared"
    assert {a["arm"] for a in repro["arms"]} == {"tabular", "align_fc"}
    for a in repro["arms"]:
        assert a["n_matched"] == 40, f"{a['arm']} did not match 20 tasks x 2 seeds"
        assert a["max_abs_delta_mae"] < 1e-9, (
            f"{a['arm']} drifted from stage 39 by "
            f"{a['max_abs_delta_mae']:.3g} of MAE"
        )
    assert repro["n_matched"] == 80
    assert repro["index_max_rows_differing"] == 0, (
        "align_fc's index disagrees with stage 38's corrected_image_index"
    )

    m_fc, m_shu = d["design"]["align_fc"], d["design"]["shuffle_model"]
    assert m_fc["total_params"] == m_shu["total_params"]
    assert m_fc["branch_params"] == m_shu["branch_params"]
    assert (m_fc["first_stride"], m_shu["first_stride"]) == (2, 2)
    assert d["design"]["arms_list"] == ["tabular", "align_fc", "shuffle"]


def test_content_ablation_is_causal_and_destroys_only_the_pairing():
    """The four claims DEC-058 rests on, read off the artefact, not the prose."""
    path = ROOT / "results" / "exp_27_aia_content" / "aia_content.json"
    if not path.exists():
        pytest.skip(f"missing artefact {path.relative_to(ROOT)}")
    d = json.loads(path.read_text(encoding="utf-8"))

    al = d["alignment"]
    assert al["causal_all_horizons"] is True
    assert al["max_inst_offset_h"] <= 0.0, (
        "a row reads an instant later than the forecast time"
    )
    assert al["min_tau_h"] > al["max_horizon_h"]
    assert al["fallbacks_total"] <= 100
    assert al["fallback_pct"] < 0.01

    # the control: same frames per split, pairing actually broken, counted
    sh = d["shuffle"]
    assert sh["multiset_preserved_all"] is True
    threshold = d["design"]["shuffle"]["min_changed_pct_threshold"]
    assert sh["changed_pct_min"] >= threshold
    assert sh["fixed_points_total"] >= 0
    assert sh["rows_permuted"] == sum(d["rows"]["kept"].values())
    for h, s in sh["per_horizon"].items():
        assert s["multiset_preserved"] is True, h
        assert s["unique_frames_true"] == s["unique_frames_shuffled"], h
        assert s["rows"] == sum(d["rows"]["kept"].values()), h
    # the permutation is one draw, not a search
    assert d["design"]["shuffle"]["drawn_once"] is True
    assert d["design"]["shuffle"]["same_for_both_model_seeds"] is True

    # both pre-registered comparisons are present under the 0.5 % floor
    for key in ("align_fc_vs_shuffle", "align_fc_vs_tabular"):
        mt = d[key]["materiality"]
        assert mt["floor_pct"] == 0.5
        assert len(d[key]["per_param"]) == 4     # one entry per parameter

    # the row set must not have moved relative to stage 39
    prev_path = ROOT / "results" / "exp_26_aia_launch" / "aia_launch.json"
    if prev_path.exists():
        prev = json.loads(prev_path.read_text(encoding="utf-8"))
        assert d["rows"]["kept"] == prev["rows"]["kept"], (
            "the row set moved relative to stage 39, so the two stages are not "
            "comparable"
        )

    assert d["compute"]["fits"] == 120


# stage 41 - capacity probe, wider branch (DEC-060)
def _capacity_doc(wins_c: int = 0, kept_c: bool = False, losses_c: int = 0,
                  mixed_c: bool = False, wins_t: int = 0, losses_t: int = 0,
                  kept_t: bool = False, wins_a: int = 0, losses_a: int = 0
                  ) -> dict:
    """Minimal stage-41 summary: two parameters, five horizons, four arms.

    Same shape as `_content_doc`, plus the fourth arm and the manipulation
    check (`wide_vs_align_fc`), which is measured under the same floor but
    must never carry a verdict (DEC-060).
    """
    params = ["flow_speed_kms", "b_field_mag_avg_nt"]
    tasks, vshu, vtab, vcap = {}, {}, {}, {}
    for p in params:
        for h in (1, 3, 6, 12, 24):
            task = f"{p}_{h}h"
            tasks[task] = {
                "param": p, "horizon_h": h, "n_test": 100,
                "mae_tabular": 10.0, "mae_align_fc": 10.1,
                "mae_wide": 9.9, "mae_wide_shuffle": 10.2,
                "r2_tabular": 0.9, "r2_align_fc": 0.9, "r2_wide": 0.9,
                "r2_wide_shuffle": 0.9,
                "wide_vs_tabular": {"delta_mae": -0.1, "ci95": [-0.2, -0.1],
                                    "significant": True, "favours": "wide"},
                "wide_vs_align_fc": {"delta_mae": -0.2, "ci95": [-0.3, -0.1],
                                     "significant": True, "favours": "wide"},
                "wide_vs_wide_shuffle": {"delta_mae": -0.1,
                                         "ci95": [-0.2, -0.1],
                                         "significant": True,
                                         "favours": "wide"},
                "epochs": {"tabular": 10.0, "align_fc": 10.0, "wide": 10.0,
                           "wide_shuffle": 10.0},
            }
            vtab[task] = {"param": p, "horizon_h": h, "mae_tabular": 10.0,
                          "delta_mae": -0.1, "ci95": [-0.2, -0.1],
                          "significant": True, "favours": "wide"}
            vshu[task] = {"param": p, "horizon_h": h, "mae_tabular": 10.2,
                          "delta_mae": -0.1, "ci95": [-0.2, -0.1],
                          "significant": True, "favours": "wide"}
            vcap[task] = {"param": p, "horizon_h": h, "mae_tabular": 10.1,
                          "delta_mae": -0.2, "ci95": [-0.3, -0.1],
                          "significant": True, "favours": "wide"}

    def verdicts(wins: int, losses: int, keep: bool, mixed: bool = False
                 ) -> dict:
        """Per-parameter material counts that follow `aia_image._rule` exactly.

        Two wins on the *same* parameter is what the rule actually requires, so
        `keep` concentrates them; `mixed` forces both thresholds on the first
        parameter, which is the branch the report has to name rather than hide.
        """
        w_counts = [0] * len(params)
        left, j = wins, (1 if keep else 0)
        if keep and left:
            w_counts[0] = min(left, 2)
            left -= w_counts[0]
        while left > 0:
            w_counts[j % len(params)] += 1
            left -= 1
            j += 1
        l_counts = [0] * len(params)
        if losses:
            l_counts[1 if keep else 0] = losses

        out = {}
        for i, p in enumerate(params):
            w_here, l_here = w_counts[i], l_counts[i]
            if i == 0 and mixed:
                w_here, l_here = 2, 2
            if w_here >= 2 and l_here >= 2:
                rule = "mixed"
            elif w_here >= 2:
                rule = "keep_image_input"
            elif l_here >= 2:
                rule = "reject_image_input"
            else:
                rule = "no_material_effect"
            out[p] = {"significant_wins": w_here, "significant_losses": l_here,
                      "verdict": "no_significant_gain",
                      "material_wins": w_here, "material_losses": l_here,
                      "verdict_material": rule}
        return out

    narrow = {"branch_params": 38288, "total_params": 63121,
              "first_filters": 16, "first_kernel": 5, "first_stride": 2}
    wide = {"branch_params": 151328, "total_params": 184353,
            "first_filters": 32, "first_kernel": 5, "first_stride": 2}
    split = {"rows": 57969, "fixed_points": 1, "fixed_pct": 0.0017,
             "changed_pct": 99.9983, "unique_frames": 500,
             "unique_frames_after": 500, "multiset_preserved": True}
    per_h = {str(h): {"per_split": {k: dict(split) for k in
                                    ("train", "val", "test")},
                      "rows": 137088, "fixed_points": 3, "changed_pct": 99.9978,
                      "unique_frames_true": 21346,
                      "unique_frames_shuffled": 21346,
                      "multiset_preserved": True}
             for h in (1, 3, 6, 12, 24)}
    return {
        "stage": 41, "decision": "DEC-060",
        "design": {"question": "x",
                   "arms": {"tabular": "a", "align_fc": "b", "wide": "c",
                            "wide_shuffle": "d"},
                   "row_rule": "x", "target": "x", "seeds": [42, 43],
                   "max_epochs": 30, "patience": 5, "batch": 512, "lr": 1e-3,
                   "floor_pct": 0.5, "align_fc": dict(narrow),
                   "wide": dict(wide), "wide_shuffle_model": dict(wide),
                   "capacity_ratio_branch": 151328 / 38288,
                   "capacity_ratio_total": 184353 / 63121,
                   "arms_list": ["tabular", "align_fc", "wide",
                                 "wide_shuffle"],
                   "alignment_fc": "x",
                   "shuffle": {"seed": 40, "scope": "x", "drawn_once": True,
                               "same_for_both_model_seeds": True,
                               "one_position_permutation_for_all_horizons":
                                   True,
                               "reused_from_stage_40": True,
                               "multiset_preserved": True,
                               "fixed_points_total": 3,
                               "changed_pct_min": 99.9962,
                               "min_changed_pct_threshold": 99.0},
                   "standardisation": "x", "comparisons": {},
                   "precedence": "x",
                   "significance": "x"},
        "shuffle": {"seed": 40, "per_horizon": per_h,
                    "fixed_points_total": 3, "changed_pct_min": 99.9962,
                    "multiset_preserved_all": True, "rows_permuted": 137088},
        "alignment": {"horizons_h": [1, 3, 6, 12, 24],
                      "causal_all_horizons": True, "max_inst_offset_h": -14.1,
                      "min_tau_h": 38.1, "max_horizon_h": 24,
                      "fallbacks_total": 25, "index_values": 685440,
                      "fallback_pct": 0.0036, "per_horizon_fallbacks": {}},
        "caches": {"daily": {"frames": 5625, "first": "x", "last": "y",
                             "pixels": 64},
                   "six_hourly": {"frames": 22540, "first": "x", "last": "y",
                                  "pixels": 64, "shape": [22540, 2, 64, 64]}},
        "rows": {"kept": {"train": 57969, "val": 26280, "test": 52839},
                 "dropped": {"train": 3399, "val": 0, "test": 9}},
        "reproduction": {"available": True, "source": "x.csv",
                         "index_max_rows_differing": 0, "n_matched": 80,
                         "max_abs_delta_mae": 0.0,
                         "arms": [{"arm": "tabular", "vs": "stage-40 tabular",
                                   "n_matched": 40, "max_abs_delta_mae": 0.0,
                                   "median_abs_delta_mae": 0.0},
                                  {"arm": "align_fc", "vs": "stage-40 align_fc",
                                   "n_matched": 40, "max_abs_delta_mae": 0.0,
                                   "median_abs_delta_mae": 0.0}]},
        "tasks": tasks,
        "wide_vs_wide_shuffle": {
            "per_param": verdicts(wins_c, losses_c, kept_c, mixed_c),
            "materiality": {"floor_pct": 0.5, "n_wins": wins_c,
                            "n_losses": losses_c, "tasks_wins": [],
                            "tasks_losses": [], "max_win_pct": -1.0,
                            "max_loss_pct": 1.0 if losses_c else 0.0}},
        "wide_vs_tabular": {
            "per_param": verdicts(wins_t, losses_t, kept_t),
            "materiality": {"floor_pct": 0.5, "n_wins": wins_t,
                            "n_losses": losses_t, "tasks_wins": [],
                            "tasks_losses": [], "max_win_pct": -1.0,
                            "max_loss_pct": 1.0 if losses_t else 0.0}},
        "wide_vs_align_fc": {
            "classified": False,
            "reason": ("measured but not classified: both arms already have "
                       "imagery (DEC-060)"),
            "per_param": verdicts(wins_a, losses_a, False),
            "materiality": {"floor_pct": 0.5, "n_wins": wins_a,
                            "n_losses": losses_a, "tasks_wins": [],
                            "tasks_losses": [], "max_win_pct": -1.0,
                            "max_loss_pct": 1.0 if losses_a else 0.0}},
        "compute": {"device": "cpu", "fits": 160, "total_train_seconds": 60.0,
                    "median_epochs": {"tabular": 10.0, "align_fc": 10.0,
                                      "wide": 10.0, "wide_shuffle": 10.0}},
    }


def test_capacity_report_says_nothing_stronger_than_the_counts(tmp_path):
    """DEC-060: the verdict sentence is chosen from the measured counts.

    The three readings that matter for the content probe *at width* are flat
    (a wider branch reads no better), negative (destroying the pairing still
    helps) and positive (capacity was the binding limit). Only the counts may
    decide which one the report writes.
    """
    m = _script_module("41_aia_capacity.py")

    flat = tmp_path / "flat.md"
    m._write_report(_capacity_doc(), flat)
    text = flat.read_text(encoding="utf-8")
    assert "content probe is flat at width too" in text
    assert "encoder capacity is now excluded as an explanation" in text
    assert "capacity was the binding limit" not in text
    assert "does read the frames" not in text

    neg = tmp_path / "neg.md"
    m._write_report(_capacity_doc(losses_c=2, kept_c=False), neg)
    text = neg.read_text(encoding="utf-8")
    assert "does not rescue the content either" in text
    assert "Capacity is therefore not the binding limit" in text
    assert "capacity was the binding limit" not in text
    assert "does read the frames" not in text

    pos = tmp_path / "pos.md"
    m._write_report(_capacity_doc(wins_c=2, kept_c=True), pos)
    text = pos.read_text(encoding="utf-8")
    assert "does read the frames" in text
    assert "capacity was the binding limit on the content question" in text
    assert "content probe is flat at width too" not in text
    assert "does not rescue the content either" not in text


def test_capacity_report_applies_the_precedence_rule_to_a_baseline_win(tmp_path):
    """DEC-060: a `wide - tabular` win is imagery only if the probe keeps.

    Without the content probe holding, the same gain is available to the
    shuffled arm at identical capacity, and the report has to attribute it to
    the extra parameters or the marginal distribution instead of calling it
    row-level imagery.
    """
    m = _script_module("41_aia_capacity.py")

    cap_only = tmp_path / "cap_only.md"
    m._write_report(_capacity_doc(wins_t=2, kept_t=True), cap_only)
    text = cap_only.read_text(encoding="utf-8")
    assert "The baseline win above is **not** read as row-level imagery" in text
    assert "Both pre-registered conditions hold" not in text

    both = tmp_path / "both.md"
    m._write_report(_capacity_doc(wins_c=2, kept_c=True, wins_t=2,
                                  kept_t=True), both)
    text = both.read_text(encoding="utf-8")
    assert "Both pre-registered conditions hold" in text
    assert "read as **row-level imagery**" in text
    assert "is **not** read as row-level imagery" not in text

    neither = tmp_path / "neither.md"
    m._write_report(_capacity_doc(), neither)
    text = neither.read_text(encoding="utf-8")
    assert "Neither classified comparison keeps" in text


def test_capacity_report_never_classifies_the_manipulation_check(tmp_path):
    """The capacity check gets numbers and no verdict (DEC-060).

    Both arms of `wide - align_fc` already have imagery, so the stage-18
    `keep_image_input` labels would mean the image input under a heading that
    is about branch width. The report must show the counts and stop there.
    """
    m = _script_module("41_aia_capacity.py")
    out = tmp_path / "r.md"
    m._write_report(_capacity_doc(wins_c=2, kept_c=True, wins_a=4,
                                  losses_a=3), out)
    text = out.read_text(encoding="utf-8")
    assert "is **not classified**" in text
    assert "(capacity check) | no |" in text, (
        "the manipulation check was shown as classified")
    assert "measured, not classified" in text

    # the counting helper keeps only the materiality block, never a verdict
    blk = m._not_classified(
        {f"t{i}": {"param": "flow_speed_kms", "horizon_h": i + 1,
                   "delta_mae": -0.2, "mae_tabular": 10.0,
                   "favours": "wide"}
         for i in range(4)}, "wide", "align_fc")
    assert blk["classified"] is False
    assert set(blk) == {"materiality", "classified", "reason"}
    assert "verdict" not in json.dumps(blk)


def test_capacity_report_escapes_the_pipe_and_keeps_tables_ragged(tmp_path):
    """A label of `|B|` must not split any of the report's five tables."""
    m = _script_module("41_aia_capacity.py")
    out = tmp_path / "r.md"
    m._write_report(_capacity_doc(wins_c=2, losses_c=2, kept_c=True), out)
    text = out.read_text(encoding="utf-8")
    assert "\\|B\\|" in text, "the |B| label was not escaped"

    tables, cur = [], []
    for ln in text.splitlines():
        if ln.startswith("|"):
            cur.append(ln)
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    # model geometry, shuffle audit, results, R2, comparison summary
    assert len(tables) >= 5, f"expected five tables, got {len(tables)}"
    for tbl in tables:
        counts = {row.replace("\\|", "").count("|") for row in tbl}
        assert len(counts) == 1, f"ragged table with pipe counts {counts}"
    # the 10-column results table must survive with all 11 of its separators
    assert any(next(iter({r.replace("\\|", "").count("|") for r in t})) == 11
               for t in tables), "the results table lost a column"


def test_capacity_probe_holds_capacity_fixed_inside_the_probe():
    """The content probe is only a content probe if the two arms match.

    `wide` and `wide_shuffle` must be identical in kind and parameter count,
    while `wide` must differ from the `align_fc` anchor - otherwise the stage
    either measures capacity where it claims to measure the pairing, or
    measures nothing where it claims to measure capacity.
    """
    path = ROOT / "results" / "exp_28_aia_capacity" / "aia_capacity.json"
    if not path.exists():
        pytest.skip(f"missing artefact {path.relative_to(ROOT)}")
    d = json.loads(path.read_text(encoding="utf-8"))

    m_fc = d["design"]["align_fc"]
    m_wide = d["design"]["wide"]
    m_wsh = d["design"]["wide_shuffle_model"]
    assert m_wide["total_params"] == m_wsh["total_params"]
    assert m_wide["branch_params"] == m_wsh["branch_params"]
    assert m_wide["total_params"] != m_fc["total_params"]
    assert m_wide["branch_params"] > m_fc["branch_params"]
    assert (m_fc["first_stride"], m_wide["first_stride"]) == (2, 2)
    assert d["design"]["arms_list"] == ["tabular", "align_fc", "wide",
                                        "wide_shuffle"]
    assert d["design"]["shuffle"]["reused_from_stage_40"] is True

    # the manipulation check is measured, never classified: counts and floor
    # yes, per-parameter verdicts no (DEC-060) - `_not_classified` keeps only
    # the materiality block
    assert d["wide_vs_align_fc"]["classified"] is False
    for key in ("wide_vs_wide_shuffle", "wide_vs_tabular"):
        assert d[key]["materiality"]["floor_pct"] == 0.5
        assert len(d[key]["per_param"]) == 4     # one entry per parameter
    assert d["wide_vs_align_fc"]["materiality"]["floor_pct"] == 0.5
    assert "per_param" not in d["wide_vs_align_fc"]
    assert "verdict" not in json.dumps(d["wide_vs_align_fc"]), (
        "the capacity check carries a verdict string")

    # the anchors: stage 40's two arms, element for element
    repro = d["reproduction"]
    assert repro["available"], "the stage-40 anchors were not compared"
    assert {a["arm"] for a in repro["arms"]} == {"tabular", "align_fc"}
    for a in repro["arms"]:
        assert a["n_matched"] == 40, f"{a['arm']} did not match 20 tasks x 2 seeds"
        assert a["max_abs_delta_mae"] < 1e-9, (
            f"{a['arm']} drifted from stage 40 by "
            f"{a['max_abs_delta_mae']:.3g} of MAE"
        )
    assert repro["n_matched"] == 80
    assert repro["index_max_rows_differing"] == 0, (
        "align_fc's index disagrees with stage 38's corrected_image_index"
    )


def test_capacity_probe_is_causal_reuses_the_draw_and_keeps_the_rows():
    """The four claims DEC-060 rests on, read off the artefact, not the prose."""
    path = ROOT / "results" / "exp_28_aia_capacity" / "aia_capacity.json"
    if not path.exists():
        pytest.skip(f"missing artefact {path.relative_to(ROOT)}")
    d = json.loads(path.read_text(encoding="utf-8"))

    al = d["alignment"]
    assert al["causal_all_horizons"] is True
    assert al["max_inst_offset_h"] <= 0.0, (
        "a row reads an instant later than the forecast time"
    )
    assert al["min_tau_h"] > al["max_horizon_h"]
    assert al["fallbacks_total"] <= 100
    assert al["fallback_pct"] < 0.01

    # the control: stage 40's own draw, same frames per split, pairing broken
    sh = d["shuffle"]
    assert sh["seed"] == 40, "the permutation was redrawn instead of reused"
    assert sh["multiset_preserved_all"] is True
    threshold = d["design"]["shuffle"]["min_changed_pct_threshold"]
    assert sh["changed_pct_min"] >= threshold
    assert sh["rows_permuted"] == sum(d["rows"]["kept"].values())
    for h, s in sh["per_horizon"].items():
        assert s["multiset_preserved"] is True, h
        assert s["unique_frames_true"] == s["unique_frames_shuffled"], h
        assert s["rows"] == sum(d["rows"]["kept"].values()), h
    assert d["design"]["shuffle"]["drawn_once"] is True
    assert d["design"]["shuffle"]["same_for_both_model_seeds"] is True

    # the row set must not have moved relative to stage 40
    prev_path = ROOT / "results" / "exp_27_aia_content" / "aia_content.json"
    if prev_path.exists():
        prev = json.loads(prev_path.read_text(encoding="utf-8"))
        assert d["rows"]["kept"] == prev["rows"]["kept"], (
            "the row set moved relative to stage 40, so the two stages are not "
            "comparable"
        )

    # 4 arms x 2 seeds x 20 tasks, every arm on the shared epoch budget
    assert d["compute"]["fits"] == 160
    assert d["design"]["max_epochs"] == 30
    assert d["design"]["patience"] == 5


# stage 42 - field-of-view probe, central crop (DEC-061)
def _fov_doc(wins_f: int = 0, kept_f: bool = False, losses_f: int = 0,
             mixed_f: bool = False, wins_t: int = 0, losses_t: int = 0,
             kept_t: bool = False) -> dict:
    """Minimal stage-42 summary: two parameters, five horizons, three arms.

    Same shape as `_capacity_doc` minus the fourth arm and the manipulation
    check: DEC-061 classifies exactly two comparisons, `crop - align_fc` (the
    field-of-view effect at identical capacity) and `crop - tabular`, and has
    no shuffle arm because stage 41 already measured the pairing question.
    """
    params = ["flow_speed_kms", "b_field_mag_avg_nt"]
    tasks, vtab, vfov = {}, {}, {}
    for p in params:
        for h in (1, 3, 6, 12, 24):
            task = f"{p}_{h}h"
            tasks[task] = {
                "param": p, "horizon_h": h, "n_test": 100,
                "mae_tabular": 10.0, "mae_align_fc": 10.1, "mae_crop": 9.9,
                "r2_tabular": 0.9, "r2_align_fc": 0.9, "r2_crop": 0.9,
                "crop_vs_tabular": {"delta_mae": -0.1, "ci95": [-0.2, -0.1],
                                    "significant": True, "favours": "crop"},
                "crop_vs_align_fc": {"delta_mae": -0.2, "ci95": [-0.3, -0.1],
                                     "significant": True, "favours": "crop"},
                "epochs": {"tabular": 10.0, "align_fc": 10.0, "crop": 10.0},
            }
            vtab[task] = {"param": p, "horizon_h": h, "mae_tabular": 10.0,
                          "delta_mae": -0.1, "ci95": [-0.2, -0.1],
                          "significant": True, "favours": "crop"}
            vfov[task] = {"param": p, "horizon_h": h, "mae_tabular": 10.1,
                          "delta_mae": -0.2, "ci95": [-0.3, -0.1],
                          "significant": True, "favours": "crop"}

    def verdicts(wins: int, losses: int, keep: bool, mixed: bool = False
                 ) -> dict:
        """Per-parameter material counts that follow `aia_image._rule` exactly.

        Two wins on the *same* parameter is what the rule actually requires, so
        `keep` concentrates them; `mixed` forces both thresholds on the first
        parameter, which is the branch the report has to name rather than hide.
        """
        w_counts = [0] * len(params)
        left, j = wins, (1 if keep else 0)
        if keep and left:
            w_counts[0] = min(left, 2)
            left -= w_counts[0]
        while left > 0:
            w_counts[j % len(params)] += 1
            left -= 1
            j += 1
        l_counts = [0] * len(params)
        if losses:
            l_counts[1 if keep else 0] = losses

        out = {}
        for i, p in enumerate(params):
            w_here, l_here = w_counts[i], l_counts[i]
            if i == 0 and mixed:
                w_here, l_here = 2, 2
            if w_here >= 2 and l_here >= 2:
                rule = "mixed"
            elif w_here >= 2:
                rule = "keep_image_input"
            elif l_here >= 2:
                rule = "reject_image_input"
            else:
                rule = "no_material_effect"
            out[p] = {"significant_wins": w_here, "significant_losses": l_here,
                      "verdict": "no_significant_gain",
                      "material_wins": w_here, "material_losses": l_here,
                      "verdict_material": rule}
        return out

    def materiality(wins: int, losses: int) -> dict:
        return {"floor_pct": 0.5, "n_wins": wins, "n_losses": losses,
                "tasks_wins": [], "tasks_losses": [], "max_win_pct": -1.0,
                "max_loss_pct": 1.0 if losses else 0.0}

    model = {"branch_params": 38288, "total_params": 63121,
             "first_filters": 16, "first_kernel": 5, "first_stride": 2}
    return {
        "stage": 42, "decision": "DEC-061",
        "design": {"question": "x",
                   "arms": {"tabular": "a", "align_fc": "b", "crop": "c"},
                   "row_rule": "x", "target": "x", "seeds": [42, 43],
                   "max_epochs": 30, "patience": 5, "batch": 512, "lr": 1e-3,
                   "floor_pct": 0.5, "align_fc": dict(model),
                   "crop": dict(model), "identical_capacity": True,
                   "arms_list": ["tabular", "align_fc", "crop"],
                   "alignment_fc": "x", "standardisation": "x",
                   "comparisons": {}, "precedence": "x", "significance": "x"},
        "crop": {"out_path": "data/processed/aia_images_6h_crop64.npz",
                 "source": "aia_images_6h_128.npz", "src_px": 128,
                 "out_px": 64, "offset_px": 32, "raw_frame_px": 1024,
                 "raw_px_per_model_pixel": 8,
                 "full_disk_px_per_model_pixel": 16,
                 "linear_resolution_ratio": 2.0, "frames": 22540,
                 "timestamps_identical_to_alignment_cache": True,
                 "differs_from_full_disk": True},
        "alignment": {"horizons_h": [1, 3, 6, 12, 24],
                      "causal_all_horizons": True, "max_inst_offset_h": -14.1,
                      "min_tau_h": 38.1, "max_horizon_h": 24,
                      "fallbacks_total": 25, "index_values": 685440,
                      "fallback_pct": 0.0036, "per_horizon_fallbacks": {}},
        "caches": {"daily": {"frames": 5625, "first": "x", "last": "y",
                             "pixels": 64},
                   "six_hourly": {"frames": 22540, "first": "x", "last": "y",
                                  "pixels": 64, "shape": [22540, 2, 64, 64]},
                   "crop": {"frames": 22540, "pixels": 64,
                            "shape": [22540, 2, 64, 64]}},
        "rows": {"kept": {"train": 57969, "val": 26280, "test": 52839},
                 "dropped": {"train": 3399, "val": 0, "test": 9}},
        "reproduction": {"available": True, "source": "x.csv",
                         "index_max_rows_differing": 0, "n_matched": 80,
                         "max_abs_delta_mae": 0.0,
                         "arms": [{"arm": "tabular", "vs": "exp_27 tabular",
                                   "n_matched": 40, "max_abs_delta_mae": 0.0,
                                   "median_abs_delta_mae": 0.0},
                                  {"arm": "align_fc", "vs": "exp_27 align_fc",
                                   "n_matched": 40, "max_abs_delta_mae": 0.0,
                                   "median_abs_delta_mae": 0.0}]},
        "tasks": tasks,
        "crop_vs_tabular": {
            "per_param": verdicts(wins_t, losses_t, kept_t),
            "materiality": materiality(wins_t, losses_t)},
        "crop_vs_align_fc": {
            "per_param": verdicts(wins_f, losses_f, kept_f, mixed_f),
            "materiality": materiality(wins_f, losses_f)},
        "compute": {"device": "cpu", "fits": 120, "total_train_seconds": 60.0,
                    "median_epochs": {"tabular": 10.0, "align_fc": 10.0,
                                      "crop": 10.0},
                    "execution": {"concurrent_with_stage": 41,
                                  "started_utc": "x", "finished_utc": "y",
                                  "window": "concurrently with stage 41"}},
    }


def test_fov_report_says_nothing_stronger_than_the_counts(tmp_path):
    """DEC-061: the verdict sentence is chosen from the measured counts.

    The three readings that matter for the field-of-view question are flat
    (cropping changes nothing), negative (the crop is worse than the full
    disk) and positive (the crop keeps against the full disk). Only the counts
    may decide which one the report writes.
    """
    m = _script_module("42_aia_fov.py")

    flat = tmp_path / "flat.md"
    m._write_report(_fov_doc(), flat)
    text = flat.read_text(encoding="utf-8")
    assert "field-of-view comparison is flat" in text
    assert "field of view is now excluded as an explanation" in text
    assert "field of view was an input-side limit" not in text
    assert "tighter field of view helps" not in text

    neg = tmp_path / "neg.md"
    m._write_report(_fov_doc(losses_f=2, kept_f=False), neg)
    text = neg.read_text(encoding="utf-8")
    assert "does not help either" in text
    assert "field of view is not where the signal is" in text
    assert "field of view was an input-side limit" not in text
    assert "tighter field of view helps" not in text

    pos = tmp_path / "pos.md"
    m._write_report(_fov_doc(wins_f=2, kept_f=True), pos)
    text = pos.read_text(encoding="utf-8")
    assert "tighter field of view helps" in text
    assert "field of view was an input-side limit" in text
    assert "field of view is now excluded as an explanation" not in text
    assert "does not help either" not in text


def test_fov_report_applies_the_precedence_rule(tmp_path):
    """DEC-061: a `crop - tabular` win is a field-of-view win only if the crop
    also keeps against the full disk at identical capacity.

    Without that condition the same gain is available to the full-disk arm,
    and the report has to say so instead of attributing it to the crop.
    """
    m = _script_module("42_aia_fov.py")

    fov_only = tmp_path / "fov_only.md"
    m._write_report(_fov_doc(wins_f=2, kept_f=True), fov_only)
    text = fov_only.read_text(encoding="utf-8")
    assert "carries row-level information" in text
    assert "Both pre-registered conditions hold" not in text

    tab_only = tmp_path / "tab_only.md"
    m._write_report(_fov_doc(wins_t=2, kept_t=True), tab_only)
    text = tab_only.read_text(encoding="utf-8")
    assert "the gain is available to the full-disk arm" in text
    assert "Both pre-registered conditions hold" not in text

    both = tmp_path / "both.md"
    m._write_report(_fov_doc(wins_f=2, kept_f=True, wins_t=2, kept_t=True),
                    both)
    text = both.read_text(encoding="utf-8")
    assert "Both pre-registered conditions hold" in text
    assert "reinstated pending the wavelength question" in text

    neither = tmp_path / "neither.md"
    m._write_report(_fov_doc(), neither)
    text = neither.read_text(encoding="utf-8")
    assert "Neither classified comparison keeps" in text


def test_fov_report_escapes_the_pipe_and_keeps_tables_ragged(tmp_path):
    """A label of `|B|` must not split any of the report's tables."""
    m = _script_module("42_aia_fov.py")
    out = tmp_path / "r.md"
    m._write_report(_fov_doc(wins_f=2, losses_f=2, kept_f=True), out)
    text = out.read_text(encoding="utf-8")
    assert "\\|B\\|" in text, "the |B| label was not escaped"

    tables, cur = [], []
    for ln in text.splitlines():
        if ln.startswith("|"):
            cur.append(ln)
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    # model geometry, results, R2, comparison summary
    assert len(tables) >= 4, f"expected four tables, got {len(tables)}"
    for tbl in tables:
        counts = {row.replace("\\|", "").count("|") for row in tbl}
        assert len(counts) == 1, f"ragged table with pipe counts {counts}"
    # the 8-column results table must survive with all 9 of its separators
    assert any(next(iter({r.replace("\\|", "").count("|") for r in t})) == 9
               for t in tables), "the results table lost a column"


def test_crop_derivation_slices_the_central_square_and_keeps_dates():
    """The crop is a spatial slice of the committed cache, nothing else.

    `dates` must pass through untouched and the slice must be the *central*
    square (not the corner), or the crop arm would silently read a different
    frame set or a different region than DEC-061 states.
    """
    m = _script_module("42_aia_fov.py")
    n = 3
    dates = np.array(["2015-06-01T00:00", "2015-06-01T06:00",
                      "2015-06-01T12:00"], dtype="datetime64[m]")
    ramp = np.arange(128 * 128, dtype=np.float32).reshape(1, 1, 128, 128)
    px = np.broadcast_to(ramp, (n, 2, 128, 128)).copy().astype(np.float16)
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        srcp = Path(td) / "src.npz"
        np.savez_compressed(srcp, dates=dates, pixels=px)
        outp = Path(td) / "crop.npz"
        info = m.derive_crop(srcp, outp)
        with np.load(outp) as z:
            dates_out, px_out = z["dates"], z["pixels"]
        assert np.array_equal(dates_out, dates), "dates were not untouched"
        assert px_out.shape == (n, 2, 64, 64)
        assert np.array_equal(px_out, px[:, :, 32:96, 32:96]), (
            "the crop is not the central 64x64 slice")
        assert not np.array_equal(px_out, px[:, :, :64, :64]), (
            "the crop reads the corner, not the centre")
        assert info["offset_px"] == 32 and info["out_px"] == 64
        assert info["frames"] == n and info["src_px"] == 128

    # a cache of the wrong shape must abort rather than crop something else
    with tempfile.TemporaryDirectory() as td:
        bad = Path(td) / "bad.npz"
        np.savez_compressed(bad, dates=dates,
                            pixels=np.zeros((n, 2, 64, 64), np.float16))
        with pytest.raises(SystemExit):
            m.derive_crop(bad, Path(td) / "out.npz")


def test_fov_probe_holds_capacity_fixed_and_reproduces_the_anchor():
    """The crop comparison is only a FOV comparison if the two arms match.

    `crop` and `align_fc` must be identical in kind and parameter count, the
    crop must really read different pixels on the same frames, and both arms
    must reproduce stage 40 - otherwise the FOV delta absorbs drift instead of
    measuring the field of view (DEC-061).
    """
    path = ROOT / "results" / "exp_29_aia_fov" / "aia_fov.json"
    if not path.exists():
        pytest.skip(f"missing artefact {path.relative_to(ROOT)}")
    d = json.loads(path.read_text(encoding="utf-8"))

    m_fc = d["design"]["align_fc"]
    m_crop = d["design"]["crop"]
    assert m_crop["total_params"] == m_fc["total_params"]
    assert m_crop["branch_params"] == m_fc["branch_params"]
    assert d["design"]["identical_capacity"] is True
    assert (m_fc["first_stride"], m_crop["first_stride"]) == (2, 2)
    assert d["design"]["arms_list"] == ["tabular", "align_fc", "crop"]

    crop = d["crop"]
    assert crop["timestamps_identical_to_alignment_cache"] is True
    assert crop["differs_from_full_disk"] is True
    assert crop["offset_px"] == 32 and crop["out_px"] == 64
    assert crop["src_px"] == 128 and crop["raw_frame_px"] == 1024
    assert crop["linear_resolution_ratio"] == 2.0

    # exactly two classified comparisons, floor unchanged from stages 18/34-41
    for key in ("crop_vs_align_fc", "crop_vs_tabular"):
        assert d[key]["materiality"]["floor_pct"] == 0.5
        assert len(d[key]["per_param"]) == 4     # one entry per parameter

    # the anchors: stage 40's two arms, element for element
    repro = d["reproduction"]
    assert repro["available"], "the stage-40 anchors were not compared"
    assert "exp_27_aia_content" in repro["source"] and (
        "aia_content.csv" in repro["source"]), (
        "the anchor is pinned to stage 40, not to whichever stage exists")
    assert {a["arm"] for a in repro["arms"]} == {"tabular", "align_fc"}
    for a in repro["arms"]:
        assert a["n_matched"] == 40, f"{a['arm']} did not match 20 tasks x 2 seeds"
        assert a["max_abs_delta_mae"] < 1e-9, (
            f"{a['arm']} drifted from stage 40 by "
            f"{a['max_abs_delta_mae']:.3g} of MAE"
        )
    assert repro["n_matched"] == 80
    assert repro["index_max_rows_differing"] == 0, (
        "align_fc's index disagrees with stage 38's corrected_image_index"
    )


def test_fov_probe_is_causal_derives_the_crop_and_keeps_the_rows():
    """The claims DEC-061 rests on, read off the artefact, not the prose."""
    path = ROOT / "results" / "exp_29_aia_fov" / "aia_fov.json"
    if not path.exists():
        pytest.skip(f"missing artefact {path.relative_to(ROOT)}")
    d = json.loads(path.read_text(encoding="utf-8"))

    al = d["alignment"]
    assert al["causal_all_horizons"] is True
    assert al["max_inst_offset_h"] <= 0.0, (
        "a row reads an instant later than the forecast time"
    )
    assert al["min_tau_h"] > al["max_horizon_h"]
    assert al["fallbacks_total"] <= 100
    assert al["fallback_pct"] < 0.01

    # the row set must not have moved relative to stages 40 and 41
    prev_path = ROOT / "results" / "exp_27_aia_content" / "aia_content.json"
    if prev_path.exists():
        prev = json.loads(prev_path.read_text(encoding="utf-8"))
        assert d["rows"]["kept"] == prev["rows"]["kept"], (
            "the row set moved relative to stage 40, so the two stages are not "
            "comparable"
        )

    # 3 arms x 2 seeds x 20 tasks, every arm on the shared epoch budget
    assert d["compute"]["fits"] == 120
    assert d["design"]["max_epochs"] == 30
    assert d["design"]["patience"] == 5

    # the concurrent launch is disclosed in the artefact itself (DEC-061)
    conc = d["compute"]["execution"]
    assert conc["concurrent_with_stage"] == 41
    assert conc["started_utc"] and conc["finished_utc"]
    assert conc["window"]


