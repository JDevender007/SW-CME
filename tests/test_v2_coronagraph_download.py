"""Contract tests for the coronagraph acquisition (DEC-070, step S-06).

Cheap by design: plan/URL/tolerance/manifest arithmetic is exercised
offline, the per-sample pipeline runs against a mocked API, and the
pre-registered decision row is asserted to state the frozen constants. No
test performs a network request.
"""
from __future__ import annotations

import importlib.util
import sys
import threading
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load():
    spec = importlib.util.spec_from_file_location(
        "vssc_download_coronagraph", ROOT / "scripts" / "download_coronagraph.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_plan_covers_the_window_and_honours_tier_caps():
    m = _load()
    full = (m.WINDOW_END - m.WINDOW_START).days + 1
    t1 = m.plan_samples("1")
    assert len(t1) == full * 2                       # C2 + C3, every day
    assert {n for n, _, _ in t1} == {"lasco_c2", "lasco_c3"}
    assert min(d for _, _, d in t1) == date(2010, 1, 1)
    assert max(d for _, _, d in t1) == date(2026, 1, 10)

    t2 = m.plan_samples("2")
    assert {n for n, _, _ in t2} == {"stereo_a_cor1", "stereo_a_cor2",
                                     "stereo_b_cor1", "stereo_b_cor2"}
    # STEREO-B stops where its coverage stops (DEC-070), STEREO-A does not
    b_days = [d for n, _, d in t2 if n.startswith("stereo_b")]
    a_days = [d for n, _, d in t2 if n.startswith("stereo_a")]
    assert max(b_days) == date(2014, 9, 27)
    assert max(a_days) == date(2026, 1, 10)
    # Tier 1 + Tier 2 together = the "all" tier, no overlap
    assert len(m.plan_samples("all")) == len(t1) + len(t2)


def test_urls_are_keyless_https_and_target_midnight_utc():
    m = _load()
    d = date(2010, 6, 15)
    for url in (m.closest_url(d, 5), m.jp2_url(d, 5)):
        assert url.startswith("https://api.helioviewer.org/v2/")
        assert "sourceId=5" in url
        assert "date=2010-06-15T00:00:00Z" in url
        assert "api_key" not in url and "key" not in url.lower().split("apikey")[0][-4:]
    # the manifest stores exactly this keyless form
    assert m.closest_url(d, 4) != m.closest_url(d, 5)


def test_jp2_magic_accepts_real_signature_and_rejects_error_bodies():
    m = _load()
    real = b"\x00\x00\x00\x0cjP  \r\n\x87\n" + b"\x00\x00\x00\x14ftypjp2 "
    assert m.is_jp2(real)
    assert not m.is_jp2(b'{"error":"rate limited"}')
    assert not m.is_jp2(b"<html>404</html>")
    assert not m.is_jp2(b"")
    assert not m.is_jp2(m.JP2_MAGIC[:11])            # truncated


def test_tolerance_rule_matches_the_frozen_12_hours():
    m = _load()
    target = date(2015, 7, 15)
    # the probe's real conjunction answer: 4 h 09 min away -> accepted
    assert m.within_tolerance(target, datetime(2015, 7, 14, 19, 51,
                                               tzinfo=UTC))
    # boundary: exactly 12 h in, one second past -> out
    assert m.within_tolerance(target, datetime(2015, 7, 15, 12, 0, 0,
                                               tzinfo=UTC))
    assert not m.within_tolerance(target, datetime(2015, 7, 15, 12, 0, 1,
                                                   tzinfo=UTC))
    # months-old frame during a gap -> recorded, never silently used
    assert not m.within_tolerance(target, datetime(2015, 7, 10, 12, 0, 0,
                                                   tzinfo=UTC))


def test_manifest_roundtrip_is_atomic_and_drive_free(tmp_path):
    m = _load()
    p = tmp_path / m.MANIFEST_NAME
    rows = {"lasco_c2_2010-01-01": dict.fromkeys(m.MANIFEST_COLUMNS, "")}
    rows["lasco_c2_2010-01-01"].update(
        {"sample_id": "lasco_c2_2010-01-01", "status": "verified",
         "file": "lasco_c2/2010/x.jp2", "bytes": "10"})
    m.save_manifest(p, rows)
    assert not p.with_name(p.name + ".tmp").exists()      # replaced, not left
    back = m.load_manifest(p)
    assert list(back) == ["lasco_c2_2010-01-01"]
    assert back["lasco_c2_2010-01-01"]["status"] == "verified"
    header = p.read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == m.MANIFEST_COLUMNS
    assert "E:\\" not in p.read_text(encoding="utf-8")
    assert m.load_manifest(tmp_path / "absent.csv") == {}


def test_already_verified_resume_rule(tmp_path):
    m = _load()
    root = tmp_path
    f = root / "lasco_c2" / "2010" / "frame.jp2"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"0123456789")
    row = {"status": "verified", "file": "lasco_c2/2010/frame.jp2",
           "bytes": "10"}
    assert m.already_verified(row, root)
    row["bytes"] = "11"                              # size drift -> refetch
    assert not m.already_verified(row, root)
    row["bytes"] = "10"
    row["status"] = "gap"                            # gaps are never "done"
    assert not m.already_verified(row, root)
    assert not m.already_verified(None, root)
    assert not m.already_verified({"status": "verified", "file": ""}, root)


def test_rate_envelope_is_enforced_not_merely_documented():
    m = _load()
    m.check_rate_args(6, 0.2)                        # the DEC-092 amended envelope
    m.check_rate_args(2, 0.5)
    m.check_rate_args(1, 1.0)
    with pytest.raises(SystemExit):
        m.check_rate_args(7, 0.2)                    # > 6 workers forbidden (DEC-092)
    with pytest.raises(SystemExit):
        m.check_rate_args(0, 0.5)
    with pytest.raises(SystemExit):
        m.check_rate_args(1, 0.1)                    # delay below DEC-092


def test_decision_row_freezes_the_scope_constants():
    row = [ln for ln in (ROOT / "docs" / "DECISION_LOG.md")
           .read_text(encoding="utf-8").splitlines()
           if ln.startswith("| DEC-070 ")]
    assert len(row) == 1
    for needle in ("Helioviewer API v2", "sourceId 4", "2014-09-27",
                   "within 12 h", "at most 2 concurrent workers",
                   "at least 0.5 s delay", "download_manifest_coronagraph.csv",
                   "getClosestImage", "max 5 attempts",
                   "Tier 1 runs first"):
        assert needle in row[0], f"DEC-070 no longer states {needle!r}"


def _fake_closest(image_id="9001", when="2010-06-15 11:42:06",
                  width=1024, height=1024):
    return {"id": image_id, "date": when, "width": width, "height": height}


def test_process_sample_pipeline_with_mocked_api(tmp_path, monkeypatch):
    m = _load()
    payload = m.JP2_MAGIC + b"fake-jp2-codestream"
    monkeypatch.setattr(m, "fetch_json", lambda url, log_file=None:
                        _fake_closest())
    monkeypatch.setattr(m, "fetch_bytes", lambda url, log_file=None: payload)
    monkeypatch.setattr(m, "decode_ok", lambda b, w, h: True)

    root = tmp_path / "coronagraph"
    rows: dict[str, dict] = {}
    lock = threading.Lock()

    row = m.process_sample("lasco_c2", 4, date(2010, 6, 15), root, rows,
                           lock, seen={})
    assert row["status"] == "verified"
    assert rows[row["sample_id"]]["sha256"] == m.sha256_hex(payload)
    dest = root / row["file"]
    assert dest.exists() and dest.read_bytes() == payload
    assert row["file"].startswith("lasco_c2/")        # root-relative, no drive
    assert "E:" not in row["file"]
    assert row["obs_time"] == "2010-06-15 11:42:06"

    # out-of-tolerance target -> gap, nothing written
    monkeypatch.setattr(m, "fetch_json", lambda url, log_file=None:
                        _fake_closest(when="2015-07-10 12:00:00"))
    gap = m.process_sample("stereo_a_cor2", 29, date(2015, 7, 15), root,
                           rows, lock, seen={})
    assert gap["status"] == "gap" and gap["file"] == ""
    assert gap["error"].startswith("nearest observation")

    # a repeated image_id points at the existing file instead of re-fetching;
    # restore an in-tolerance answer first (the gap mock above would otherwise
    # short-circuit the dedup branch with a new gap)
    monkeypatch.setattr(m, "fetch_json", lambda url, log_file=None:
                        _fake_closest(when="2010-06-16 05:00:00"))
    seen = {row["image_id"]: row["sample_id"]}
    dup = m.process_sample("lasco_c3", 5, date(2010, 6, 16), root, rows,
                           lock, seen=seen)
    assert dup["status"] == "verified"
    assert dup["error"].startswith("duplicate of")
    assert dup["file"] == row["file"]
    assert len(list(root.rglob("*.jp2"))) == 1        # fetched once


def test_error_bodies_and_bad_frames_never_become_verified(tmp_path,
                                                           monkeypatch):
    m = _load()
    root = tmp_path / "coronagraph"
    rows: dict[str, dict] = {}
    lock = threading.Lock()

    # JSON error body instead of a frame
    monkeypatch.setattr(m, "fetch_json", lambda url, log_file=None:
                        _fake_closest())
    monkeypatch.setattr(m, "fetch_bytes", lambda url, log_file=None:
                        b'{"error":"no image"}')
    row = m.process_sample("lasco_c2", 4, date(2010, 6, 15), root, rows,
                           lock, seen={})
    assert row["status"] == "failed"
    assert "not a JP2" in row["error"]
    assert not list(root.rglob("*.jp2"))

    # frame that decodes to the wrong size (restore an in-tolerance obs time
    # for the 2010-06-16 target, or the tolerance check returns `gap` before
    # the decode check is ever reached)
    monkeypatch.setattr(m, "fetch_json", lambda url, log_file=None:
                        _fake_closest(when="2010-06-16 05:00:00"))
    monkeypatch.setattr(m, "fetch_bytes", lambda url, log_file=None:
                        m.JP2_MAGIC + b"x")
    monkeypatch.setattr(m, "decode_ok", lambda b, w, h: False)
    row = m.process_sample("lasco_c2", 4, date(2010, 6, 16), root, rows,
                           lock, seen={})
    assert row["status"] == "failed"
    assert "dimension" in row["error"]


def test_tier2_refuses_to_start_before_tier1(tmp_path, monkeypatch):
    m = _load()
    monkeypatch.setattr(m, "_log", lambda *a, **k: None)
    # simulate an incomplete Tier 1 (empty manifest) regardless of the real one,
    # which completed on 2026-12-11 (DEC-088)
    monkeypatch.setattr(m, "load_manifest", lambda path: {})
    args = type("A", (), {"tier": "2", "workers": 1, "delay": 0.5,
                          "limit": 0, "dry_run": True,
                          "retry_gaps": False})()
    with pytest.raises(SystemExit, match="tier 1 incomplete"):
        m.run(args)


def test_dry_run_touches_no_network_and_writes_no_manifest(tmp_path,
                                                           monkeypatch):
    m = _load()
    monkeypatch.setattr(m, "_log", lambda *a, **k: None)

    def boom(*a, **k):                                # pragma: no cover
        raise AssertionError("dry run must not hit the network")

    monkeypatch.setattr(m, "_get", boom)
    args = type("A", (), {"tier": "1", "workers": 1, "delay": 0.5,
                          "limit": 0, "dry_run": True,
                          "retry_gaps": False})()
    # the real manifest may already exist from a live pull; a dry run must
    # leave it byte-for-byte untouched (and must not create one if absent)
    mf = m.paths()["coronagraph_dir"] / m.MANIFEST_NAME
    before = mf.read_bytes() if mf.exists() else None
    assert m.run(args) == 0
    after = mf.read_bytes() if mf.exists() else None
    assert after == before


def test_download_script_is_standalone_and_free_of_drive_letters():
    src = (ROOT / "scripts" / "download_coronagraph.py").read_text(
        encoding="utf-8")
    assert "E:\\" not in src and "E:/" not in src
    # like the other downloaders it is run by hand, not by the orchestrator
    spec = importlib.util.spec_from_file_location(
        "run_all_v2", ROOT / "scripts" / "run_all_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    scripts = [s for _, _, s in mod.STAGES]
    assert "download_coronagraph.py" not in scripts
    assert "download_donki.py" not in scripts
    # the stage that *consumes* the frames is registered (S-07 / DEC-072), while
    # the downloader above stays a manual, resumable acquisition step
    assert "46_coronagraph_features.py" in scripts
    assert scripts.index("46_coronagraph_features.py") < scripts.index(
        "22_cme_arrival_v2.py")


def test_paths_config_exposes_coronagraph_dir():
    from vssc_sw.config import paths

    p = paths()["coronagraph_dir"]
    assert p.name == "coronagraph"
    assert p.parent.name == "raw"
    assert str(p).replace("/", "\\").count("E:\\") <= 1 or "E:" not in str(p)
    assert p.is_dir()                                # created by config
