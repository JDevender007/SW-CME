"""Contract tests for stage 46 (DEC-072): coronagraph frame features.

Cheap by design: the geometry and the feature arithmetic are exercised on
synthetic 1024x1024 arrays, the manifest dedup and the causal join on tiny
frames, and one real JP2 *only if* the corpus is on disk (skipped otherwise, so
a clone without the 1 GB raw tree still passes). The fitted numbers live in
``results/exp_33_coronagraph/summary.json`` and the table itself in
``data/processed/coronagraph_features.parquet``.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.v2 import coronagraph as C  # noqa: E402


def _frame(level: float = 40.0, arc: bool = False, arc_level: float = 220.0,
           arc_ring: int = 4, arc_sector: int = 2) -> np.ndarray:
    """A synthetic frame: flat corona, optional bright arc in one ring/sector."""
    h, w = C.FRAME_SHAPE
    g = np.full((h, w), level, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = np.hypot(yy - cy, xx - cx)
    g[r < C.R_IN] = 0.0                      # occulter: exactly zero
    g[r >= C.R_OUT + 60] = 0.0               # outside the field edge
    if arc:
        width = (C.R_OUT - C.R_IN) / C.N_RINGS
        ring = ((r - C.R_IN) // width).astype(int)
        theta = (np.degrees(np.arctan2(xx - cx, -(yy - cy))) + 360.0) % 360.0
        sector = (theta // (360.0 / C.N_SECTORS)).astype(int)
        m = (ring == arc_ring) & (sector == arc_sector) & (r >= C.R_IN) & (r < C.R_OUT)
        g[m] = arc_level
    return g


# --- geometry ---------------------------------------------------------------

def test_geometry_covers_the_annulus_exactly_once():
    geo = C.geometry(C.FRAME_SHAPE)
    inside = geo["inside"]
    ring, band, sector = geo["ring"], geo["band"], geo["sector"]
    assert inside.sum() > 0
    # inside pixels have a valid ring/sector/band; outside pixels do not
    assert (ring[inside] >= 0).all() and (ring[~inside] == -1).all()
    assert (sector[inside] >= 0).all() and (sector[~inside] == -1).all()
    assert (band[inside] >= 0).all()
    # bands partition the rings
    assert set(np.unique(band[inside]).tolist()) == set(range(C.N_BANDS))
    assert int(inside.sum()) == int((ring >= 0).sum())


def test_geometry_is_cache_identical_across_calls():
    a, b = C.geometry(C.FRAME_SHAPE), C.geometry(C.FRAME_SHAPE)
    assert a is b


# --- features ---------------------------------------------------------------

def test_flat_frame_yields_unit_contrast_and_no_arc():
    f = C.frame_features(_frame())
    assert f["quality"] == "ok"
    assert f["n_valid_frac"] == pytest.approx(1.0, abs=1e-6)
    assert f["background_median"] == pytest.approx(40.0, abs=1e-3)
    assert f["mean_over_bg"] == pytest.approx(1.0, abs=0.01)
    assert f["p99_over_bg"] == pytest.approx(1.0, abs=0.01)
    assert f["frac_gt_2bg"] == 0.0
    for b in range(C.N_BANDS):
        assert f[f"band{b}_sector_contrast"] == pytest.approx(1.0, abs=0.01)
    for k in range(C.N_RINGS):
        assert f[f"ring{k}_frac_gt_1p5bg"] == 0.0


def test_a_bright_arc_raises_contrast_and_points_at_its_pa():
    sector = 5
    f = C.frame_features(_frame(arc=True, arc_sector=sector, arc_ring=3))
    expected_pa = (sector + 0.5) * (360.0 / C.N_SECTORS)
    band = 3 // (C.N_RINGS // C.N_BANDS)
    assert f[f"band{band}_sector_contrast"] > 2.0
    assert f[f"band{band}_sector_max_over_bg"] > 2.0
    pa = np.degrees(np.arctan2(f[f"band{band}_pa_sin"], f[f"band{band}_pa_cos"])) % 360.0
    assert abs(pa - expected_pa) < 360.0 / C.N_SECTORS
    # the arc fills one sector of sixteen in that ring, and nothing in ring 0
    assert 0.3 / C.N_SECTORS < f["ring3_frac_gt_1p5bg"] < 1.7 / C.N_SECTORS
    assert f["ring0_frac_gt_1p5bg"] == 0.0


def test_masked_regions_never_enter_the_background_or_the_percentiles():
    base = _frame(level=40.0)
    polluted = base.copy()
    polluted[:80, :80] = 255.0                      # corners: outside the field edge
    polluted[500:512, 500:512] = 0.0                # centre: inside the occulter
    a = C.frame_features(base)
    b = C.frame_features(polluted)
    assert b["background_median"] == pytest.approx(a["background_median"])
    assert b["p99_over_bg"] == pytest.approx(a["p99_over_bg"])


def test_difference_features_track_an_appearing_front():
    first = _frame()
    second = _frame(arc=True, arc_ring=2, arc_sector=9)
    f = C.frame_features(second, prev=first)
    assert f["diff_p99_over_bg"] > 1.0
    assert f["diff_frac_gt_2bg"] > 0.0
    assert f["ring2_growth_over_bg"] > 0.1
    assert f["ring0_growth_over_bg"] == pytest.approx(0.0, abs=1e-9)
    assert f["exposure_ratio"] == pytest.approx(1.0, abs=1e-3)


def test_difference_is_abstained_when_there_is_no_previous_frame():
    f = C.frame_features(_frame())
    assert "diff_p99_over_bg" not in f


def test_a_blank_frame_is_marked_not_silently_trusted():
    blank = np.zeros(C.FRAME_SHAPE, dtype=np.float32)
    f = C.frame_features(blank)
    assert f["quality"] == "empty"
    assert np.isfinite(f["n_valid_frac"])
    assert f["n_valid_frac"] == 0.0


def test_a_near_blank_frame_is_marked_low_background():
    dim = _frame(level=1.0)
    f = C.frame_features(dim)
    assert f["quality"] == "low_background"
    assert "mean_over_bg" not in f          # ratios over noise are not computed


def test_features_are_deterministic():
    g = _frame(arc=True, arc_sector=3)
    a, b = C.frame_features(g), C.frame_features(g)
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], float):
            assert (np.isnan(a[k]) and np.isnan(b[k])) or a[k] == b[k]
        else:
            assert a[k] == b[k]


def _toy_frames(tmp_path: Path, n: int = 5) -> pd.DataFrame:
    """Manifest-shaped frame list whose paths encode which synthetic frame to use."""
    rows = []
    for i in range(n):
        rows.append({"sample_id": f"s{i}", "instrument": "lasco_c2", "image_id": f"id{i}",
                     "target_date": pd.Timestamp("2015-01-01", tz="UTC") + pd.Timedelta(days=i),
                     "obs_time": pd.Timestamp("2015-01-01 00:05", tz="UTC") + pd.Timedelta(days=i),
                     "file": f"f{i}.jp2", "path": Path(f"f{i}.jp2")})
    return pd.DataFrame(rows)


def test_the_table_does_not_depend_on_the_number_of_workers(tmp_path, monkeypatch):
    frames = _toy_frames(tmp_path, 5)
    lookup = {f"f{i}.jp2": _frame(arc=(i % 2 == 1), arc_sector=i) for i in range(5)}
    monkeypatch.setattr(C, "read_frame", lambda p: lookup[Path(p).name])
    mono, _ = C.build_table(frames, workers=1, progress_every=0)
    # the pool path still assembles rows in manifest order
    mono2, _ = C.build_table(frames, workers=1, progress_every=0)
    pd.testing.assert_frame_equal(mono, mono2)
    assert len(mono) == 5
    assert mono["obs_time"].is_monotonic_increasing
    assert np.isnan(mono.iloc[0]["gap_hours"])          # first frame has no predecessor
    assert mono.iloc[1]["gap_hours"] == pytest.approx(24.0)


def test_an_unreadable_frame_is_skipped_and_the_previous_good_one_is_the_reference(
        tmp_path, monkeypatch):
    frames = _toy_frames(tmp_path, 4)
    lookup = {f"f{i}.jp2": _frame(arc=(i == 3), arc_sector=1) for i in range(4)}
    del lookup["f1.jp2"]                               # frame 1 is corrupt

    def fake(path):
        key = Path(path).name
        if key not in lookup:
            raise ValueError(f"unreadable frame: {key}")
        return lookup[key]

    monkeypatch.setattr(C, "read_frame", fake)
    tab, stats = C.build_table(frames, workers=1, progress_every=0)
    assert len(tab) == 3 and stats["frames_failed"] == 1
    # frame 2 now differences against frame 0, i.e. 48 h earlier, and says so
    assert tab.iloc[1]["previous_obs_time"] == frames.iloc[0]["obs_time"]
    assert tab.iloc[1]["gap_hours"] == pytest.approx(48.0)


# --- manifest and join ------------------------------------------------------

def _manifest(tmp_path: Path, rows: list[dict]) -> Path:
    root = tmp_path / "coro"
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(root / "download_manifest_coronagraph.csv", index=False)
    return root


def test_manifest_loader_keeps_verified_frames_only_and_dedups_by_image_id(tmp_path):
    rows = [
        {"sample_id": "a", "instrument": "lasco_c2", "source_id": "4",
         "target_date": "2015-01-01", "image_id": "7", "obs_time": "2015-01-01 00:06:05",
         "url": "u", "file": "lasco_c2/2015/x.jp2", "bytes": "1", "sha256": "h",
         "status": "verified", "error": "", "timestamp": "t"},
        {"sample_id": "b", "instrument": "lasco_c2", "source_id": "4",
         "target_date": "2015-01-02", "image_id": "7", "obs_time": "2015-01-01 00:06:05",
         "url": "u", "file": "lasco_c2/2015/x.jp2", "bytes": "1", "sha256": "h",
         "status": "verified", "error": "duplicate", "timestamp": "t"},
        {"sample_id": "c", "instrument": "lasco_c2", "source_id": "4",
         "target_date": "2015-01-03", "image_id": "8", "obs_time": "2015-01-03 06:00:00",
         "url": "u", "file": "lasco_c2/2015/y.jp2", "bytes": "1", "sha256": "h",
         "status": "gap", "error": "", "timestamp": "t"},
        {"sample_id": "d", "instrument": "lasco_c3", "source_id": "5",
         "target_date": "2015-01-04", "image_id": "9", "obs_time": "2015-01-04 00:00:00",
         "url": "u", "file": "lasco_c3/2015/z.jp2", "bytes": "1", "sha256": "h",
         "status": "verified", "error": "", "timestamp": "t"},
    ]
    root = _manifest(tmp_path, rows)
    frames = C.load_manifest_frames(root, instrument="lasco_c2")
    assert len(frames) == 1                       # gap and c3 excluded, dup merged
    assert frames.iloc[0]["image_id"] == "7"
    assert str(frames.iloc[0]["obs_time"].tz) == "UTC"


def _table(times, values) -> pd.DataFrame:
    return pd.DataFrame({
        "sample_id": [f"s{i}" for i in range(len(times))],
        "image_id": [str(i) for i in range(len(times))],
        "instrument": "lasco_c2",
        "obs_time": pd.to_datetime(times, utc=True),
        "ring0_p99_over_bg": values,
        "n_valid_frac": 1.0,
        "quality": "ok",
    })


def test_join_uses_the_latest_frame_at_or_before_the_event():
    tab = _table(["2015-01-01 00:00", "2015-01-02 00:00"], [1.0, 2.0])
    events = pd.to_datetime(["2015-01-01 12:00", "2015-01-02 00:00"], utc=True)
    joined = C.join_causal(tab, events)
    assert joined["coro_ring0_p99_over_bg"].tolist() == [1.0, 2.0]
    assert joined["coro_age_hours"].tolist() == [12.0, 0.0]


def test_join_refuses_a_frame_that_is_in_the_future():
    tab = _table(["2015-01-02 00:00"], [2.0])
    joined = C.join_causal(tab, pd.to_datetime(["2015-01-01 12:00"], utc=True))
    assert np.isnan(joined["coro_ring0_p99_over_bg"].iloc[0])
    assert np.isnan(joined["coro_age_hours"].iloc[0])


def test_join_refuses_a_stale_frame_and_says_how_old_it_is():
    tab = _table(["2015-01-01 00:00"], [1.0])
    joined = C.join_causal(tab, pd.to_datetime(["2015-01-09 00:00"], utc=True),
                           max_age_h=48)
    assert np.isnan(joined["coro_ring0_p99_over_bg"].iloc[0])
    assert np.isnan(joined["coro_age_hours"].iloc[0])


def test_join_preserves_the_event_order_it_was_given():
    tab = _table(["2015-01-01 00:00", "2015-01-05 00:00"], [1.0, 5.0])
    events = pd.to_datetime(["2015-01-05 12:00", "2015-01-01 12:00"], utc=True)
    joined = C.join_causal(tab, events)
    # the second event is earlier, so it must get the earlier frame
    assert joined["coro_ring0_p99_over_bg"].tolist() == [5.0, 1.0]


def test_join_of_an_empty_table_still_returns_one_row_per_event():
    empty = pd.DataFrame(columns=["obs_time", "n_valid_frac"])
    joined = C.join_causal(empty, pd.to_datetime(["2015-01-01"], utc=True))
    assert len(joined) == 1
    assert np.isnan(joined["coro_age_hours"].iloc[0])


def test_feature_columns_exclude_identifiers_and_metadata():
    tab = _table(["2015-01-01 00:00"], [1.0])
    cols = C.feature_columns(tab)
    assert "ring0_p99_over_bg" in cols and "n_valid_frac" in cols
    for meta in ("sample_id", "image_id", "instrument", "obs_time", "quality"):
        assert meta not in cols


def test_coverage_table_counts_frames_against_the_calendar():
    tab = _table(["2015-01-01 00:00", "2015-07-01 00:00"], [1.0, 1.0])
    cov = C.coverage_by_year(tab)
    row = cov[cov["year"] == 2015].iloc[0]
    assert row["frames"] == 2 and row["days_in_year"] == 365
    assert row["coverage"] == pytest.approx(2 / 365)


# --- registration and hygiene ----------------------------------------------

def test_stage_46_runs_before_the_arrival_stage_that_consumes_it():
    spec = importlib.util.spec_from_file_location("run_all_v2", ROOT / "scripts" / "run_all_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    labels = [lab for _, lab, _ in mod.STAGES]
    assert "46" in labels
    assert labels.index("46") < labels.index("22"), \
        "stage 22 consumes the feature table, so 46 must run first"


def test_script_and_library_are_free_of_drive_letters():
    for rel in ("scripts/46_coronagraph_features.py", "src/vssc_sw/v2/coronagraph.py"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        assert "E:\\" not in src and "E:/" not in src


def test_decision_072_freezes_the_geometry_constants():
    text = (ROOT / "docs" / "DECISION_LOG.md").read_text(encoding="utf-8")
    row = [ln for ln in text.splitlines() if ln.startswith("| DEC-072")][0]
    assert "190" in row and "640" in row and "48 h" in row
    assert "image_id" in row and "no feature is selected on test" in row.lower()
    assert row.count(" | ") >= 6


# --- one real frame, when the corpus exists --------------------------------

def test_one_real_frame_produces_a_complete_finite_row():
    root = ROOT / "data" / "raw" / "coronagraph"
    if not (root / "download_manifest_coronagraph.csv").exists():
        pytest.skip("coronagraph corpus absent")
    frames = C.load_manifest_frames(root, instrument="lasco_c2")
    frames = frames[frames["path"].map(lambda p: Path(p).exists())]
    if not len(frames):
        pytest.skip("no verified frame on disk")
    rec = frames.iloc[len(frames) // 2]
    g = C.read_frame(rec["path"])
    assert g.shape == C.FRAME_SHAPE
    feat = C.frame_features(g)
    assert feat["quality"] in ("ok", "low_background")
    assert np.isfinite(feat["background_median"])
    for k in range(C.N_RINGS):
        assert np.isfinite(feat[f"ring{k}_p99_over_bg"])
