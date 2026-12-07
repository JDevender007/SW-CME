"""DEC-048: AIA images as a direct input - the parts that must not drift.

Three properties matter more than the score:

  * the image for a row is chosen causally, never from the future;
  * the two arms differ only in the convolutional branch, so the comparison is
    an ablation and not a comparison of two different experiments;
  * the bootstrap verdict says "significant" only when the interval excludes 0.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.v2 import aia_image as A  # noqa: E402


def _img_dates(n: int = 10) -> np.ndarray:
    return np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-01-01")
                     + np.timedelta64(n, "D"))


def test_image_choice_is_never_in_the_future():
    img = _img_dates(10)
    ts = pd.Series(pd.date_range("2020-01-06", periods=48, freq="h", tz="UTC"))
    speed = np.full(len(ts), 400.0)
    idx = A.causal_image_index(ts, speed, img)

    tau_days = A.AU_KM / 400.0 / 86400.0
    naive = pd.to_datetime(ts).dt.tz_convert("UTC").dt.tz_localize(None)
    target = naive.to_numpy("datetime64[ns]") - np.timedelta64(int(tau_days * 86400), "s")
    assert (idx >= 0).all()
    for i, j in enumerate(idx):
        chosen = pd.Timestamp(img[j])
        assert chosen <= pd.Timestamp(target[i])
        # and it is the *latest* such frame
        if j + 1 < len(img):
            assert pd.Timestamp(img[j + 1]) > pd.Timestamp(target[i])


def test_rows_before_the_first_frame_are_marked_missing():
    img = _img_dates(10)
    ts = pd.Series(pd.date_range("2020-01-01", periods=3, freq="h", tz="UTC"))
    idx = A.causal_image_index(ts, np.full(3, 400.0), img)
    assert (idx == -1).all()


def test_tolerance_is_enforced():
    img = np.array([np.datetime64("2020-01-01")])
    ts = pd.Series(pd.date_range("2020-02-01", periods=1, tz="UTC"))
    # 30 days after the only frame: outside the 7-day tolerance
    assert A.causal_image_index(ts, np.full(1, 400.0), img)[0] == -1


def test_missing_speed_falls_back_instead_of_failing():
    img = _img_dates(30)
    ts = pd.Series(pd.date_range("2020-01-20", periods=2, tz="UTC"))
    idx = A.causal_image_index(ts, np.array([np.nan, np.nan]), img)
    assert (idx >= 0).all()


def test_fusion_arm_has_more_parameters_than_the_tabular_arm():
    torch = pytest.importorskip("torch")
    tab = A.make_model("tabular", 64, torch)
    fus = A.make_model("fusion", 64, torch)
    n_tab = sum(p.numel() for p in tab.parameters())
    n_fus = sum(p.numel() for p in fus.parameters())
    assert n_fus > n_tab


def test_tabular_arm_ignores_the_image_tensor():
    torch = pytest.importorskip("torch")
    net = A.make_model("tabular", 8, torch)
    net.eval()                      # dropout off: the point is the image argument
    x = torch.zeros(4, 8)
    out_a = net(x, torch.zeros(4, 2, 64, 64))
    out_b = net(x, torch.ones(4, 2, 64, 64))
    assert torch.equal(out_a, out_b)
    assert out_a.shape == (4,)


def test_fusion_arm_does_use_the_image_tensor():
    torch = pytest.importorskip("torch")
    net = A.make_model("fusion", 8, torch)
    net.eval()
    x = torch.zeros(2, 8)
    out_a = net(x, torch.zeros(2, 2, 64, 64))
    out_b = net(x, torch.ones(2, 2, 64, 64))
    assert not torch.equal(out_a, out_b)


def test_window_contains_the_single_frame_and_only_older_ones():
    """DEC-050: the window is the single frame plus its predecessors, never later.

    A window that included a frame after the aligned instant would be look-ahead,
    which is the one thing the alignment rule exists to prevent.
    """
    img = _img_dates(10)
    ts = pd.Series(pd.date_range("2020-01-08", periods=6, freq="h", tz="UTC"))
    speed = np.full(len(ts), 400.0)

    single = A.causal_image_index(ts, speed, img)
    window = A.causal_window_index(ts, speed, img, k=3)

    assert window.shape == (len(ts), 3)
    assert (window[:, 0] == single).all()
    # strictly older, and never past the end of the corpus
    assert (window[:, 1] < window[:, 0]).all()
    assert (window[:, 2] < window[:, 1]).all()
    assert (window >= 0).all() and (window < len(img)).all()


def test_window_repeats_the_first_frame_rather_than_reaching_forward():
    img = _img_dates(10)
    ts = pd.Series(pd.date_range("2020-01-05 12:00", periods=1, tz="UTC"))
    # at 400 km/s the transit is ~4.33 d, so the aligned instant is 2020-01-01,
    # the first frame: there is nothing older to add to the window
    base = A.causal_image_index(ts, np.full(1, 400.0), img)
    assert base[0] == 0
    assert A.causal_window_index(ts, np.full(1, 400.0), img, k=3)[0].tolist() == [0, 0, 0]


def test_a_row_with_no_frame_is_missing_in_every_window_column():
    img = _img_dates(10)
    ts = pd.Series(pd.date_range("2020-01-01", periods=2, freq="h", tz="UTC"))
    w = A.causal_window_index(ts, np.full(2, 400.0), img, k=4)
    assert (w == -1).all()


def test_window_of_one_is_exactly_the_single_frame_rule():
    img = _img_dates(20)
    ts = pd.Series(pd.date_range("2020-01-10", periods=24, freq="h", tz="UTC"))
    speed = np.linspace(300.0, 700.0, len(ts))
    single = A.causal_image_index(ts, speed, img)
    one = A.causal_window_index(ts, speed, img, k=1)
    assert (one[:, 0] == single).all()


def test_stack_arm_has_the_same_parameters_as_the_single_frame_arm():
    """The window must add context, not capacity (DEC-050).

    If `fusion_stack` had more parameters, a win could be explained by the extra
    weights rather than by the extra frames, and the ablation would be confounded.
    """
    torch = pytest.importorskip("torch")
    fus = A.make_model("fusion", 64, torch)
    stack = A.make_model("fusion_stack", 64, torch)
    assert sum(p.numel() for p in stack.parameters()) == \
        sum(p.numel() for p in fus.parameters())


def test_stack_arm_pools_over_the_window_and_ignores_frame_order():
    torch = pytest.importorskip("torch")
    net = A.make_model("fusion_stack", 8, torch)
    net.eval()
    x = torch.zeros(2, 8)
    a = torch.randn(2, 3, 2, 64, 64)
    b = a.flip(1)                       # same frames, different order
    assert torch.allclose(net(x, a), net(x, b), atol=1e-6)
    assert net(x, a).shape == (2,)


def test_resolution_arm_has_the_same_parameters_as_the_64px_arm():
    """The resolution arm must add pixels, not capacity (DEC-052).

    If `fusion128` had more parameters, a win could be explained by the extra
    weights rather than by the finer pixels, and the ablation would be confounded
    for exactly the reason a larger branch would confound it.
    """
    torch = pytest.importorskip("torch")
    fus = A.make_model("fusion", 64, torch)
    hi = A.make_model("fusion128", 64, torch)
    assert sum(p.numel() for p in hi.parameters()) == \
        sum(p.numel() for p in fus.parameters())


def test_resolution_arm_builds_the_same_feature_map_at_twice_the_pixels():
    """stride 4 on 128x128 and stride 2 on 64x64 must both give a 32x32 map.

    Same first-layer weights, same map, same downstream shapes - only the pixel
    scale differs, which is what makes the stage-37 comparison a resolution
    ablation rather than a capacity one. The two input sizes are not
    interchangeable: feeding 64x64 to the stride-4 branch must fail, or the
    geometry claim is not being enforced by the model.
    """
    torch = pytest.importorskip("torch")
    lo = A.make_model("fusion", 8, torch)
    hi = A.make_model("fusion128", 8, torch)
    assert lo.img[0].stride == (2, 2) and hi.img[0].stride == (4, 4)
    assert hi.img[0].weight.shape == lo.img[0].weight.shape

    hi.eval()
    out = hi(torch.zeros(2, 8), torch.zeros(2, 2, 128, 128))
    assert out.shape == (2,)
    with pytest.raises(RuntimeError):
        hi(torch.zeros(2, 8), torch.zeros(2, 2, 64, 64))


def test_cache_resolution_is_the_pixels_argument(tmp_path):
    """Two resolutions must coexist as two files covering the same timestamps."""
    fits = pytest.importorskip("astropy.io.fits")
    data = tmp_path / "raw"
    for root in ("a", "b"):
        (data / root).mkdir(parents=True)
    arr = np.arange(256 * 256, dtype=np.float32).reshape(256, 256)
    for ch, root in ((193, "a"), (211, "b")):
        fits.HDUList([fits.PrimaryHDU(),
                      fits.ImageHDU(arr)]).writeto(
            data / root / f"AIA20200101_0000_{ch:04d}.fits")

    out = tmp_path / "c128.npz"
    made = A.build_cache({193: data / "a", 211: data / "b"}, out,
                         workers=1, pixels=128)
    assert made["n_frames"] == 1 and made["shape"] == [1, 2, 128, 128]
    dates, px = A.load_cache(out)
    assert len(dates) == 1 and px.shape == (1, 2, 128, 128)
    # the block mean of a constant-per-256-block image is that block's value
    assert float(px.min()) >= 0.0 and np.isfinite(px).all()


def test_bootstrap_is_silent_when_the_two_arms_are_identical():
    rng = np.random.default_rng(0)
    err = np.abs(rng.standard_normal(2000))
    b = A.block_bootstrap_delta(None, err, err.copy(), block=24, draws=500)
    assert b["delta_mae"] == pytest.approx(0.0)
    assert b["significant"] is False


def test_bootstrap_sees_a_clear_improvement():
    rng = np.random.default_rng(1)
    err_a = np.abs(rng.standard_normal(2000))
    err_b = err_a - 0.2
    b = A.block_bootstrap_delta(None, err_a, err_b, block=24, draws=500)
    assert b["delta_mae"] == pytest.approx(-0.2)
    assert b["ci95"][1] < 0
    assert b["significant"] is True


def test_metrics_are_the_usual_ones():
    y = np.array([1.0, 2.0, 3.0])
    assert A.mae(y, y) == 0.0
    assert A.r2(y, y) == pytest.approx(1.0)
    assert A.r2(y, np.full_like(y, y.mean())) == pytest.approx(0.0)


def _task(param, mae_tab, delta, favours):
    return {"param": param, "mae_tabular": mae_tab, "delta_mae": delta,
            "favours": favours}


def test_rule_keeps_a_parameter_only_on_two_repeated_wins():
    assert A._rule(2, 0) == "keep_image_input"
    assert A._rule(1, 0) == "no_significant_gain"
    assert A._rule(0, 2) == "reject_image_input"
    assert A._rule(1, 1) == "no_significant_gain"


def test_two_wins_and_two_losses_is_mixed_not_whichever_if_comes_first():
    assert A._rule(2, 2) == "mixed"
    assert A._rule(3, 2) == "mixed"


def test_material_floor_is_exclusive_and_scales_with_the_tabular_mae():
    # 0.6 % of 100 = 0.6 -> material; 0.4 % = 0.4 -> not
    per_task = {
        "a_1h": _task("a", 100.0, -0.6, "fusion"),
        "b_1h": _task("b", 100.0, -0.4, "fusion"),
        "c_1h": _task("c", 40.0, -0.4, "fusion"),   # 1.0 % -> material
    }
    A.classify(per_task, floor_pct=0.5)
    assert per_task["a_1h"]["material"] == "fusion"
    assert per_task["b_1h"]["material"] == "neither"
    assert per_task["c_1h"]["material"] == "fusion"
    assert per_task["a_1h"]["pct_delta"] == pytest.approx(-0.6)


def test_classify_reports_material_and_significance_separately():
    per_task = {
        "a_1h": _task("a", 100.0, -0.6, "fusion"),
        "a_3h": _task("a", 100.0, -0.7, "fusion"),
        "a_6h": _task("a", 100.0, -0.1, "fusion"),
        "b_1h": _task("b", 100.0, -0.01, "fusion"),
        "b_3h": _task("b", 100.0, +0.01, "tabular"),
    }
    d = A.classify(per_task, floor_pct=0.5)
    a = d["per_param"]["a"]
    # significance says keep (3 wins); materiality says keep too (2 of 3)
    assert a["verdict"] == "keep_image_input"
    assert a["material_wins"] == 2 and a["verdict_material"] == "keep_image_input"
    b = d["per_param"]["b"]
    # significance says no gain; materiality must not be called a gain either
    assert b["verdict"] == "no_significant_gain"
    assert b["material_wins"] == 0
    assert b["verdict_material"] == "no_material_effect"
    assert d["materiality"]["n_wins"] == 2
    assert d["materiality"]["n_losses"] == 0


def test_classify_calls_a_material_loss_a_loss():
    per_task = {
        "a_1h": _task("a", 100.0, +2.0, "tabular"),
        "a_3h": _task("a", 100.0, +1.0, "tabular"),
        "a_6h": _task("a", 100.0, +0.1, "neither"),
    }
    d = A.classify(per_task, floor_pct=0.5)
    assert d["per_param"]["a"]["verdict"] == "reject_image_input"
    assert d["per_param"]["a"]["verdict_material"] == "reject_image_input"
    assert d["materiality"]["max_loss_pct"] == pytest.approx(2.0)


def test_classify_counts_wins_for_arms_that_are_not_named_fusion():
    """DEC-049: stage 35 compares 6-hourly against daily, not fusion vs tabular.

    The rule must be told which arm is which; counting `favours == "fusion"`
    silently scores every 6-hourly win as zero.
    """
    per_task = {
        "a_1h": _task("a", 100.0, -2.0, "six_hourly"),
        "a_3h": _task("a", 100.0, -1.0, "six_hourly"),
        "a_6h": _task("a", 100.0, +0.1, "neither"),
        "b_1h": _task("b", 100.0, +2.0, "daily"),
        "b_3h": _task("b", 100.0, +1.0, "daily"),
        "b_6h": _task("b", 100.0, +0.1, "neither"),
    }
    d = A.classify(per_task, floor_pct=0.5, better="six_hourly", base="daily")
    assert d["per_param"]["a"]["material_wins"] == 2
    assert d["per_param"]["a"]["verdict_material"] == "keep_image_input"
    assert d["per_param"]["b"]["material_losses"] == 2
    assert d["per_param"]["b"]["verdict_material"] == "reject_image_input"
    assert d["materiality"]["n_wins"] == 2
    assert d["materiality"]["n_losses"] == 2
    assert d["materiality"]["tasks_wins"] == ["a_1h", "a_3h"]
    assert d["materiality"]["tasks_losses"] == ["b_1h", "b_3h"]


def test_six_hourly_timeline_selects_a_fresher_frame_than_the_daily_one():
    """DEC-049: the point of the finer corpus is that the frame can be later.

    One row, one speed, two timelines over the same days. The 6-hourly frame must
    still be at or before the target (causality) and strictly later than the
    daily frame (that is the effect the cadence stage measures).
    """
    target_ts = pd.Series(pd.date_range("2020-01-06T03:00", periods=1, tz="UTC"))
    speed = np.array([400.0])
    daily = np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-01-10"))
    six = np.arange(np.datetime64("2020-01-01T00"),
                    np.datetime64("2020-01-10T00"),
                    np.timedelta64(6, "h")).astype("datetime64[m]")

    i_d = A.causal_image_index(target_ts, speed, daily)[0]
    i_s = A.causal_image_index(target_ts, speed, six)[0]
    assert i_d >= 0 and i_s >= 0
    tau = pd.to_timedelta(A.AU_KM / 400.0 / 86400.0, unit="D")
    target = pd.Timestamp("2020-01-06T03:00", tz="UTC") - tau
    frame_d = pd.Timestamp(daily[i_d]).tz_localize("UTC")
    frame_s = pd.Timestamp(six[i_s]).tz_localize("UTC")
    assert frame_d <= target
    assert frame_s <= target
    assert frame_s > frame_d
    assert pd.Timestamp(six[i_s + 1]).tz_localize("UTC") > target


def test_discover_reads_the_hour_from_the_filename(tmp_path):
    for name in ("AIA20200101_0000_0193.fits", "AIA20200101_0600_0193.fits",
                 "AIA20200101_0600_0211.fits"):
        (tmp_path / name).write_bytes(b"")
    found = A._discover({193: tmp_path})
    stamps = sorted(str(t) for (t, ch) in found)
    assert stamps == ["2020-01-01T00:00", "2020-01-01T06:00"]
    assert all(ch == 193 for (_, ch) in found)


def _write_flat_fits(path: Path, value: float) -> None:
    fits = pytest.importorskip("astropy.io.fits")
    data = np.full((A.PIXELS, A.PIXELS), value, dtype=np.float32)
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data)]).writeto(path)


def test_cache_keeps_sub_daily_timestamps_and_reports_its_cadence(tmp_path):
    data = tmp_path / "raw"
    for root in ("a", "b"):
        (data / root).mkdir(parents=True)
    for hh, val in (("0600", 1.0), ("1200", 2.0)):
        _write_flat_fits(data / "a" / f"AIA20200101_{hh}_0193.fits", val)
        _write_flat_fits(data / "b" / f"AIA20200101_{hh}_0211.fits", 10 * val)
    out = tmp_path / "cache.npz"
    made = A.build_cache({193: data / "a", 211: data / "b"}, out)

    assert made["n_frames"] == 2
    assert made["cadence_hours"] == pytest.approx(6.0)
    dates, images = A.load_cache(out)
    assert dates.dtype == np.dtype("datetime64[m]")
    assert [str(d) for d in dates] == ["2020-01-01T06:00", "2020-01-01T12:00"]
    assert images.shape == (2, len(A.CHANNELS), A.PIXELS, A.PIXELS)


def test_a_timestamp_missing_one_channel_is_dropped_not_misaligned(tmp_path):
    data = tmp_path / "raw"
    for root in ("a", "b"):
        (data / root).mkdir(parents=True)
    _write_flat_fits(data / "a" / "AIA20200101_0600_0193.fits", 1.0)
    _write_flat_fits(data / "b" / "AIA20200101_0600_0211.fits", 10.0)
    # 12:00 has 193 only: pairing it with the 06:00 211 would be a silent lie
    _write_flat_fits(data / "a" / "AIA20200101_1200_0193.fits", 2.0)
    out = tmp_path / "cache.npz"
    made = A.build_cache({193: data / "a", 211: data / "b"}, out)
    assert made["n_frames"] == 1
    dates, _ = A.load_cache(out)
    assert [str(d) for d in dates] == ["2020-01-01T06:00"]


# ------------------------------------------------------------------ wide arm
# stage 41, DEC-060: `fusion_wide` exists to re-ask the content question with a
# branch that is deliberately *not* the same capacity as the one stages 34-40
# used, so the tests below pin both halves of that: it is wider, and it is
# wider in the branch alone.
def _img_geometry(net) -> list:
    """The branch's shape-determining modules, as comparable tuples."""
    return [(type(m).__name__, getattr(m, "kernel_size", None),
             getattr(m, "stride", None)) for m in net.img]


def _head_widths(net, torch) -> list:
    return [m.out_features for m in net.net
            if isinstance(m, torch.nn.Linear)]


def test_wide_arm_is_wider_in_the_branch_and_in_nothing_else():
    """The head keeps its depth and widths; only the branch grows (DEC-060).

    If the head had also been deepened or widened, `fusion_wide - fusion` would
    measure a re-architecture rather than branch capacity, and stage 41's
    capacity probe would not be interpretable as one thing.
    """
    torch = pytest.importorskip("torch")
    fus = A.make_model("fusion", 64, torch)
    wide = A.make_model("fusion_wide", 64, torch)

    n_fus = sum(p.numel() for p in fus.parameters())
    n_wide = sum(p.numel() for p in wide.parameters())
    b_fus = sum(p.numel() for p in fus.img.parameters())
    b_wide = sum(p.numel() for p in wide.img.parameters())
    assert (b_fus, n_fus) == (38288, 63121), "the narrow arm changed shape"
    assert (b_wide, n_wide) == (151328, 184353), (
        "the wide arm is not the geometry DEC-060 pre-registers")
    assert b_wide > b_fus and n_wide > n_fus

    # same convolutions, same strides, same pooling - only channel counts move
    assert _img_geometry(wide) == _img_geometry(fus)
    assert _head_widths(wide, torch) == _head_widths(fus, torch) == [128, 64, 1]
    # the head's first layer widens only because the embedding it absorbs does
    assert wide.net[0].in_features - fus.net[0].in_features == 64


def test_the_capacity_delta_does_not_depend_on_the_feature_count():
    """The widening is a property of the branch, not of `n_tab`.

    Both heads grow by one input unit per embedding unit, so the wide-minus-
    narrow gap must be identical whatever the tabular width is. A gap that moved
    with `n_tab` would mean the two arms differ in something other than capacity.
    """
    torch = pytest.importorskip("torch")
    gaps = set()
    for n_tab in (8, 64, 200):
        fus = A.make_model("fusion", n_tab, torch)
        wide = A.make_model("fusion_wide", n_tab, torch)
        gaps.add(sum(p.numel() for p in wide.parameters())
                 - sum(p.numel() for p in fus.parameters()))
    assert gaps == {121232}, f"the capacity gap varies with n_tab: {gaps}"


def test_wide_arm_is_registered_to_feed_and_does_read_the_frames():
    """Forgetting `fusion_wide` in the image-kind set would train it blind.

    `train_one` and `predict` decide whether to gather pixels from
    `IMAGE_KINDS`. That set is derived from `MODEL_KINDS`, so it cannot drift
    from the builder - but the point is asserted anyway, because a wide arm that
    quietly consumed no imagery would look exactly like a negative result.
    """
    torch = pytest.importorskip("torch")
    assert A.IMAGE_KINDS == tuple(k for k in A.MODEL_KINDS if k != "tabular")
    assert "fusion_wide" in A.IMAGE_KINDS

    net = A.make_model("fusion_wide", 8, torch)
    net.eval()                          # dropout off: the point is the argument
    x = torch.zeros(4, 8)
    assert not torch.equal(net(x, torch.zeros(4, 2, 64, 64)),
                           net(x, torch.ones(4, 2, 64, 64)))


def test_an_unregistered_kind_raises_before_a_fit_is_spent():
    """An unknown kind must fail loudly, not fall through to the narrow branch.

    Before `MODEL_KINDS` existed, any string that was not literally `tabular`
    built a `fusion`, so a typo would have produced a model of the wrong
    capacity and the stage's central measurement would have been wrong rather
    than missing.
    """
    torch = pytest.importorskip("torch")
    for bad in ("fusion_wide2", "FUSION", "tabular2", ""):
        with pytest.raises(ValueError):
            A.make_model(bad, 64, torch)


# ------------------------------------------------------------------ channels
# stage 43, DEC-066: `channels` threads through build_cache / make_model /
# train_one. The default must stay (193, 211) so stages 34-42 keep exactly the
# behaviour they were validated under, and a wider tuple may change the first
# convolution's input planes and nothing else - or a channel win would be a
# capacity win in disguise.


def test_the_default_channel_pair_is_untouched():
    assert A.CHANNELS == (193, 211)


def test_build_cache_stacks_requested_channels_in_order_and_gates_on_all(tmp_path):
    """Plane order follows `channels`, and one absent channel drops the stamp."""
    data = tmp_path / "raw"
    for root in ("a", "b", "c"):
        (data / root).mkdir(parents=True)
    # 06:00 has all three; 12:00 lacks 211 and must be dropped, not paired
    _write_flat_fits(data / "a" / "AIA20200101_0600_0094.fits", 1.0)
    _write_flat_fits(data / "b" / "AIA20200101_0600_0193.fits", 2.0)
    _write_flat_fits(data / "c" / "AIA20200101_0600_0211.fits", 3.0)
    _write_flat_fits(data / "a" / "AIA20200101_1200_0094.fits", 4.0)
    _write_flat_fits(data / "b" / "AIA20200101_1200_0193.fits", 5.0)
    roots = {94: data / "a", 193: data / "b", 211: data / "c"}
    out = tmp_path / "cache.npz"
    made = A.build_cache(roots, out, channels=(94, 193, 211))
    assert made["n_frames"] == 1
    assert made["channels"] == [94, 193, 211]
    with np.load(out) as z:
        assert list(z["channels"]) == [94, 193, 211]
        assert z["pixels"].shape == (1, 3, A.PIXELS, A.PIXELS)
    # plane i is channel i: log1p of each written constant, in request order
    _, px = A.load_cache(out)
    want = np.log1p(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    assert np.allclose(px[0].mean(axis=(1, 2)), want, atol=1e-3)


def test_custom_channels_change_only_the_first_convolution():
    """The DEC-066 capacity bound: five planes cost exactly 2,000 weights."""
    torch = pytest.importorskip("torch")
    ch7 = (94, 131, 171, 193, 211, 304, 335)
    fus2 = A.make_model("fusion", 64, torch)                # default pair
    fus7 = A.make_model("fusion", 64, torch, channels=ch7)
    assert fus2.img[0].in_channels == 2
    assert fus7.img[0].in_channels == 7
    n2 = sum(p.numel() for p in fus2.parameters())
    n7 = sum(p.numel() for p in fus7.parameters())
    assert n2 == 63121                      # the shape stage 34 validated
    assert n7 - n2 == 5 * 16 * 25 == 2000   # planes x filters x 5x5 kernel
    # the branch grows; geometry and head do not
    assert _img_geometry(fus7) == _img_geometry(fus2)
    assert _head_widths(fus7, torch) == _head_widths(fus2, torch) == [128, 64, 1]
    # the seven-plane branch reads seven planes and refuses two
    fus7.eval()
    out = fus7(torch.zeros(2, 64), torch.zeros(2, 7, 64, 64))
    assert out.shape == (2,)
    with pytest.raises(RuntimeError):
        fus7(torch.zeros(2, 64), torch.zeros(2, 2, 64, 64))


def test_train_one_feeds_the_fitted_net_the_requested_planes():
    """`channels` must reach the fitted net, or the stage would train blind."""
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    x_tab = rng.standard_normal((64, 8)).astype(np.float32)
    images = rng.random((5, 7, 64, 64)).astype(np.float32)
    idx = np.arange(64) % 5
    y = rng.standard_normal(64)
    tr, va, te = np.arange(40), np.arange(40, 52), np.arange(52, 64)
    ch7 = (94, 131, 171, 193, 211, 304, 335)
    net, stats = A.train_one("fusion", x_tab, idx, images, y, tr, va, seed=0,
                             max_epochs=1, batch=32, channels=ch7)
    assert net.img[0].in_channels == 7
    pred = A.predict("fusion", net, x_tab, idx, images, te, stats, batch=16)
    assert pred.shape == (12,)
    # the default path still builds the two-plane branch
    net2, _ = A.train_one("fusion", x_tab, idx, images[:, :2], y, tr, va,
                          seed=0, max_epochs=1, batch=32)
    assert net2.img[0].in_channels == 2
