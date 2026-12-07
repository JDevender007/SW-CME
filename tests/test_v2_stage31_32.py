"""Contract tests for stage 31 (CDAW<->DONKI cross-check, DEC-041) and
stage 32 (deep sequence models, DEC-040).

Cheap by design: they check the causal, arithmetic and provenance properties
the two stages rely on, not the fitted numbers (those live in `results/` and
are covered by the claim ledger).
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

RES31 = ROOT / "results" / "exp_18_cdaw_donki"
RES32 = ROOT / "results" / "exp_19_deep"


def _decision(row_id: str) -> str:
    for ln in (ROOT / "docs" / "DECISION_LOG.md").read_text(
            encoding="utf-8").splitlines():
        if ln.startswith(f"| {row_id} |"):
            return ln
    raise AssertionError(f"{row_id} missing from docs/DECISION_LOG.md")


def _mk_cdaw(rows):
    return pd.DataFrame(rows, columns=["cme_id", "observation_time",
                                        "linear_speed_kms", "is_halo",
                                        "width_deg"])


def _mk_donki(rows):
    return pd.DataFrame(rows, columns=["activityID", "start_time", "speed",
                                       "half_angle", "type", "isMostAccurate"])


# --------------------------------------------------------------------- stage 31


def test_crosscheck_matching_is_one_to_one_and_within_tolerance():
    from vssc_sw.v2 import crosscheck as X

    cdaw = _prep_cdaw(_mk_cdaw([("c1", "2020-01-01T00:00:00Z", 400.0, False, 30.0),
                                ("c2", "2020-01-02T00:00:00Z", 600.0, True, 360.0),
                                ("c3", "2020-01-03T12:00:00Z", 500.0, False, 40.0)]))
    donki = _prep_donki(_mk_donki([("d1", "2020-01-01T01:00:00Z", 410.0, 25.0, "C", True),
                                   ("d2", "2020-01-02T00:30:00Z", 620.0, 70.0, "H", True),
                                   ("d3", "2020-01-05T00:00:00Z", 700.0, 10.0, "C", True)]))
    m = X.greedy_match(cdaw, donki, X.PRIMARY_TOL_H)
    assert len(m) == 2
    assert m["cdaw_id"].is_unique and m["donki_id"].is_unique
    assert (m["dt_h"].abs() <= X.PRIMARY_TOL_H + 1e-9).all()
    # d3 is 48 h away -> never matched; c2 matched the 30-minute candidate
    assert set(m["donki_id"]) == {"d1", "d2"}
    assert set(m["cdaw_id"]) == {"c1", "c2"}          # c3 has no DONKI partner
    assert float(m.loc[m["cdaw_id"] == "c2", "dt_h"].iloc[0]) == pytest.approx(-0.5)


def test_crosscheck_closest_pair_wins_regardless_of_row_order():
    """Greedy by |dt| (DEC-041(c)), ties broken by activityID -- never by the
    order the rows arrive in."""
    from vssc_sw.v2 import crosscheck as X

    # contention for one DONKI record: the closer CDAW row wins even though
    # the other one appears first in the file
    cdaw = _prep_cdaw(_mk_cdaw([("c1", "2020-06-01T00:00:00Z", 500.0, False, 30.0),
                                ("c2", "2020-06-01T00:04:00Z", 500.0, False, 30.0)]))
    d1 = _mk_donki([("d1", "2020-06-01T00:05:00Z", 500.0, 20.0, "C", True)])
    m = X.greedy_match(cdaw, _prep_donki(d1), X.PRIMARY_TOL_H)
    assert m["cdaw_id"].tolist() == ["c2"]          # 1 min beats 5 min

    # identical DONKI start times: the tie is resolved by activityID, and
    # reversing the input rows cannot change the pairing
    donki = _mk_donki([("d2", "2020-06-01T00:05:00Z", 500.0, 20.0, "C", True),
                       ("d1", "2020-06-01T00:05:00Z", 500.0, 20.0, "C", True)])
    a = X.greedy_match(cdaw, _prep_donki(donki), X.PRIMARY_TOL_H)
    b = X.greedy_match(cdaw, _prep_donki(donki.iloc[::-1]), X.PRIMARY_TOL_H)
    assert a["cdaw_id"].is_unique and a["donki_id"].is_unique
    assert dict(zip(a["cdaw_id"], a["donki_id"], strict=True)) == {"c2": "d1", "c1": "d2"}
    assert dict(zip(b["cdaw_id"], b["donki_id"], strict=True)) == dict(
        zip(a["cdaw_id"], a["donki_id"], strict=True))


def test_cohen_kappa_and_halo_table_match_manual_arithmetic():
    from vssc_sw.v2 import crosscheck as X

    # tp=2, fp=1, fn=1, tn=6
    po = (2 + 6) / 10
    pe = (3 * 3 + 7 * 7) / 100.0
    assert X.cohen_kappa(2, 1, 1, 6) == pytest.approx((po - pe) / (1 - pe))
    # perfect agreement => kappa 1; chance-level agreement => kappa 0
    assert X.cohen_kappa(5, 0, 0, 5) == pytest.approx(1.0)
    assert X.cohen_kappa(0, 0, 0, 0) != X.cohen_kappa(0, 0, 0, 0)  # NaN, not a lie

    matched = pd.DataFrame({
        "cdaw_is_halo": [True, True, False, False],
        "donki_half_angle": [61.0, 30.0, 75.0, 40.0],
        "cdaw_speed": [500.0, 400.0, 600.0, 300.0],
        "donki_speed": [520.0, 480.0, 640.0, 500.0],
    })
    h60 = X.halo_table(matched, 60.0)
    # row0 halo+>=60 -> tp; row1 halo+<60 -> fn; row2 not halo+>=60 -> fp; row3 -> tn
    assert (h60["tp"], h60["fn"], h60["fp"], h60["tn"]) == (1, 1, 1, 1)
    assert h60["agreement"] == pytest.approx(0.5)
    assert h60["n"] == 4
    h90 = X.halo_table(matched, 90.0)
    assert h90["tp"] == 0 and h90["fp"] == 0     # nothing reaches 90 degrees

    sp = X.speed_agreement(matched)
    assert sp["n"] == 4
    # |dv| = 20, 80, 40, 200 -> median 60
    assert sp["median_abs_diff_kms"] == pytest.approx(60.0)
    assert 0.0 <= sp["frac_within_20pct"] <= 1.0


def _prep_cdaw(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["observation_time"] = pd.to_datetime(df["observation_time"], utc=True)
    return df.sort_values("observation_time").reset_index(drop=True)


def _prep_donki(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["start_time"] = pd.to_datetime(df["start_time"], utc=True)
    return df.sort_values("start_time").reset_index(drop=True)


def test_window_filter_keeps_only_the_pre_registered_dates():
    from vssc_sw.v2 import crosscheck as X

    df = pd.DataFrame({"cme_id": ["a", "b", "c"],
                       "observation_time": ["2009-12-31T23:00:00Z",
                                            "2010-01-01T00:00:00Z",
                                            "2026-01-11T00:00:00Z"],
                       "linear_speed_kms": [1.0, 2.0, 3.0],
                       "is_halo": [False, False, False],
                       "width_deg": [1.0, 1.0, 1.0]})
    t = pd.to_datetime(df["observation_time"], utc=True)
    inside = (t >= X.WINDOW_START) & (t <= X.WINDOW_END)
    assert inside.tolist() == [False, True, False]
    assert str(X.WINDOW_START.date()) == "2010-01-01"
    assert str(X.WINDOW_END.date()) == "2026-01-10"


def test_crosscheck_artifacts_are_constrained_and_key_free():
    """Artefacts exist, are internally consistent, and leak no API key."""
    f = RES31 / "crosscheck.json"
    if not f.exists():
        pytest.skip("stage 31 not run")
    x = json.loads(f.read_text(encoding="utf-8"))
    c = x["counts"]
    assert c["matched"] + c["cdaw_only"] == c["cdaw"]
    assert c["matched"] + c["donki_only"] == c["donki"]
    assert 0.0 <= c["jaccard"] <= 1.0
    # every pre-registered sensitivity tolerance is reported, whatever the result
    assert sorted(s["tol_h"] for s in x["sensitivity"]) == [1.0, 6.0, 12.0]
    assert x["design"]["decision"] == "DEC-041"

    m = pd.read_csv(RES31 / "matched_pairs.csv")
    assert m["cdaw_id"].is_unique and m["donki_id"].is_unique
    assert (m["dt_h"].abs() <= x["design"]["primary_tolerance_h"] + 1e-9).all()

    # the NASA key must never appear in any artefact of this stage
    for p in list(RES31.iterdir()):
        if p.is_file():
            blob = p.read_bytes()
            assert b"api_key" not in blob.lower(), p.name
            assert b"NASA_API_KEY" not in blob, p.name


def test_crosscheck_greedy_prefers_closest_pairs_over_order_of_arrival():
    from vssc_sw.v2 import crosscheck as X

    # c1 is 0.1 h from d1 and 5 h from d2; d2 also sits 0.2 h from c2. A greedy
    # pass sorted by |dt| must give c1->d1 and c2->d2, never c1->d2.
    cdaw = _prep_cdaw(_mk_cdaw([("c1", "2020-03-01T00:00:00Z", 400.0, False, 30.0),
                                ("c2", "2020-03-02T00:00:00Z", 400.0, False, 30.0)]))
    donki = _prep_donki(_mk_donki([
        ("d2", "2020-03-02T00:20:00Z", 400.0, 20.0, "C", True),
        ("d1", "2020-03-01T00:06:00Z", 400.0, 20.0, "C", True)]))
    m = X.greedy_match(cdaw, donki, X.PRIMARY_TOL_H)
    assert dict(zip(m["cdaw_id"], m["donki_id"], strict=True)) == {"c1": "d1", "c2": "d2"}


# --------------------------------------------------------------------- stage 32


def test_deep_config_matches_the_pre_registered_dec_040_row():
    from vssc_sw.v2 import deep as D

    row = _decision("DEC-040")
    # every pre-registered number must appear verbatim in the decision row ...
    for needle in ("L = 24", "64 causal features", "hidden 64", "2 layers",
                   "dropout 0.1", "Adam lr 1e-3", "batch 256", "max 50 epochs",
                   "patience 5", "seeds 7 and 2024", "block 24 h, 500 resamples, "
                   "seed 42"):
        assert needle in row, f"DEC-040 no longer states {needle!r}"
    # ... and exactly match what the code froze
    assert D.CONFIG["lookback"] == 24
    assert D.CONFIG["hidden"] == 64
    assert D.CONFIG["layers"] == 2
    assert D.CONFIG["dropout"] == 0.1
    assert D.CONFIG["lr"] == 1e-3
    assert D.CONFIG["batch"] == 256
    assert D.CONFIG["max_epochs"] == 50
    assert D.CONFIG["patience"] == 5
    # DEC-040 froze four; DEC-069 added cnn_lstm as the fifth under the same
    # protocol (the prompt's section 4 requires it) - order preserved
    assert D.ARCHS == ("gru", "lstm", "tcn", "transformer", "cnn_lstm")
    assert D.SEEDS == (42, 7, 2024)
    # and the pre-registered claim rule is the one implemented
    assert "eval.block_bootstrap_ci" in row


def test_deep_window_mask_is_causal_and_rejects_non_hourly_rows():
    from vssc_sw.v2 import deep as D

    ts = pd.Series(pd.date_range("2020-01-01", periods=40, freq="h",
                                 tz="UTC").delete([15]))
    m = D.hourly_window_mask(ts, 4)
    assert m[:3].sum() == 0          # first L-1 rows have no full window
    assert m[3]                      # fully before the gap: valid
    assert m[14] and not m[15] and not m[16] and not m[17]
    assert m[18]                     # first window entirely after the gap

    # causality: timestamps at or after row 20 cannot change the mask of row 10
    ts2 = pd.concat([ts.iloc[:20],
                     pd.Series(pd.DatetimeIndex(ts.iloc[20:])
                               + pd.DateOffset(hours=2),
                               index=ts.index[20:])], ignore_index=True)
    m2 = D.hourly_window_mask(ts2, 4)
    assert m[:20].tolist() == m2[:20].tolist()


def test_assemble_arm_windows_never_cross_a_split_or_see_the_future():
    from vssc_sw.v2 import deep as D

    n = 60
    base = pd.DataFrame({"timestamp_utc": pd.date_range("2020-01-01", periods=n,
                                                        freq="h", tz="UTC"),
                         "f1": np.arange(n, dtype=float),
                         "f2": np.arange(n, dtype=float) * 0.5})
    frames = {"train": base.iloc[:40].reset_index(drop=True),
              "val": base.iloc[40:50].reset_index(drop=True),
              "test": base.iloc[50:].reset_index(drop=True)}
    a = D.assemble_arm(frames, ["f1", "f2"], lookback=4)

    # the first L-1 rows of every split are dropped, so every window starts
    # inside its own split
    for s, df in frames.items():
        first = pd.Timestamp(a[s]["ts"][0]).tz_localize("UTC")
        allowed = df["timestamp_utc"].iloc[3]
        assert first == allowed
        assert a[s]["X"].shape[1] == 4 and a[s]["X"].shape[2] == 2

    # touching the test split must not move train or val by a single value
    mod = frames["test"].copy()
    mod.loc[5, "f1"] = 99999.0
    b = D.assemble_arm({**frames, "test": mod}, ["f1", "f2"], lookback=4)
    assert np.allclose(a["train"]["X"], b["train"]["X"])
    assert np.allclose(a["val"]["X"], b["val"]["X"])

    # window content and train-only scaling: row 30 (2020-01-02T06:00) uses
    # rows 27..30, standardised with train statistics only
    i = int(np.flatnonzero(a["train"]["ts"]
                            == np.datetime64("2020-01-02T06:00", "ns"))[0])
    tr = frames["train"]["f1"].to_numpy()
    assert np.allclose(a["train"]["X"][i][:, 0],
                       (np.arange(27, 31) - tr.mean()) / tr.std())

    # imputation: a NaN in the training split never reaches the tensor
    mod2 = frames["train"].copy()
    mod2.loc[5, "f1"] = np.nan
    c = D.assemble_arm({**frames, "train": mod2}, ["f1", "f2"], lookback=4)
    assert np.isfinite(c["train"]["X"]).all()


def test_deep_architectures_build_and_backprop():
    torch = pytest.importorskip("torch", reason="deep stage needs pytorch (DEC-040)")

    from vssc_sw.v2 import deep as D

    for arch in D.ARCHS:
        net = D.make_net(arch, 5)
        y = net(torch.randn(3, D.CONFIG["lookback"], 5))
        assert y.shape == (3,)
        y.sum().backward()


def test_deep_training_never_receives_test_data_and_stops_on_validation():
    import inspect

    from vssc_sw.v2 import deep as D

    sig = inspect.signature(D.train_one)
    assert set(sig.parameters) == {"arch", "Xtr", "ytr", "Xva", "yva", "seed"}
    assert "test" not in sig.parameters
    # the pre-registered stop rule is validation MAE with the stated patience
    src = inspect.getsource(D.train_one)
    assert "yva - pv" in src or "np.abs(yva - pv)" in src
    assert 'CONFIG["patience"]' in src
    assert D.CONFIG["patience"] == 5 and D.CONFIG["max_epochs"] == 50
    # ... and the MAE must be formed AFTER the train scaler is inverted:
    # scoring the standardized output against a raw target measures nothing
    # but the target's own scale (regression test for the DEC-040 bug).
    assert "invert_target" in src


def test_deep_scores_are_in_target_units_not_the_scaler():
    """A train target with mean ~421 must not be scored as MAE ~421.

    The bug this guards: the network outputs a z-scored target; comparing it
    with the unscaled validation target yields MAE ~= mean|y| for every
    architecture, epoch and seed -- indistinguishable numbers that would have
    silently entered the claim ledger.

    Skips without torch, like the other deep tests: CI installs the Tier-1
    requirements only (DEC-040), so a hard import here would fail the build on
    a torch-less host instead of skipping.
    """
    pytest.importorskip("torch", reason="deep stage needs pytorch (DEC-040)")

    from vssc_sw.v2 import deep as D

    rng = np.random.default_rng(0)
    L = D.CONFIG["lookback"]
    n, m = 512, 256
    Xtr = rng.normal(size=(n, L, 3)).astype(np.float32)
    ytr = 421.0 + 50.0 * Xtr[:, -1, 0]
    Xva = rng.normal(size=(m, L, 3)).astype(np.float32)
    yva = 421.0 + 50.0 * Xva[:, -1, 0]

    _, hist, _ = D.train_one("tcn", Xtr, ytr, Xva, yva, seed=42)
    raw_level = float(np.mean(np.abs(yva)))          # the buggy score's value
    assert hist["best_val_mae"] < 0.5 * raw_level
    # the scaler itself is train-only and round-trips exactly
    mean, std = float(np.mean(ytr)), float(np.std(ytr))
    z = (ytr - mean) / std
    assert np.allclose(D.invert_target(z, mean, std), ytr)


def test_stage_32_inverts_the_scaler_before_any_metric():
    import inspect

    from vssc_sw.v2 import deep as D

    src = Path(ROOT / "scripts" / "32_deep_models_v2.py").read_text(
        encoding="utf-8")
    assert "D.invert_target" in src
    # the real module must expose the inversion the script text claims to call
    assert callable(D.invert_target)
    # a fit record must carry the scaler it was scored with, so a re-run can
    # tell valid fits from ones written before the scaler was persisted
    import importlib.util as iu
    spec = iu.spec_from_file_location(
        "stage32", ROOT / "scripts" / "32_deep_models_v2.py")
    fn = iu.module_from_spec(spec)
    spec.loader.exec_module(fn)
    body = inspect.getsource(fn.Stage.ensure_fit)
    assert '"target_mean"' in body and '"target_std"' in body
    assert "stale fit" in body
    assert "D.invert_target" in body
    # no metric may be computed from a non-inverted prediction
    assert "E.metrics(sub[split][\"y\"], p)" in body


def test_deep_claims_and_figure_titles_are_written_from_the_counts():
    """No sentence may assert an outcome that the artefact does not state.

    Both the ledger rows and the figure title used to hardcode "the trees
    keep the lead" / "do not beat", which would have been a fabricated claim
    the moment the deep models won.
    """
    rep = (ROOT / "scripts" / "21_reports_v2.py").read_text(encoding="utf-8")
    assert "if win == 0" in rep and "if win == n" in rep
    assert "if mmw == 0" in rep and "if mmw == nh" in rep
    fig = (ROOT / "scripts" / "20_figures_v2.py").read_text(encoding="utf-8")
    assert "the trees keep the lead" in fig
    assert "wins == 0" in fig and "wins == len(t)" in fig
    # the counts they are derived from are the stage-32 summary's own gates
    assert "deep_beats_tree" in rep and "multimodal_better" in rep


def test_fig20_renders_from_a_decoy_table_not_the_real_results(tmp_path,
                                                                monkeypatch):
    """fig20 must execute end-to-end (PNG+PDF+CSV) before the real run exists.

    The synthetic table lives in ``tmp_path`` and is never written into
    ``results/``: planting a decoy artefact where stage 32 writes its real one
    would be indistinguishable from fabricated data.
    """
    import importlib.util as iu

    spec = iu.spec_from_file_location("figs_mod",
                                      ROOT / "scripts" / "20_figures_v2.py")
    m = iu.module_from_spec(spec)
    spec.loader.exec_module(m)

    (tmp_path / "exp_19_deep").mkdir()
    rows = []
    for p in m.PARAMS:
        for h in m.HORIZONS_T1:
            for seed in (42, 7, 2024):
                rows.append({"comparison": "deep_vs_tree", "param": p,
                                 "horizon_h": h, "arch": "tcn", "tree_model": "xgboost",
                                 "seed": seed, "n_test": 100, "mae_deep": 1.0,
                                 "mae_tree": 1.1, "mae_persistence": 2.0,
                                 "skill_vs_persistence": 0.5, "delta_mae": -0.1,
                                 "ci_low": -0.2, "ci_high": 0.0, "significant": True})
    for h in m.HORIZONS_T1:
        for seed in (42, 7, 2024):
            rows.append({"comparison": "multimodal_vs_base",
                             "param": "flow_speed_kms", "horizon_h": h, "arch": "tcn",
                             "tree_model": "", "seed": seed, "n_test": 100, "mae_deep": 1.0,
                             "mae_tree": 1.1, "mae_persistence": float("nan"),
                             "skill_vs_persistence": float("nan"),
                             "delta_mae": -0.1, "ci_low": -0.2, "ci_high": 0.0,
                             "significant": False})
    pd.DataFrame(rows).to_csv(tmp_path / "exp_19_deep" / "deep_comparisons.csv",
                              index=False)

    monkeypatch.setattr(m, "paths",
                        lambda: {"results": tmp_path, "figures": tmp_path})
    out = m.fig_deep_comparison(tmp_path / "figs")
    assert out["name"] == "fig20_deep"
    assert Path(out["png"]).exists() and Path(out["png"]).suffix == ".png"
    assert Path(out["pdf"]).exists() and Path(out["pdf"]).suffix == ".pdf"
    assert Path(out["data"]).exists() and Path(out["data"]).suffix == ".csv"
    # the decoy never lands anywhere stage 32 or the real stage 20 read
    assert "results/exp_19_deep" not in str(out["png"])
    import matplotlib.pyplot as plt
    plt.close("all")


def test_all_seed_gate_refuses_an_incomplete_seed_set():
    """DEC-040(e) requires ALL three seeds; ``all([])`` is vacuously true.

    A task that lost a seed must not be able to collect a win from the two
    seeds that survived.
    """
    import importlib.util as iu

    spec = iu.spec_from_file_location(
        "stage32m", ROOT / "scripts" / "32_deep_models_v2.py")
    m = iu.module_from_spec(spec)
    spec.loader.exec_module(m)

    def row(seed, lo, hi):
        return {"seed": seed, "ci_low": lo, "ci_high": hi}

    win = [row(s, -0.2, -0.1) for s in (42, 7, 2024)]
    assert m.claim_rule(win) == "deep_better"
    assert m.claim_rule(win[:1]) == "incomplete_seeds"
    assert m.claim_rule(win[:2]) == "incomplete_seeds"
    assert m.claim_rule([]) == "incomplete_seeds"
    # a seed pointing the other way blocks the claim even at 3/3 rows
    assert m.claim_rule(win[:2] + [row(2024, 0.0, 0.2)]) == "not_significant"
    assert m.claim_rule([row(s, 0.1, 0.2) for s in (42, 7, 2024)]
                        ) == "reference_better"
    # a duplicated seed is not three seeds
    assert m.claim_rule(win[:2] + [win[0]]) == "incomplete_seeds"


def test_deep_artifacts_respect_the_chronological_split():
    if not (RES32 / "deep_summary.json").exists():
        pytest.skip("stage 32 not run")
    s = json.loads((RES32 / "deep_summary.json").read_text(encoding="utf-8"))
    assert s["design"]["decision"] == "DEC-040"
    assert s["counts"]["tasks"] == 20
    assert "500 resamples" in s["design"]["significance"]
    assert "all seeds" in s["design"]["significance"]

    # predictions are gitignored binaries; on a fresh checkout they are simply
    # not there, which is not a failure of this test -- but when they ARE
    # present they must respect the chronological split
    pred_dir = ROOT / "results" / "predictions" / "v2" / "deep"
    if not pred_dir.exists():
        pytest.skip("deep test predictions not versioned; run stage 32 locally")
    files = sorted(pred_dir.glob("*_test.parquet"))
    assert files, "no deep test predictions written"
    for p in files[:3]:
        d = pd.read_parquet(p, columns=["timestamp"])
        ts = pd.to_datetime(d["timestamp"], utc=True)
        # test predictions only exist inside the test split
        assert ts.min() >= pd.Timestamp("2020-01-01", tz="UTC"), p.name
        assert ts.max() <= pd.Timestamp("2026-01-11", tz="UTC"), p.name
        assert ts.is_monotonic_increasing


def test_stage_registration_is_before_the_consuming_stages():
    src = (ROOT / "scripts" / "run_all_v2.py").read_text(encoding="utf-8")
    order = re.findall(r'\((\d+(?:\.\d+)?),\s*"([^"]+)"', src)
    labels = [lbl for _, lbl in order]
    assert "31" in labels and "32" in labels
    # figures and reports consume both stages' artefacts, so they must follow
    assert labels.index("31") < labels.index("20")
    assert labels.index("32") < labels.index("20")
    assert labels.index("20") < labels.index("21")
    assert labels.index("21") < labels.index("27")
