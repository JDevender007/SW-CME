"""Contract tests for stage 45 (DEC-069): CNN-LSTM as the fifth deep family.

Cheap by design: the architecture is built and back-propagated once, the
selection/counterfactual arithmetic is exercised on synthetic validation
records, and the registration in the orchestrator is asserted. The fitted
numbers live in `results/exp_32_cnn_lstm/cnn_lstm.json`.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load_stage45():
    spec = importlib.util.spec_from_file_location(
        "vssc_stage45", ROOT / "scripts" / "45_cnn_lstm.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cnn_lstm_is_the_fifth_architecture_under_frozen_constants():
    from vssc_sw.v2 import deep as D

    # DEC-040's four keep their order; CNN-LSTM is appended, never inserted
    assert D.ARCHS[:4] == ("gru", "lstm", "tcn", "transformer")
    assert D.ARCHS[4] == "cnn_lstm" and len(D.ARCHS) == 5
    # the two DEC-069 constants are the ones pre-registered in the decision row
    assert D.CONFIG["cnn_kernel"] == 3
    assert D.CONFIG["cnn_channels"] == 64
    # nothing else in the frozen DEC-040 block moved
    assert D.CONFIG["lookback"] == 24 and D.CONFIG["hidden"] == 64
    assert D.CONFIG["layers"] == 2 and D.CONFIG["dropout"] == 0.1
    assert D.CONFIG["lr"] == 1e-3 and D.CONFIG["batch"] == 256
    assert D.CONFIG["max_epochs"] == 50 and D.CONFIG["patience"] == 5


def test_cnn_lstm_builds_backprops_and_pads_only_to_the_left():
    torch = pytest.importorskip("torch", reason="deep stage needs pytorch (DEC-040)")

    from vssc_sw.v2 import deep as D

    net = D.make_net("cnn_lstm", 5)
    x = torch.randn(3, D.CONFIG["lookback"], 5)
    y = net(x)
    assert y.shape == (3,)
    y.sum().backward()
    # the conv must be marked unsafe exactly like the other cuDNN RNN arms:
    # the same teardown crash applies to the LSTM inside this net
    assert net._cudnn_unsafe is True

    # causality of the front-end: left padding only, so position t reads inputs
    # at or before t, and the sequence length is preserved for the LSTM
    import inspect
    src = inspect.getsource(D.make_net)
    assert "(self.k - 1, 0)" in src
    assert "(0, self.k - 1)" not in src


def test_unknown_architecture_is_still_rejected():
    from vssc_sw.v2 import deep as D

    with pytest.raises(ValueError, match="unknown architecture"):
        D.make_net("cnn_transformer", 5)


def test_counterfactual_ignores_the_new_family():
    m = _load_stage45()

    scores = {"gru": 7.0, "lstm": 6.5, "tcn": 8.0, "transformer": 7.5,
              "cnn_lstm": 5.0}          # cnn_lstm would win outright
    cf = m.counterfactual(scores)
    assert cf["arch"] == "lstm" and cf["val_mae"] == 6.5
    # rank of cnn_lstm among five is 1; the legacy best is still second overall
    assert m._rank(scores["cnn_lstm"], scores) == 1
    assert m._rank(scores["lstm"], scores) == 2
    assert m._rank(scores["tcn"], scores) == 5

    # when the legacy family wins anyway, the counterfactual agrees with it
    scores2 = {"gru": 6.0, "lstm": 6.5, "tcn": 8.0, "transformer": 7.5,
               "cnn_lstm": 9.0}
    assert m.counterfactual(scores2)["arch"] == "gru"
    assert m._rank(scores2["cnn_lstm"], scores2) == 5


def _selections() -> dict:
    return {
        "flow_speed_kms_1h": {"arch": "cnn_lstm", "val_mae": 5.0,
                              "all": {"gru": 7.0, "lstm": 6.5, "tcn": 8.0,
                                      "transformer": 7.5, "cnn_lstm": 5.0}},
        "flow_speed_kms_3h": {"arch": "gru", "val_mae": 13.0,
                              "all": {"gru": 13.0, "lstm": 13.4, "tcn": 13.9,
                                      "transformer": 13.2, "cnn_lstm": 13.6}},
        # four-arch-only record (a fit that was never re-run): must be skipped
        "proton_density_cm3_1h": {"arch": "gru", "val_mae": 1.0,
                                  "all": {"gru": 1.0, "lstm": 1.1}},
    }


def test_score_block_counts_wins_and_counterfactual_changes():
    m = _load_stage45()

    rows, counts = m.score_block(_selections())
    assert counts == {"tasks": 2, "cnn_lstm_selected": 1,
                      "selections_changed": 1}
    assert [r["task"] for r in rows] == ["flow_speed_kms_1h",
                                         "flow_speed_kms_3h"]
    won, lost = rows
    assert won["selected_5arch"] == "cnn_lstm"
    assert won["selected_4arch"] == "lstm" and won["selection_changed"]
    assert won["cnn_lstm_rank_of_5"] == 1
    # the legacy winner still takes the task when cnn_lstm is second
    assert lost["selected_5arch"] == "gru"
    assert lost["selected_4arch"] == "gru" and not lost["selection_changed"]
    assert lost["cnn_lstm_rank_of_5"] == 4
    assert lost["val_mae_all"]["cnn_lstm"] == 13.6


def test_markdown_tables_are_rectangular_and_escape_nothing():
    m = _load_stage45()

    rows, counts = m.score_block(_selections())
    res = {
        "counts": {"base": counts, "mm": counts, "fits_grid": 177,
                   "fits_cnn_lstm": 25, "deep_beats_tree": 3},
        "base_rows": rows,
        "multimodal_rows": rows,
        "test_mae_base": {"flow_speed_kms_1h": 7.4},
        "test_mae_mm": {},
    }
    md = m.markdown(res)
    table_rows = [ln for ln in md.splitlines()
                  if ln.startswith("|") and not ln.startswith("|---")]
    shapes = {ln.count("|") for ln in table_rows}
    assert shapes == {8}, f"unexpected table shapes: {shapes}"     # 7 columns
    # a task without a recorded test metric still renders a full row
    assert "| 13.6000 | 4/5 | n/a |" in md
    assert "177 fits, 25 of them CNN-LSTM" in md


def test_the_written_artefact_is_strict_and_self_consistent():
    p = ROOT / "results" / "exp_32_cnn_lstm" / "cnn_lstm.json"
    if not p.exists():
        pytest.skip("stage 45 not run")
    raw = p.read_text(encoding="utf-8")
    json.loads(raw, parse_constant=lambda t: (_ for _ in ()).throw(
        ValueError(t)))
    assert "NaN" not in raw and "Infinity" not in raw
    r = json.loads(raw)
    assert r["stage"] == 45 and r["decision"] == "DEC-069"
    assert r["counts"]["base"]["tasks"] == 20
    assert r["counts"]["mm"]["tasks"] == 5
    # run-invariant (DEC-071): the count describes the grid, not this invocation,
    # so a warm re-run writes the same artefact as a cold one
    assert r["counts"]["fits_grid"] == 177
    assert r["counts"]["fits_cnn_lstm"] == 25
    assert r["counts"]["fits_trained_this_run"] >= 0
    # every row carries the five-arch record and a legacy counterfactual
    for row in r["base_rows"] + r["multimodal_rows"]:
        assert set(row["val_mae_all"]) == {"gru", "lstm", "tcn", "transformer",
                                           "cnn_lstm"}
        assert row["selected_4arch"] in {"gru", "lstm", "tcn", "transformer"}
        assert 1 <= row["cnn_lstm_rank_of_5"] <= 5


def test_stage_45_is_registered_before_the_reports():
    spec = importlib.util.spec_from_file_location(
        "run_all_v2", ROOT / "scripts" / "run_all_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    labels = [lab for _, lab, _ in mod.STAGES]
    # stage 47 (thin multimodal) now sits between the deep stages and the reports
    assert labels[labels.index("45") + 1] == "47"
    assert labels[labels.index("47") + 1] == "48"
    assert labels[labels.index("48") + 1] == "49"
    assert labels[labels.index("49") + 1] == "50"
    assert labels[labels.index("50") + 1] == "51"
    assert labels[labels.index("51") + 1] == "52"
    assert labels[labels.index("52") + 1] == "53"
    assert labels[labels.index("53") + 1] == "54"
    assert labels[labels.index("54") + 1] == "55"
    assert labels[labels.index("55") + 1] == "56"
    assert labels[labels.index("56") + 1] == "57"
    assert labels[labels.index("57") + 1] == "58"
    assert labels[labels.index("58") + 1] == "59"
    assert labels[labels.index("59") + 1] == "60"
    assert labels[labels.index("60") + 1] == "61"
    assert labels[labels.index("61") + 1] == "62"
    assert labels[labels.index("62") + 1] == "63"
    assert labels[labels.index("63") + 1] == "64"
    assert labels[labels.index("64") + 1] == "20"
    assert mod._start_index("45") < mod._start_index("20")
    assert mod._start_index("45") > mod._start_index("32")
