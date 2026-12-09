"""Contracts for the capacity probe (stage 50, DEC-080).

The probe is only interpretable if the boosted arm differs from the frozen
form in exactly one parameter, so the builder contract compares hyperparameters
directly against ``make_model``. The artefact tests pin the written summary to
the pre-registered design (20 cells, two boosting forms, both arms on identical
rows, tally recomputed from the cells).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.v2 import capacity_probe as C  # noqa: E402
from vssc_sw.v2.models import make_model  # noqa: E402

EXP = ROOT / "results" / "exp_37_capacity_probe"
SUMMARY = EXP / "summary.json"


def _params(model) -> dict:
    return model.get_params()


def _same(a, b) -> bool:
    """Equality that treats a pair of NaNs as equal (XGBoost's ``missing``)."""
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return True
    return a == b


@pytest.mark.parametrize("form,frozen_rounds", [("lightgbm", 600), ("xgboost", 500)])
def test_only_the_round_count_changes(form, frozen_rounds):
    base = _params(make_model(form))
    boosted = _params(C.make_capacity_model(form))
    assert base["n_estimators"] == frozen_rounds
    assert boosted["n_estimators"] == frozen_rounds * C.BOOST_FACTOR
    shared = {k: v for k, v in base.items() if k != "n_estimators"}
    for k, v in shared.items():
        assert _same(boosted[k], v), f"{form}: {k} changed ({v!r} -> {boosted[k]!r})"


def test_non_boosting_forms_are_refused():
    for form in ("ridge", "random_forest", "svr"):
        with pytest.raises(ValueError):
            C.make_capacity_model(form)


@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 50 not run")
def test_the_written_probe_scores_both_arms_on_identical_rows():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert s["decision"] == "DEC-080"
    assert s["boost_factor"] == 3
    assert len(s["cells"]) == 20
    for cell in s["cells"].values():
        assert set(cell["models"]) == {"lightgbm", "xgboost"}
        for rec in cell["models"].values():
            assert rec["frozen"]["test"]["n"] == rec["boosted"]["test"]["n"]
            assert rec["paired"]["n"] == rec["frozen"]["test"]["n"]


@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 50 not run")
def test_the_tally_matches_the_cells_it_summarises():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    for form, tal in s["tally"].items():
        deltas = [c["models"][form]["paired"] for c in s["cells"].values()]
        sig = [d for d in deltas if not (d["ci"][0] <= 0.0 <= d["ci"][1])]
        assert tal["n_cells"] == len(deltas)
        assert tal["n_significant"] == len(sig)
        assert tal["n_boost_help"] == sum(1 for d in sig if d["delta"] > 0)
        assert tal["n_boost_hurt"] == sum(1 for d in sig if d["delta"] < 0)
        assert tal["n_boost_help"] + tal["n_boost_hurt"] == tal["n_significant"]
