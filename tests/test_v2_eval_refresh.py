"""Contracts for the evaluation refresh (W-05, DEC-077).

The refresh is presentation-only, so the contracts are about provenance: every
new figure must be listed with a relative path and must carry its source CSV, the
panels must cover the four parameters, and the 20-cell table must expose the
paired image-block effect next to the cell it belongs to.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "results" / "exp_09_figures" / "figure_index.json"
FIGDIR = ROOT / "results" / "figures" / "v2"
REPORT = ROOT / "reports" / "RESEARCH_REPORT.md"

PARAMS = {"flow_speed_kms", "proton_density_cm3",
          "b_field_mag_avg_nt", "bz_gsm_nt"}


def _index() -> list[dict]:
    return json.loads(INDEX.read_text(encoding="utf-8"))


def test_the_index_lists_every_written_figure_with_relative_paths():
    idx = _index()
    names = [rec["name"] for rec in idx]
    assert len(names) == len(set(names)), "duplicate figure names in the index"
    assert {"fig22_parity_all_params", "fig23_residuals_all_params",
            "fig24_rate_features", "fig25_capacity_probe",
            "fig26_unreachable_attempt", "fig27_methodology",
            "fig28_omni_missingness", "fig29_aia_examples",
            "fig30_cme_distribution", "fig31_error_by_year",
            "fig32_coronagraph_coverage"} <= set(names)
    for rec in idx:
        for key in ("png", "pdf", "data"):
            path = rec[key]
            assert not (len(path) > 1 and path[1] == ":"), f"drive letter in {path}"
            assert "\\" not in path, f"windows separator in {path}"
            assert (ROOT / path).exists(), f"index points at a missing file: {path}"


def test_the_parity_figure_covers_four_parameters_and_two_horizons():
    d = pd.read_csv(FIGDIR / "fig22_parity_all_params_data.csv")
    assert set(d["param"]) == PARAMS
    assert set(d["horizon_h"]) == {1, 24}
    for _key, sub in d.groupby(["param", "horizon_h"]):
        assert len(sub) > 1000
        assert sub["y_true"].notna().all() and sub["y_pred"].notna().all()


def test_the_residual_figure_covers_four_parameters_and_three_horizons():
    d = pd.read_csv(FIGDIR / "fig23_residuals_all_params_data.csv")
    assert set(d["param"]) == PARAMS
    assert set(d["horizon_h"]) == {1, 6, 24}
    assert d["residual"].notna().all()


def test_the_cell_table_shows_the_paired_image_effect():
    text = REPORT.read_text(encoding="utf-8")
    import re

    # the two columns must appear in the same table header as the selected model
    header = [ln for ln in text.splitlines()
              if ln.startswith("| Parameter | Horizon | Selected model")]
    assert header, "selected-model table not found in the report"
    assert "AIA ΔMAE ridge" in header[0] and "AIA ΔMAE LightGBM" in header[0]
    # and each of the 20 rows must carry a value, not a blank cell
    start = text.splitlines().index(header[0])
    body = list(text.splitlines()[start + 2:start + 22])
    assert len(body) == 20
    for ln in body:
        # a parameter name such as |B| is escaped as \|B\|, so split only on
        # unescaped pipes or the row would look wider than the header
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", ln)[1:-1]]
        assert len(cells) == 9, (ln, cells)
        assert cells[6] and cells[7], ln
