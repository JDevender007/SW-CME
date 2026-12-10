"""Contracts for the multimodal ablation arms (stage 52, DEC-085).

The arm definitions are set algebra over column names, so they are checked
exactly: per-channel columns are disjoint, their union is the stage-47 image
block, the anchor is the 64 OMNI features, and the full union adds exactly the
five CME features. The artefact tests pin the written summary to the
pre-registered design, including the two documented not-estimable arms.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.v2 import multimodal_ablations as A  # noqa: E402

EXP = ROOT / "results" / "exp_39_multimodal_ablations"
SUMMARY = EXP / "summary.json"

FEAT = [f"f{i}" for i in range(64)]
IMG = ([f"aia_c0_g{i}" for i in range(64)] + [f"aia_c1_g{i}" for i in range(64)]
       + [f"aia_d0_g{i}" for i in range(64)] + [f"aia_d1_g{i}" for i in range(64)])
CME = ["cme_n_active", "cme_halo_n_active", "cme_halo_hours_to_next",
       "cme_halo_speed_next", "cme_halo_width_next"]


def test_channel_columns_partition_the_image_block():
    c0 = A.channel_columns(IMG, 0)
    c1 = A.channel_columns(IMG, 1)
    assert len(c0) == 128 and len(c1) == 128
    assert not (set(c0) & set(c1))
    assert set(c0) | set(c1) == set(IMG)


def test_arm_definitions_are_exact():
    assert A.arm_columns("omni", FEAT, IMG, CME) == FEAT
    assert A.arm_columns("aia193", FEAT, IMG, CME) == A.channel_columns(IMG, 0) + ["aia_age_hours"]
    assert A.arm_columns("aia211", FEAT, IMG, CME) == A.channel_columns(IMG, 1) + ["aia_age_hours"]
    assert len(A.arm_columns("aia193211", FEAT, IMG, CME)) == 257
    assert len(A.arm_columns("omni_aia", FEAT, IMG, CME)) == 64 + 257
    assert A.arm_columns("omni_cme", FEAT, IMG, CME) == FEAT + CME
    assert A.arm_columns("aia_cme", FEAT, IMG, CME) == A.arm_columns("aia193211", FEAT, IMG, CME) + CME
    assert len(A.arm_columns("full", FEAT, IMG, CME)) == 64 + 257 + 5
    with pytest.raises(ValueError):
        A.arm_columns("omni_lasco", FEAT, IMG, CME)


@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 52 not run")
def test_the_written_ablation_covers_all_arms_on_identical_rows():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert s["decision"] == "DEC-085"
    assert len(s["cells"]) == 20
    assert set(s["design"]["not_estimable"]) == {"omni_lasco", "five_branch_attention"}
    for cell in s["cells"].values():
        for rec in cell["models"].values():
            assert set(rec["arms"]) == set(A.ARM_ORDER)
            n0 = rec["arms"]["omni"]["test"]["n"]
            for arm in A.ARM_ORDER:
                assert rec["arms"][arm]["test"]["n"] == n0
            for arm in A.ARM_ORDER[1:]:
                assert rec["paired_vs_omni"][arm]["n"] == n0


@pytest.mark.skipif(not SUMMARY.exists(), reason="stage 52 not run")
def test_the_tally_matches_the_cells_it_summarises():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    for form, per_arm in s["tally"].items():
        for arm, tal in per_arm.items():
            ds_ = [c["models"][form]["paired_vs_omni"][arm] for c in s["cells"].values()]
            sig = [d for d in ds_ if not (d["ci"][0] <= 0.0 <= d["ci"][1])]
            assert tal["n_cells"] == len(ds_)
            assert tal["n_significant"] == len(sig)
            assert tal["n_help"] == sum(1 for d in sig if d["delta"] > 0)
            assert tal["n_hurt"] == sum(1 for d in sig if d["delta"] < 0)
            assert tal["n_help"] + tal["n_hurt"] == tal["n_significant"]
