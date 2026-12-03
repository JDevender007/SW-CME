"""DEC-046: the tree device is configured, resolved, and recorded.

The reported run trains XGBoost on CUDA. A host without a usable GPU must still
be able to run the code, so the resolver falls back to cpu - loudly, because the
numbers then differ from the reported ones and `compare_results.py` will say so.

Only XGBoost and the torch deep stage have a GPU path; sklearn's forests, Ridge
and SVR do not, and the pinned LightGBM wheel has no CUDA learner. That is why
this is a per-model setting in `config/paths.yaml["compute"]` rather than a
global "use the GPU" switch.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_config_declares_a_known_device():
    from vssc_sw.config import _normalise_tree_device, load_config

    cfg = load_config()
    assert "compute" in cfg, "compute.tree_device must be explicit, not implied"
    assert _normalise_tree_device(cfg["compute"]["tree_device"]) in ("cpu", "cuda")


def test_device_names_are_normalised():
    from vssc_sw.config import _normalise_tree_device

    assert _normalise_tree_device("cpu") == "cpu"
    assert _normalise_tree_device(" CPU ") == "cpu"
    assert _normalise_tree_device("cuda") == "cuda"
    assert _normalise_tree_device("cuda:0") == "cuda"
    assert _normalise_tree_device(None) == "cpu"


def test_an_unknown_device_is_an_error_not_a_silent_default():
    from vssc_sw.config import _normalise_tree_device

    with pytest.raises(ValueError, match="tree_device"):
        _normalise_tree_device("tpu")


def test_resolution_returns_a_device_xgboost_accepts():
    pytest.importorskip("xgboost", reason="device resolution needs the xgboost wheel")
    from vssc_sw.config import tree_device

    assert tree_device() in ("cpu", "cuda")


def test_make_model_passes_the_resolved_device():
    pytest.importorskip("xgboost", reason="device resolution needs the xgboost wheel")
    from vssc_sw.config import tree_device
    from vssc_sw.v2.models import make_model

    assert make_model("xgboost").get_params()["device"] == tree_device()
