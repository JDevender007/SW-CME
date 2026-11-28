"""Config loader: resolves config/paths.yaml into absolute Paths."""
from __future__ import annotations

import functools
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # .../VSSC_SOLAR_WIND_CME_FORECASTING
CONFIG_FILE = PROJECT_ROOT / "config" / "paths.yaml"


@functools.lru_cache(maxsize=1)
def load_config() -> dict:
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def _resolve(rel: str, base: Path = PROJECT_ROOT) -> Path:
    p = (base / rel).resolve()
    return p


@functools.lru_cache(maxsize=1)
def paths() -> dict:
    """Return dict of absolute Paths for every configured location."""
    cfg = load_config()
    roots = cfg["roots"]
    dataset = _resolve(roots["dataset"])
    legacy = _resolve(roots["legacy"])
    p = cfg["paths"]
    out = {
        "project_root": PROJECT_ROOT,
        "dataset_root": dataset,
        "legacy_root": legacy,
        "omni_lag_dir": _resolve(p["omni_lag_dir"], legacy),
        "omni_source_dir": dataset / p["omni_source_dir"],
        "aia_193": dataset / p["aia_193"],
        "aia_211": dataset / p["aia_211"],
        # 6-hourly corpus (DEC-037): separate directories on purpose, so
        # vssc_sw.data.aia._discover() -- which rglobs only aia_193/aia_211 --
        # cannot pick these up and mix four observations per date into the daily set.
        "aia_193_6h": dataset / p["aia_193_6h"],
        "aia_211_6h": dataset / p["aia_211_6h"],
        "cme_dir": _resolve(p["cme_dir"]),
        "processed": _resolve(p["processed"]),
        "models": _resolve(p["models"]),
        "results": _resolve(p["results"]),
        "reports": _resolve(p["reports"]),
        "docs": _resolve(p["docs"]),
        "logs": _resolve(p["logs"]),
        "metrics": _resolve(p["metrics"]),
        "predictions": _resolve(p["predictions"]),
        "figures": _resolve(p["figures"]),
        "tables": _resolve(p["tables"]),
    }
    for key in ("processed", "models", "results", "logs", "metrics",
                "predictions", "figures", "tables", "docs", "reports", "cme_dir"):
        out[key].mkdir(parents=True, exist_ok=True)
    return out


def ensure_dirs() -> None:
    paths()
