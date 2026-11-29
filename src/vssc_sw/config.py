"""Config loader: resolves config/paths.yaml into absolute Paths."""
from __future__ import annotations

import functools
import os
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # .../VSSC_SOLAR_WIND_CME_FORECASTING
CONFIG_FILE = PROJECT_ROOT / "config" / "paths.yaml"


def nasa_api_key() -> str | None:
    """NASA API key for the DONKI endpoints (DEC-012 -> DEC-039).

    Resolution order: the process environment, then -- on Windows -- the
    per-user environment in the registry, so a process tree that was started
    before `setx NASA_API_KEY ...` still finds it. Returns None when neither
    holds a non-empty value.

    The value is never written to any file, log or message by this project:
    DONKI carries it as an `api_key` query parameter, so every URL and error
    string is scrubbed before it is recorded (DEC-039).
    """
    k = os.environ.get("NASA_API_KEY", "").strip()
    if k:
        return k
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as hk:
                v, _ = winreg.QueryValueEx(hk, "NASA_API_KEY")
            v = str(v).strip()
            if v:
                return v
        except OSError:
            pass
    return None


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
        # NASA DONKI acquisition (DEC-012/DEC-039): raw API JSON + manifest.
        # The API key is read from the NASA_API_KEY environment variable only
        # and is never written into this directory or any tracked file.
        "donki_dir": _resolve(p["donki_dir"]),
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
                "predictions", "figures", "tables", "docs", "reports",
                "cme_dir", "donki_dir"):
        out[key].mkdir(parents=True, exist_ok=True)
    return out


def ensure_dirs() -> None:
    paths()
