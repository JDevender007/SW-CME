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
    with open(CONFIG_FILE, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def _normalise_tree_device(raw: object) -> str:
    """Map a configured device name to the one XGBoost is allowed to use here."""
    text = "cpu" if raw is None else str(raw).strip().lower()
    if text == "cpu":
        return "cpu"
    if text in ("cuda", "gpu", "cuda:0"):
        return "cuda"
    raise ValueError(f"compute.tree_device must be 'cpu' or 'cuda', got {raw!r}")


def _cuda_usable() -> bool:
    """True when XGBoost can actually train on a CUDA device in this process.

    A CUDA *build* is not enough: the wheel can be compiled with CUDA and still
    find no driver or no device (CI runners, headless hosts). The only honest
    check is a one-round fit, which is what this does; the caller caches it.
    """
    try:
        import numpy as np
        from xgboost import XGBRegressor

        x = np.zeros((8, 2), dtype=np.float32)
        y = np.zeros(8, dtype=np.float32)
        XGBRegressor(n_estimators=1, max_depth=1, tree_method="hist",
                     device="cuda").fit(x, y)
        return True
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def tree_device() -> str:
    """Resolved XGBoost training device: the configured one, or ``cpu``.

    The fallback is loud (one line per process on stderr) because it changes
    every number a GPU produces: a run that silently trained on CPU would look
    reproducible and would not be. Only XGBoost and the torch deep stage have a
    GPU path; sklearn's forests, Ridge and SVR have none, and the pinned LightGBM
    wheel has no CUDA learner (DEC-046).
    """
    requested = _normalise_tree_device(
        load_config().get("compute", {}).get("tree_device", "cpu"))
    if requested == "cuda" and not _cuda_usable():
        print("[compute] compute.tree_device=cuda but CUDA is not usable here; "
              "training XGBoost on cpu - results will not match the GPU run",
              file=sys.stderr, flush=True)
        return "cpu"
    return requested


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
        # five further EUV channels (DEC-064), read only by the stage-43
        # wavelength probe (DEC-066). `vssc_sw.data.aia._discover()` above is
        # hardcoded to aia_193/aia_211, so the tabular feature set cannot see
        # them, and DEC-065 keeps them out of training until the probe's
        # pre-registered gate is met.
        "aia_94": dataset / p["aia_94"],
        "aia_131": dataset / p["aia_131"],
        "aia_171": dataset / p["aia_171"],
        "aia_304": dataset / p["aia_304"],
        "aia_335": dataset / p["aia_335"],
        "cme_dir": _resolve(p["cme_dir"]),
        # NASA DONKI acquisition (DEC-012/DEC-039): raw API JSON + manifest.
        # The API key is read from the NASA_API_KEY environment variable only
        # and is never written into this directory or any tracked file.
        "donki_dir": _resolve(p["donki_dir"]),
        # Coronagraph acquisition (DEC-070): Helioviewer JP2 frames stored as
        # received + download_manifest_coronagraph.csv. Keyless by design.
        "coronagraph_dir": _resolve(p["coronagraph_dir"]),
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
                "cme_dir", "donki_dir", "coronagraph_dir"):
        out[key].mkdir(parents=True, exist_ok=True)
    return out


def ensure_dirs() -> None:
    paths()
