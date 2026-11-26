"""Leak-free dataset construction for the ISW-CME v2 pipeline.

Public entry point: :func:`build_all` returns the train/val/test frames plus metadata
and writes parquet copies under ``data/processed/v2/`` with a manifest of hashes.

Causality contract
------------------
For a row observed at time ``t`` the model may only see:

* instantaneous OMNI measurements at ``t`` (available in real time at L1),
* lags ``t - k`` for ``k >= 1 h``,
* trailing windows computed on data ``<= t - 1 h``,
* calendar fields (known in advance).

The target is the OMNI value at ``t + h``. It is built on a per-split slice, so a row
whose target would land in the following split simply has a NaN target and is dropped.
That is the embargo purge required by DEC-004.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..config import PROJECT_ROOT, paths

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

#: The four forecast parameters of the brief.
PARAMS = {
    "flow_speed_kms": {"label": "Vsw", "unit": "km/s", "nice": "Vsw"},
    "proton_density_cm3": {"label": "Np", "unit": "cm^-3", "nice": "Np"},
    "b_field_mag_avg_nt": {"label": "|B|", "unit": "nT", "nice": "Bmag"},
    "bz_gsm_nt": {"label": "Bz", "unit": "nT", "nice": "Bz"},
}

LAGS_H = (1, 3, 6, 12, 24, 48)
ROLLS_H = (6, 12, 24)
HORIZONS_T1 = (1, 3, 6, 12, 24)
HORIZONS_T2 = (48, 72, 96)

#: Instantaneous (t) state variables. Geomagnetic indices are deliberately absent.
BASE_VARS = (
    "flow_speed_kms",
    "proton_density_cm3",
    "b_field_mag_avg_nt",
    "bz_gsm_nt",
    "proton_temperature_k",
    "alpha_to_proton_ratio",
    "flow_pressure_npa",
    "plasma_beta",
    "sigma_b_mag_nt",
    "sigma_bz_nt",
)

#: Forbidden as model inputs by DEC-005 / master-prompt 5.1.
GEOMAGNETIC_INDICES = ("kp_index", "kp_times_10", "dst_index_nt", "ap_index_nt", "ae_index_nt")

#: Feature registry, filled by :func:`_registry_rows`; one row per model input.
FEATURE_REGISTRY: list[dict] = []


# --------------------------------------------------------------------------------------
# Config / IO
# --------------------------------------------------------------------------------------

def load_split_config() -> dict:
    path = PROJECT_ROOT / "configs" / "splits.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_omni() -> pd.DataFrame:
    """Load the cleaned hourly OMNI table and enforce unique, sorted timestamps."""
    src = paths()["omni_source_dir"] / "omni_2010_2026_clean.parquet"
    df = pd.read_parquet(src)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = (df.drop_duplicates(subset="timestamp_utc")
            .sort_values("timestamp_utc")
            .reset_index(drop=True))
    return df


def _require_columns(df: pd.DataFrame, needed) -> None:
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(f"OMNI source is missing columns: {missing}")


# --------------------------------------------------------------------------------------
# Feature engineering (strictly causal)
# --------------------------------------------------------------------------------------

def _registry_rows() -> list[dict]:
    rows: list[dict] = []
    for c in BASE_VARS:
        rows.append({
            "feature": c, "family": "instantaneous", "source": c, "transform": "identity",
            "window_h": 0, "availability_lag_h": 0, "allowed_default": True,
            "reason": "measured at L1 at forecast time",
        })
    for c in PARAMS:
        for k in LAGS_H:
            rows.append({
                "feature": f"{c}_lag_{k}h", "family": "lag", "source": c,
                "transform": f"shift(+{k})", "window_h": k, "availability_lag_h": k,
                "allowed_default": True, "reason": "past observation only",
            })
        for w in ROLLS_H:
            for stat in ("mean", "std"):
                rows.append({
                    "feature": f"{c}_roll_{stat}_{w}h", "family": "rolling",
                    "source": c, "transform": f"shift(1).rolling({w}).{stat}()",
                    "window_h": w, "availability_lag_h": 1,
                    "allowed_default": True,
                    "reason": "trailing window ending at t-1 h",
                })
    for f, desc in (
        ("hour_sin", "sin(2*pi*hour/24)"), ("hour_cos", "cos(2*pi*hour/24)"),
        ("doy_sin", "sin(2*pi*doy/365.25)"), ("doy_cos", "cos(2*pi*doy/365.25)"),
        ("dow_sin", "sin(2*pi*dow/7)"), ("dow_cos", "cos(2*pi*dow/7)"),
    ):
        rows.append({
            "feature": f, "family": "calendar", "source": "timestamp", "transform": desc,
            "window_h": 0, "availability_lag_h": 0, "allowed_default": True,
            "reason": "known in advance",
        })
    for c in GEOMAGNETIC_INDICES:
        rows.append({
            "feature": c, "family": "geomagnetic", "source": c, "transform": "identity",
            "window_h": 0, "availability_lag_h": np.nan, "allowed_default": False,
            "reason": "response index, not a driver (DEC-005); ablation only",
        })
    return rows


def build_features(df: pd.DataFrame, include_geomagnetic: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """Return a causal feature frame (timestamp + features) and the feature column list."""
    _require_columns(df, list(BASE_VARS) + list(PARAMS))
    out = pd.DataFrame(index=df.index)
    out["timestamp_utc"] = df["timestamp_utc"]

    for c in BASE_VARS:
        out[c] = df[c].astype(float)

    for c in PARAMS:
        s = df[c].astype(float)
        for k in LAGS_H:
            out[f"{c}_lag_{k}h"] = s.shift(k)
        for w in ROLLS_H:
            rolled = s.shift(1).rolling(w, min_periods=max(2, w // 3))
            out[f"{c}_roll_mean_{w}h"] = rolled.mean()
            out[f"{c}_roll_std_{w}h"] = rolled.std()

    ts = df["timestamp_utc"]
    out["hour_sin"] = np.sin(2 * np.pi * ts.dt.hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * ts.dt.hour / 24.0)
    out["doy_sin"] = np.sin(2 * np.pi * (ts.dt.dayofyear - 1) / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * (ts.dt.dayofyear - 1) / 365.25)
    out["dow_sin"] = np.sin(2 * np.pi * ts.dt.dayofweek / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * ts.dt.dayofweek / 7.0)

    # explicit leakage guard: the forbidden columns must never appear by accident
    if not include_geomagnetic:
        leaked = [c for c in out.columns if c in GEOMAGNETIC_INDICES]
        assert not leaked, f"geomagnetic leakage: {leaked}"
    else:
        for c in GEOMAGNETIC_INDICES:
            if c in df.columns:
                out[c] = df[c].astype(float)

    feature_cols = [c for c in out.columns if c != "timestamp_utc"]
    return out, feature_cols


# --------------------------------------------------------------------------------------
# Targets and splits
# --------------------------------------------------------------------------------------

def make_targets(df: pd.DataFrame, horizons) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["timestamp_utc"] = df["timestamp_utc"]
    for c in PARAMS:
        s = df[c].astype(float)
        for h in horizons:
            out[f"target_{c}_{h}h"] = s.shift(-h)
    return out


def _assign_split(ts: pd.Series, cfg: dict) -> pd.Series:
    label = pd.Series("test", index=ts.index, dtype=object)
    tr = cfg["splits"]["train"]
    va = cfg["splits"]["val"]
    tr_start = pd.Timestamp(tr["start"], tz="UTC")
    tr_end = pd.Timestamp(tr["end"], tz="UTC") + pd.Timedelta(1, unit="D") - pd.Timedelta(1, unit="h")
    va_start = pd.Timestamp(va["start"], tz="UTC")
    va_end = pd.Timestamp(va["end"], tz="UTC") + pd.Timedelta(1, unit="D") - pd.Timedelta(1, unit="h")
    label[ts < tr_start] = "pre"
    label[(ts >= tr_start) & (ts <= tr_end)] = "train"
    label[(ts >= va_start) & (ts <= va_end)] = "val"
    return label


def build_all(horizons=HORIZONS_T1, include_geomagnetic: bool = False,
              save: bool = True, verbose: bool = True) -> dict:
    """Build the v2 dataset. Returns dict with splits, feature_cols, meta, manifest."""
    cfg = load_split_config()
    df = load_omni()

    feats, feature_cols = build_features(df, include_geomagnetic=include_geomagnetic)
    tgts = make_targets(df, horizons)
    full = feats.merge(tgts.drop(columns=["timestamp_utc"]), left_index=True, right_index=True)
    full["timestamp_utc"] = feats["timestamp_utc"]
    full["split"] = _assign_split(full["timestamp_utc"], cfg).values

    out = {}
    manifest = {
        "source": _rel(paths()["omni_source_dir"] / "omni_2010_2026_clean.parquet"),
        "horizons_h": list(horizons),
        "include_geomagnetic": bool(include_geomagnetic),
        "n_features": len(feature_cols),
        "feature_cols": feature_cols,
        "splits": {},
        "embargo": cfg["embargo"]["rule"],
        "target_cols": [c for c in full.columns if c.startswith("target_")],
        "excluded_features": list(GEOMAGNETIC_INDICES) if not include_geomagnetic else [],
    }

    for name in ("train", "val", "test"):
        part = full[full["split"] == name].drop(columns=["split"]).reset_index(drop=True)
        part = part.sort_values("timestamp_utc").reset_index(drop=True)
        boundary = part["timestamp_utc"].max()
        # embargo purge: no target may reach past the split boundary
        if name in ("train", "val"):
            for h in horizons:
                for c in PARAMS:
                    col = f"target_{c}_{h}h"
                    beyond = part["timestamp_utc"] + pd.Timedelta(h, unit="h") > boundary
                    part.loc[beyond, col] = np.nan
        out[name] = part
        manifest["splits"][name] = {
            "n_rows": int(len(part)),
            "start": str(part["timestamp_utc"].min()),
            "end": str(part["timestamp_utc"].max()),
            "n_target_nonnull": {
                f"{c}_{h}h": int(part[f"target_{c}_{h}h"].notna().sum())
                for c in PARAMS for h in horizons
            },
        }

    # invariants
    assert out["train"]["timestamp_utc"].max() < out["val"]["timestamp_utc"].min()
    assert out["val"]["timestamp_utc"].max() < out["test"]["timestamp_utc"].min()
    assert not set(feature_cols) & set(manifest["target_cols"])

    if save:
        dest = paths()["processed"] / "v2"
        dest.mkdir(parents=True, exist_ok=True)
        tag = "geomag" if include_geomagnetic else "core"
        for name, part in out.items():
            p = dest / f"ds_{tag}_{name}.parquet"
            part.to_parquet(p, index=False)
            manifest["splits"][name]["path"] = _rel(p)
            manifest["splits"][name]["sha256"] = _sha256(p)
        manifest["tag"] = tag
        write_dataset_manifest(dest / f"manifest_{tag}.json", manifest)

    if verbose:
        print(json.dumps({
            "n_features": len(feature_cols),
            "n_rows": {k: len(v) for k, v in out.items()},
            "horizons": list(horizons),
            "excluded": manifest["excluded_features"],
        }, indent=2), flush=True)
    return {"splits": out, "feature_cols": feature_cols, "manifest": manifest, "horizons": list(horizons)}


# --------------------------------------------------------------------------------------
# Manifest / feature table
# --------------------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(path: Path) -> str:
    """Project-relative POSIX path, so a manifest never stores a drive letter (DEC-030)."""
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def write_dataset_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)


def write_model_input_features(path: Path) -> pd.DataFrame:
    """Write MODEL_INPUT_FEATURES.csv — one row per candidate model input."""
    rows = _registry_rows()
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df
