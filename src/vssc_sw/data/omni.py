"""OMNI lag-split loading with duplicate-column fix (MAJ-3) and per-horizon targets (CRIT-1 fix)."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from ..config import load_config, paths

TARGET_COLS = ["target_speed_1h", "target_speed_3h", "target_speed_6h"]
TIMESTAMP_COL = "timestamp_utc"
SPLITS = ("train", "val", "test")


def _drop_mangled_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """pandas renames duplicate headers to name.1 — drop the mangled copies (keep first)."""
    cols = list(df.columns)
    keep, seen = [], set()
    dropped = []
    for c in cols:
        base = re.sub(r"\.\d+$", "", c)
        if base in seen and base != c:
            dropped.append(c)
            continue
        if c in seen:
            dropped.append(c)
            continue
        seen.add(c)
        seen.add(base)
        keep.append(c)
    if dropped:
        df = df.drop(columns=dropped)
    return df


def load_lag_split(name: str) -> pd.DataFrame:
    if name not in SPLITS:
        raise ValueError(f"unknown split {name!r}")
    path = paths()["omni_lag_dir"] / f"omni_{name}_lag.csv"
    df = pd.read_csv(path)
    df = _drop_mangled_duplicates(df)
    df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL])
    return df


def load_splits() -> dict:
    """Load train/val/test with feature/target column metadata."""
    cfg = load_config()
    out = {}
    for name in SPLITS:
        df = load_lag_split(name)
        # features = everything except timestamp + targets (current flow_speed_kms is a valid feature)
        feature_cols = [c for c in df.columns if c not in TARGET_COLS + [TIMESTAMP_COL]]
        out[name] = {
            "df": df,
            "feature_cols": feature_cols,
            "n": len(df),
            "start": df[TIMESTAMP_COL].min(),
            "end": df[TIMESTAMP_COL].max(),
        }
    # invariant: chronological, non-overlapping
    assert out["train"]["end"] < out["val"]["start"], "train/val overlap"
    assert out["val"]["end"] < out["test"]["start"], "val/test overlap"
    assert len(set(out["train"]["feature_cols"]) & set(TARGET_COLS)) == 0
    out["meta"] = {
        "feature_cols": out["train"]["feature_cols"],
        "n_features": len(out["train"]["feature_cols"]),
        "target_cols": TARGET_COLS,
        "seed": cfg["run"]["seed"],
        "split_years": cfg["run"]["split_years"],
    }
    return out


def xy(df: pd.DataFrame, feature_cols: list, horizon: int) -> tuple[pd.DataFrame, pd.Series]:
    """Per-horizon target — THE CRIT-1 fix: y is target_speed_{h}h, never hardcoded 1h."""
    ycol = f"target_speed_{horizon}h"
    if ycol not in df.columns:
        raise KeyError(f"missing target column {ycol}")
    sub = df.dropna(subset=[ycol])
    return sub[feature_cols], sub[ycol]
