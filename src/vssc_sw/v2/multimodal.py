"""Thin multimodal experiment (DEC-073): OMNI time series + daily AIA 193/211.

The frozen question is narrow. The project already knows whether a convolutional
branch over the same images adds skill (DEC-048) and whether a 6-hourly corpus
changes that verdict (DEC-049). What it does not have is the like-for-like
comparison of the *images* against the exact ridge and LightGBM forms that produce
the 20 committed cells. This module supplies the pieces for that comparison and
nothing else:

* the daily frame cache is reduced to ``GRID x GRID`` block means per channel,
* each frame is differenced against the previous daily frame,
* a frame is joined to a row only if it existed at or before the row timestamp and
  is at most ``MAX_AGE_HOURS`` old,
* rows without such a frame are dropped from both arms, so the pair is scored on
  identical rows.

No model, split, threshold or committed number is defined here; the stage builds
the frozen ``make_model`` forms and scores them once.
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

GRID = 8                 # 64x64 frames -> 8x8 block means
FRAME_PIXELS = 64
MAX_AGE_HOURS = 24.0     # daily cadence, so a noon row reads the 00:00 frame
CHANNELS = 2


def load_pixels(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """``(dates, pixels)`` from the daily AIA cache, validated and made finite.

    The cache stores 64x64 block means for 193 A and 211 A as float16. Non-finite
    cells are turned into ``NaN`` here so a downstream imputer can handle them and
    a fitted model can never receive an infinity.
    """
    with np.load(Path(path)) as z:
        dates = pd.to_datetime(z["dates"], utc=True)
        pixels = np.asarray(z["pixels"], dtype=np.float32)
    if pixels.ndim != 4 or pixels.shape[1:] != (CHANNELS, FRAME_PIXELS, FRAME_PIXELS):
        raise ValueError(f"unexpected pixel array shape {pixels.shape}, "
                         f"expected (n, {CHANNELS}, {FRAME_PIXELS}, {FRAME_PIXELS})")
    if len(dates) != len(pixels):
        raise ValueError(f"{len(dates)} dates but {len(pixels)} frames")
    pixels[~np.isfinite(pixels)] = np.nan
    return dates, pixels


def reduce_grid(frame: np.ndarray, grid: int = GRID) -> np.ndarray:
    """Block-mean one square frame to ``grid x grid`` (weights all pixels equally)."""
    f = np.asarray(frame, dtype=np.float32)
    if f.ndim != 2 or f.shape[0] != f.shape[1]:
        raise ValueError(f"expected a square frame, got shape {f.shape}")
    if f.shape[0] % grid:
        raise ValueError(f"{f.shape[0]} pixels is not divisible by grid {grid}")
    step = f.shape[0] // grid
    return f.reshape(grid, step, grid, step).mean(axis=(1, 3), dtype=np.float32)


def frame_features(pixels: np.ndarray, grid: int = GRID) -> tuple[np.ndarray, list[str]]:
    """Spatial block means and frame-to-frame differences for every frame.

    Returns ``(values, names)`` with ``CHANNELS * grid * grid`` means followed by
    the same number of differences against the *previous* frame. The first frame's
    difference is ``NaN`` because it has no predecessor; the table is chronological
    by construction, so this is the only allowed definition.
    """
    n = len(pixels)
    means = np.empty((n, CHANNELS * grid * grid), dtype=np.float32)
    for i in range(n):
        for c in range(CHANNELS):
            means[i, c * grid * grid:(c + 1) * grid * grid] = reduce_grid(
                pixels[i, c], grid).ravel()
    diffs = np.full_like(means, np.nan)
    if n > 1:
        diffs[1:] = means[1:] - means[:-1]
    names = ([f"aia_c{c}_g{i}" for c in range(CHANNELS)
              for i in range(grid * grid)]
             + [f"aia_d{c}_g{i}" for c in range(CHANNELS)
                for i in range(grid * grid)])
    return np.hstack([means, diffs]), names


def frame_table(path: str | Path, grid: int = GRID) -> pd.DataFrame:
    """One row per frame: ``obs_time``, the image columns, and nothing else."""
    dates, pixels = load_pixels(path)
    values, names = frame_features(pixels, grid)
    out = pd.DataFrame(values, columns=names)
    out.insert(0, "obs_time", dates)
    return out.sort_values("obs_time").reset_index(drop=True)


def join_causal(table: pd.DataFrame, times: Iterable, max_age_h: float = MAX_AGE_HOURS,
                prefix: str = "") -> pd.DataFrame:
    """Attach the latest frame at or before each time, never a later one.

    Returns one row per requested time in the input order, with the frame age in
    ``aia_age_hours``. A frame older than ``max_age_h`` leaves the feature cells
    ``NaN`` and the age ``NaN`` as well, so "no usable frame" and "a 3-hour-old
    frame" can never be confused.
    """
    t = pd.DataFrame({"t": pd.to_datetime(list(times), utc=True)})
    # the frame cache stores second-resolution dates while the hourly rows are
    # nanosecond timestamps; merge_asof refuses mismatched units, so both keys are
    # normalised to the same dtype here rather than at every call site
    t["t"] = t["t"].astype("datetime64[ns, UTC]")
    cols = [c for c in table.columns if c != "obs_time"]
    if not len(table) or not cols:
        for c in cols:
            t[f"{prefix}{c}"] = np.nan
        t[f"{prefix}aia_age_hours"] = np.nan
        return t
    left = table[["obs_time"] + cols].copy()
    left["obs_time"] = pd.to_datetime(left["obs_time"], utc=True).astype(
        "datetime64[ns, UTC]")
    left = left.sort_values("obs_time")
    work = t.assign(_i=np.arange(len(t))).sort_values(["t", "_i"])
    merged = pd.merge_asof(work, left, left_on="t", right_on="obs_time",
                           direction="backward",
                           tolerance=pd.Timedelta(hours=float(max_age_h)))
    merged = merged.sort_values("_i")
    age = (merged["t"] - merged["obs_time"]).dt.total_seconds() / 3600.0
    out = pd.DataFrame({f"{prefix}{c}": merged[c].to_numpy() for c in cols})
    out[f"{prefix}aia_age_hours"] = age.to_numpy()
    return out.reset_index(drop=True)


def paired_block_delta(y, pred_omni, pred_fused, block: int = 24,
                       n_boot: int = 400, seed: int = 42) -> dict:
    """Paired MAE difference with a moving-block bootstrap interval.

    ``delta = MAE(omni) - MAE(omni+aia)``, so a positive value means the images
    helped. Hourly rows are serially dependent; resampling single rows would
    produce an interval that is far too narrow, so contiguous blocks of ``block``
    rows are resampled instead (the same rule stage 23 uses).
    """
    y = np.asarray(y, dtype=float)
    a = np.asarray(pred_omni, dtype=float)
    b = np.asarray(pred_fused, dtype=float)
    ok = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
    y, a, b = y[ok], a[ok], b[ok]
    n = len(y)
    if n < max(2 * block, 10):
        return {"n": int(n), "mae_omni": float("nan"), "mae_fused": float("nan"),
                "delta": float("nan"), "ci": [float("nan"), float("nan")]}
    diff = np.abs(y - a) - np.abs(y - b)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts_max = max(n - block, 0)
    boot = np.empty(n_boot, dtype=float)
    for k in range(n_boot):
        starts = rng.integers(0, starts_max + 1, n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        boot[k] = diff[idx].mean()
    return {"n": int(n),
            "mae_omni": float(np.abs(y - a).mean()),
            "mae_fused": float(np.abs(y - b).mean()),
            "delta": float(diff.mean()),
            "ci": [float(np.percentile(boot, 2.5)),
                   float(np.percentile(boot, 97.5))]}
