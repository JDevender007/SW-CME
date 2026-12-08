"""Coronagraph frame features (stage 46, DEC-072).

What this module does
---------------------
The DEC-070 acquisition stores one LASCO C2 (and, later, C3) browse frame per day
at 00:00 UTC as the JP2 bytes Helioviewer returned. This module turns each frame
into a fixed, scale-free feature row and joins those rows to event times
**causally**: a row may only be used by an event at time ``t`` if the frame was
taken at or before ``t``.

Why the features are ratios, not brightnesses
---------------------------------------------
A Helioviewer ``getJP2Image`` frame is a *display* product: an 8-bit stretch of
the calibrated exposure, with no photometric header (DEC-070 records the
JP2-vs-FITS deviation). Absolute pixel values therefore encode the display
stretch, which moves between frames. Every feature here is divided by that
frame's own robust background (the median of the valid annulus), so what is
measured is *contrast* and *structure*, not calibrated radiance. That is enough
to detect a bright outward-moving front and to describe its geometry, and it is
stated rather than glossed over.

Geometry is in display pixels
-----------------------------
The frames are 1024x1024 with a circular occulter and a circular field edge.
Measured on frames spanning 2010-2019 (DEC-072), the occulter edge sits at
185-190 px and the circular field edge at ~660 px from the geometric centre. The
analysis annulus is therefore ``[190, 640)`` px, split into six equal radial
rings and sixteen 22.5-degree sectors. Pixel radii are used deliberately: a
conversion to solar radii needs the FITS header, which the browse JP2 does not
carry, and inventing a scale factor would be worse than naming the units.

Temporal features
-----------------
The classic coronagraph CME signature is a moving front, so each frame is also
differenced against the previous *distinct* frame: percentile and coverage of
``|frame - previous|`` in the same annulus, the per-band excess, and the
signed growth per ring. ``age_hours`` (frame age at the event) travels with the
row so a consumer can refuse a stale frame instead of silently using one.
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# --- frozen geometry (DEC-072) ---------------------------------------------
FRAME_SHAPE = (1024, 1024)
R_IN = 190.0          # inside the occulter edge measured on 2010-2019 frames
R_OUT = 640.0         # inside the circular field edge (~660 px)
N_RINGS = 6
N_SECTORS = 16
N_BANDS = 3           # inner / middle / outer third of the annulus

#: A frame whose background median falls below this is a blank or near-blank
#: frame; its ratios would divide by noise, so the row is marked, not trusted.
MIN_BACKGROUND = 5.0

#: A frame older than this at event time is "stale": the join refuses it.
MAX_AGE_HOURS = 48.0

_META_COLS = ("sample_id", "image_id", "instrument", "obs_time", "previous_obs_time",
              "gap_hours", "quality")


def _geometry(shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """Per-pixel ring index (int8, -1 outside), sector index and band index."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = np.hypot(yy - cy, xx - cx)
    inside = (r >= R_IN) & (r < R_OUT)
    width = (R_OUT - R_IN) / N_RINGS
    ring = np.full(shape, -1, dtype=np.int8)
    ring[inside] = np.minimum(((r[inside] - R_IN) // width).astype(np.int8),
                              N_RINGS - 1)
    theta = (np.degrees(np.arctan2(xx - cx, -(yy - cy))) + 360.0) % 360.0
    sector = np.full(shape, -1, dtype=np.int8)
    sector[inside] = (theta[inside] // (360.0 / N_SECTORS)).astype(np.int8)
    band = np.full(shape, -1, dtype=np.int8)
    third = N_RINGS // N_BANDS
    band[inside] = np.minimum(ring[inside] // third, N_BANDS - 1)
    return {"ring": ring, "sector": sector, "band": band, "inside": inside}


_GEOMETRY_CACHE: dict[tuple[int, int], dict[str, np.ndarray]] = {}


def geometry(shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """Cached geometry for a frame size (the 1024x1024 mask is built once)."""
    if shape not in _GEOMETRY_CACHE:
        _GEOMETRY_CACHE[shape] = _geometry(shape)
    return _GEOMETRY_CACHE[shape]


def read_frame(path: Path | str) -> np.ndarray:
    """Decode one JP2 to a float32 grayscale array; raises on an unreadable frame."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"unreadable frame: {path}")
    if img.ndim == 3:
        img = img[..., 0]
    if img.shape != FRAME_SHAPE:
        raise ValueError(f"frame {path} has shape {img.shape}, expected {FRAME_SHAPE}")
    return img.astype(np.float32)


def _pct(values: np.ndarray, q: float) -> float:
    return float(np.percentile(values, q)) if values.size else float("nan")


def frame_features(g: np.ndarray, prev: np.ndarray | None = None) -> dict[str, Any]:
    """Feature row for one frame, optionally differenced against the previous one.

    Every radiance-like quantity is divided by this frame's own background median,
    so the row does not depend on the display stretch (see module docstring).
    """
    geo = geometry(g.shape)
    inside = geo["inside"]
    valid = inside & (g > 0)
    n_total = int(inside.sum())
    n_valid = int(valid.sum())
    out: dict[str, Any] = {
        "n_valid_frac": n_valid / n_total if n_total else float("nan"),
    }
    if n_valid < 100:
        out["quality"] = "empty"
        return out

    vals = g[valid]
    bg = float(np.median(vals))
    out["background_median"] = bg
    out["quality"] = "low_background" if bg < MIN_BACKGROUND else "ok"
    if not np.isfinite(bg) or bg < MIN_BACKGROUND:
        return out

    out["mean_over_bg"] = float(vals.mean() / bg)
    out["p99_over_bg"] = _pct(vals, 99.0) / bg
    out["p999_over_bg"] = _pct(vals, 99.9) / bg
    out["frac_gt_2bg"] = float((vals > 2.0 * bg).mean())

    ring_idx = geo["ring"]
    for k in range(N_RINGS):
        m = (ring_idx == k) & valid
        v = g[m]
        if v.size == 0:
            out[f"ring{k}_p50_over_bg"] = float("nan")
            out[f"ring{k}_p95_over_bg"] = float("nan")
            out[f"ring{k}_p99_over_bg"] = float("nan")
            out[f"ring{k}_frac_gt_1p5bg"] = float("nan")
            continue
        out[f"ring{k}_p50_over_bg"] = _pct(v, 50.0) / bg
        out[f"ring{k}_p95_over_bg"] = _pct(v, 95.0) / bg
        out[f"ring{k}_p99_over_bg"] = _pct(v, 99.0) / bg
        out[f"ring{k}_frac_gt_1p5bg"] = float((v > 1.5 * bg).mean())

    # angular structure: a CME front is an arc, i.e. one sector far above the
    # azimuthal median of the same band
    sector_idx, band_idx = geo["sector"], geo["band"]
    for b in range(N_BANDS):
        per_sector = np.full(N_SECTORS, np.nan)
        for s in range(N_SECTORS):
            m = (band_idx == b) & (sector_idx == s) & valid
            if m.sum() >= 50:
                per_sector[s] = np.percentile(g[m], 90.0) / bg
        finite = per_sector[np.isfinite(per_sector)]
        if finite.size < 4:
            out[f"band{b}_sector_max_over_bg"] = float("nan")
            out[f"band{b}_sector_contrast"] = float("nan")
            out[f"band{b}_pa_sin"] = float("nan")
            out[f"band{b}_pa_cos"] = float("nan")
            continue
        k = int(np.nanargmax(per_sector))
        pa = (k + 0.5) * (360.0 / N_SECTORS)
        out[f"band{b}_sector_max_over_bg"] = float(finite.max())
        med = float(np.median(finite))
        out[f"band{b}_sector_contrast"] = float(finite.max() / med) if med > 0 else float("nan")
        out[f"band{b}_pa_sin"] = float(np.sin(np.deg2rad(pa)))
        out[f"band{b}_pa_cos"] = float(np.cos(np.deg2rad(pa)))

    # left/right and up/down asymmetry of the mean level
    h, w = g.shape
    left = g[:, : w // 2][valid[:, : w // 2]].mean()
    right = g[:, w // 2:][valid[:, w // 2:]].mean()
    top = g[: h // 2, :][valid[: h // 2, :]].mean()
    bottom = g[h // 2:, :][valid[h // 2:, :]].mean()
    out["east_west_asym"] = float((right - left) / bg)
    out["north_south_asym"] = float((top - bottom) / bg)

    if prev is None or prev.shape != g.shape:
        return out

    prev_valid = inside & (prev > 0)
    both = valid & prev_valid
    if both.sum() < 100:
        return out
    bg_prev = float(np.median(prev[prev_valid]))
    if not np.isfinite(bg_prev) or bg_prev < MIN_BACKGROUND:
        return out
    bg_pair = 0.5 * (bg + bg_prev)
    d = np.abs(g[both] - prev[both])
    out["diff_p99_over_bg"] = _pct(d, 99.0) / bg_pair
    out["diff_p999_over_bg"] = _pct(d, 99.9) / bg_pair
    out["diff_frac_gt_2bg"] = float((d > 2.0 * bg_pair).mean())
    out["exposure_ratio"] = bg / bg_prev

    signed = (g - prev)
    ring_idx = geo["ring"]
    for k in range(N_RINGS):
        m = (ring_idx == k) & both
        if m.sum() < 50:
            out[f"ring{k}_growth_over_bg"] = float("nan")
            continue
        out[f"ring{k}_growth_over_bg"] = float(np.clip(signed[m], 0, None).mean() / bg_pair)
    for b in range(N_BANDS):
        m = (band_idx == b) & both
        if not m.any():
            out[f"band{b}_diff_p95_over_bg"] = float("nan")
            continue
        out[f"band{b}_diff_p95_over_bg"] = _pct(d[(band_idx[both] == b)], 95.0) / bg_pair
    return out


# --- table construction ----------------------------------------------------

def load_manifest_frames(root: Path, instrument: str = "lasco_c2") -> pd.DataFrame:
    """Verified frames of one instrument, one row per distinct ``image_id``.

    Duplicate manifest rows exist by design (DEC-070): two target dates can be
    answered by the same frame. The earlier target keeps the row, because that
    is when the frame first became available.
    """
    path = root / "download_manifest_coronagraph.csv"
    man = pd.read_csv(path, dtype=str).fillna("")
    man = man[(man["instrument"] == instrument) & (man["status"] == "verified")]
    man = man[man["file"] != ""]
    man["obs_time"] = pd.to_datetime(man["obs_time"], utc=True, errors="coerce")
    man["target_date"] = pd.to_datetime(man["target_date"], utc=True, errors="coerce")
    man = man.dropna(subset=["obs_time"]).sort_values(["obs_time", "target_date"])
    man = man.drop_duplicates(subset=["image_id"], keep="first")
    frames = man[["sample_id", "instrument", "image_id", "target_date", "obs_time", "file"]].copy()
    frames["path"] = [Path(root) / f for f in frames["file"]]
    frames = frames.sort_values("obs_time").reset_index(drop=True)
    return frames


def _pair_task(task: tuple[str | None, str]) -> dict[str, float]:
    """Worker: decode one frame (and its predecessor) and extract the row."""
    import cv2

    cv2.setNumThreads(1)                 # the pool is the parallelism, not OpenCV
    prev_path, path = task
    return frame_features(read_frame(path),
                          read_frame(prev_path) if prev_path else None)


def _safe_pair_task(task: tuple[str | None, str]) -> dict:
    """``_pair_task`` that reports a failure instead of aborting the pool."""
    try:
        return _pair_task(task)
    except Exception as e:                     # recorded, never raised in the pool
        return {"__error__": f"{type(e).__name__}: {e}"}


def build_table(frames: pd.DataFrame, limit: int = 0, workers: int = 1,
                progress_every: int = 250) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Feature rows for ``frames`` (ordered by ``obs_time``), differenced in sequence.

    Each row is differenced against the **previous distinct frame**, and a frame
    that fails to decode is skipped and counted: the next used row then
    differences against the last frame that *did* decode, which is exactly what
    ``gap_hours`` reports. Results are assembled in manifest order, so the table
    does not depend on ``workers``.
    """
    used = frames.iloc[:limit] if limit else frames
    paths = [str(p) for p in used["path"]]
    tasks = [(paths[i - 1] if i else None, paths[i]) for i in range(len(paths))]

    feats: list[dict] = []
    if workers and workers > 1 and len(tasks) > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, out in enumerate(pool.map(_safe_pair_task, tasks, chunksize=4)):
                feats.append(out)
                if progress_every and (i + 1) % progress_every == 0:
                    print(f"[coronagraph] {i + 1}/{len(tasks)} frames", flush=True)
    else:
        for i, task in enumerate(tasks):
            feats.append(_safe_pair_task(task))
            if progress_every and (i + 1) % progress_every == 0:
                print(f"[coronagraph] {i + 1}/{len(tasks)} frames", flush=True)

    rows: list[dict[str, Any]] = []
    failed: list[str] = []
    ok: list[bool] = []
    prev_obs = None
    for i, rec in enumerate(used.itertuples(index=False)):
        feat = feats[i]
        good = isinstance(feat, dict) and "__error__" not in feat
        if not good:
            # one retry, against the last frame that produced a row (rare path)
            try:
                g = read_frame(rec.path)
                prev = None
                for j in range(i - 1, -1, -1):
                    if ok[j]:
                        prev = read_frame(used.iloc[j]["path"])
                        break
                feat = frame_features(g, prev)
                good = True
            except Exception:
                failed.append(str(rec.path))
                ok.append(False)
                continue
        row = dict(feat)
        row.update({
            "sample_id": rec.sample_id,
            "image_id": str(rec.image_id),
            "instrument": rec.instrument,
            "obs_time": rec.obs_time,
            "previous_obs_time": prev_obs,
            "gap_hours": (float((rec.obs_time - prev_obs).total_seconds() / 3600.0)
                          if prev_obs is not None else float("nan")),
        })
        rows.append(row)
        ok.append(True)
        prev_obs = rec.obs_time

    tab = pd.DataFrame(rows)
    if len(tab):
        tab = tab.sort_values("obs_time").reset_index(drop=True)
    stats = {"frames_in_manifest": int(len(used)),
             "frames_read": int(len(tab)),
             "frames_failed": len(failed),
             "failed_examples": failed[:5],
             "workers": int(workers),
             "first_obs": str(tab["obs_time"].min()) if len(tab) else None,
             "last_obs": str(tab["obs_time"].max()) if len(tab) else None}
    return tab, stats


def feature_columns(tab: pd.DataFrame) -> list[str]:
    """Numeric feature names (everything but the identifying/metadata columns)."""
    return [c for c in tab.columns
            if c not in _META_COLS and pd.api.types.is_numeric_dtype(tab[c])]


def join_causal(tab: pd.DataFrame, times: Iterable, max_age_h: float = MAX_AGE_HOURS,
                prefix: str = "coro_") -> pd.DataFrame:
    """Attach the latest frame row at or before each time.

    Returns one row per requested time, with the feature columns prefixed and the
    frame age in ``coro_age_hours``. A frame older than ``max_age_h`` is *not*
    used: the feature cells stay ``NaN`` and ``coro_age_hours`` records why, so a
    model cannot quietly consume a week-old frame.
    """
    t = pd.DataFrame({"t": pd.to_datetime(list(times), utc=True)})
    if tab is None or not len(tab):
        for c in feature_columns(tab) if tab is not None else []:
            t[f"{prefix}{c}"] = np.nan
        t[f"{prefix}age_hours"] = np.nan
        return t
    feats = feature_columns(tab)
    left = tab[["obs_time"] + feats].sort_values("obs_time")
    work = t.assign(_i=np.arange(len(t))).sort_values(["t", "_i"])
    merged = pd.merge_asof(
        work, left, left_on="t", right_on="obs_time", direction="backward",
        tolerance=pd.Timedelta(seconds=float(max_age_h) * 3600.0))
    merged = merged.sort_values("_i")
    age = (merged["t"] - merged["obs_time"]).dt.total_seconds() / 3600.0
    out = pd.DataFrame({f"{prefix}{c}": merged[c].to_numpy() for c in feats})
    out[f"{prefix}age_hours"] = age.to_numpy()
    return out.reset_index(drop=True)


def coverage_by_year(tab: pd.DataFrame, years: range | None = None) -> pd.DataFrame:
    """Frames per calendar year, with the requested daily grid for scale."""
    if tab is None or not len(tab):
        return pd.DataFrame(columns=["year", "frames", "days_in_year", "coverage"])
    y = pd.to_datetime(tab["obs_time"], utc=True).dt.year
    counts = y.value_counts().sort_index()
    if years is None:
        years = range(int(counts.index.min()), int(counts.index.max()) + 1)
    rows = []
    for year in years:
        days = 366 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 365
        n = int(counts.get(year, 0))
        rows.append({"year": int(year), "frames": n, "days_in_year": days,
                     "coverage": n / days})
    return pd.DataFrame(rows)
