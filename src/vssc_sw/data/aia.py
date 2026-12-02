"""AIA FITS feature extraction: per-date global + 4x4 grid statistics for 193/211 Å.

Files are JSOC daily synoptic products: Primary HDU header-only + CompImageHDU ext 1
(1024x1024). Readers MUST use hdul[1] with memmap=False (BZERO/BSCALE present).
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config, paths

FITS_RE = re.compile(r"^AIA(\d{8})_\d{4}_0(193|211)\.fits$", re.IGNORECASE)
GLOBAL_NAMES = ["mean", "std", "min", "max", "p25", "p50", "p75", "p90", "p99", "nonzero_frac"]


def _stats(arr: np.ndarray, grid: int) -> dict:
    flat = arr.astype(np.float64).ravel()
    s = {
        "mean": float(np.mean(flat)),
        "std": float(np.std(flat)),
        "min": float(np.min(flat)),
        "max": float(np.max(flat)),
        "p25": float(np.percentile(flat, 25)),
        "p50": float(np.percentile(flat, 50)),
        "p75": float(np.percentile(flat, 75)),
        "p90": float(np.percentile(flat, 90)),
        "p99": float(np.percentile(flat, 99)),
        "nonzero_frac": float(np.mean(flat != 0)),
    }
    # spatial block means: (grid*cell, grid*cell) -> grid x grid
    h, w = arr.shape
    bh, bw = h // grid, w // grid
    blocks = arr[: bh * grid, : bw * grid].reshape(grid, bh, grid, bw).mean(axis=(1, 3))
    for i in range(grid):
        for j in range(grid):
            s[f"g{i}{j}"] = float(blocks[i, j])
    return s


def extract_one(path_str: str) -> dict | None:
    """Worker: extract features from one FITS file. Returns None on failure."""
    import warnings

    from astropy.io import fits
    warnings.filterwarnings("ignore")
    path = Path(path_str)
    m = FITS_RE.match(path.name)
    if not m:
        return None
    date_s, ch = m.group(1), m.group(2)
    try:
        with fits.open(path, memmap=False) as hdul:
            if len(hdul) < 2 or hdul[1].data is None:
                return None
            arr = np.asarray(hdul[1].data, dtype=np.float64)
            hdr = hdul[1].header
        if arr.shape != (1024, 1024):
            return None
        grid = load_config()["aia"]["grid"]
        s = _stats(arr, grid)
        row = {"date": f"{date_s[:4]}-{date_s[4:6]}-{date_s[6:8]}", "channel": int(ch)}
        row.update({f"c{ch}_{k}": v for k, v in s.items()})
        row["quality"] = int(hdr.get("QUALITY", -1))
        row["date_obs"] = str(hdr.get("DATE-OBS", ""))
        return row
    except Exception:
        return None


def _discover() -> list[str]:
    files = []
    for root in (paths()["aia_193"], paths()["aia_211"]):
        for p in Path(root).rglob("*.fits"):
            if FITS_RE.match(p.name):
                files.append(str(p))
    return sorted(files)


def extract_all(out_name: str = "aia_features.parquet", workers: int | None = None,
                progress_every: int = 500) -> pd.DataFrame:
    """Extract features for every discovered FITS file; resumable via existing output."""
    cfg = load_config()
    workers = workers or cfg["aia"]["extraction_workers"]
    out_path = paths()["processed"] / out_name
    done_dates_ch: set[tuple[str, int]] = set()
    frames = []
    if out_path.exists():
        prev = pd.read_parquet(out_path)
        frames.append(prev)
        done_dates_ch = set(zip(prev["date"], prev["channel"], strict=True))
        print(f"[aia] resuming: {len(done_dates_ch)} date-channel rows already done")

    files = [f for f in _discover()
             if (lambda m: m and (m.group(1)[:4] + "-" + m.group(1)[4:6] + "-" + m.group(1)[6:8], int(m.group(2)))
                 not in done_dates_ch)(FITS_RE.match(Path(f).name))]
    print(f"[aia] {len(files)} files to process with {workers} workers")
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(extract_one, f): f for f in files}
        n_ok = n_fail = 0
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            if r is None:
                n_fail += 1
            else:
                n_ok += 1
                rows.append(r)
            if i % progress_every == 0:
                rate = i / max(time.time() - t0, 1e-9)
                eta = (len(files) - i) / max(rate, 1e-9)
                print(f"[aia] {i}/{len(files)} ok={n_ok} fail={n_fail} eta={eta/60:.1f} min", flush=True)
    print(f"[aia] done: ok={n_ok} fail={n_fail} elapsed={(time.time()-t0)/60:.1f} min")
    if rows:
        frames.append(pd.DataFrame(rows))
    if not frames:
        raise RuntimeError("no AIA features extracted")
    out = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["date", "channel"], keep="last")
    out = out.sort_values(["date", "channel"]).reset_index(drop=True)
    out.to_parquet(out_path, index=False)
    print(f"[aia] wrote {out_path} shape={out.shape}")
    return out


def to_wide(features: pd.DataFrame) -> pd.DataFrame:
    """Pivot long (date, channel) rows -> one row per date with c193_*/c211_* columns."""
    out = None
    for ch in sorted(features["channel"].unique()):
        sub = features[features["channel"] == ch].drop_duplicates(subset=["date"], keep="last")
        sub = sub.set_index("date")
        feat_cols = [c for c in sub.columns if c.startswith(f"c{int(ch)}_")]
        sub = sub[feat_cols]
        out = sub if out is None else out.join(sub, how="outer")
    if out is None:
        # an empty frame has no channels to join; fail loudly instead of
        # raising AttributeError inside pandas
        raise ValueError("to_wide: features table contains no channels")
    return out.reset_index()
