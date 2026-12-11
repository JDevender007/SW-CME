"""STEREO feature extraction support (stage 54, DEC-093).

DEC-093 freezes the design: decode each verified STEREO browse JP2, resize to
the DEC-072 frame size (1024x1024; INTER_AREA down, INTER_LINEAR up), then
apply the coronagraph module's extractor and geometry **verbatim**. Physical
radii differ by instrument; columns are instrument-prefixed downstream and no
cross-instrument physical equivalence is claimed. Resized copies are PNGs
under data/processed/stereo_resized/ so the raw corpus stays untouched and
`coronagraph.build_table` can consume them through its normal path.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FRAME_SIZE = 1024
INSTRUMENTS_A = ("stereo_a_cor1", "stereo_a_cor2")
INSTRUMENTS_B = ("stereo_b_cor1", "stereo_b_cor2")
INSTRUMENTS_ALL = INSTRUMENTS_A + INSTRUMENTS_B


def resize_array(img: np.ndarray, size: int = FRAME_SIZE) -> np.ndarray:
    """Resize a 2-D decoded frame to ``size`` x ``size`` (dtype preserved)."""
    import cv2

    if img.ndim == 3:
        img = img[..., 0]
    h, w = img.shape[:2]
    if (h, w) == (size, size):
        return img
    interp = cv2.INTER_AREA if max(h, w) > size else cv2.INTER_LINEAR
    return cv2.resize(img, (size, size), interpolation=interp)


def read_frame_resized(path: str | Path, size: int = FRAME_SIZE) -> np.ndarray:
    """Decode one JP2 to a float32 ``size`` x ``size`` grayscale array."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"unreadable frame: {path}")
    return resize_array(img, size).astype(np.float32)


def _resize_task(task: tuple[str, str]) -> tuple[str, str, str]:
    """Pool worker: write a resized PNG copy; return (src, dst, native_shape)."""
    import cv2

    src, dst = task
    img = cv2.imread(src, cv2.IMREAD_UNCHANGED)
    if img is None:
        return src, dst, "unreadable"
    if img.ndim == 3:
        img = img[..., 0]
    native = f"{img.shape[0]}x{img.shape[1]}"
    out = resize_array(img, FRAME_SIZE)
    p = Path(dst)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        tmp = p.with_name(p.name + ".tmp.png")
        if not cv2.imwrite(str(tmp), out):
            return src, dst, f"write-failed:{native}"
        tmp.replace(p)
    return src, dst, native


def write_resized_copies(tasks: list[tuple[str, str]], workers: int = 8) -> dict[str, str]:
    """Resize-copy every (src, dst) pair in parallel; return shape per source."""
    from concurrent.futures import ProcessPoolExecutor

    shapes: dict[str, str] = {}
    if workers and workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for src, _dst, shape in pool.map(_resize_task, tasks, chunksize=16):
                shapes[src] = shape
    else:
        for task in tasks:
            src, _dst, shape = _resize_task(task)
            shapes[src] = shape
    return shapes


def frames_frame(manifest: pd.DataFrame, instrument: str,
                 stereo_root: Path, resized_root: Path) -> pd.DataFrame:
    """Stage-46-style frames table for one instrument from the stereo manifest."""
    man = manifest[(manifest["instrument"] == instrument)
                   & (manifest["status"] == "verified")].copy()
    man = man[man["file"].astype(str) != ""]
    man["obs_time"] = pd.to_datetime(man["obs_time"], utc=True, errors="coerce")
    man["target_date"] = pd.to_datetime(man["target_date"], utc=True, errors="coerce")
    man = man.dropna(subset=["obs_time"]).sort_values(["obs_time", "target_date"])
    man = man.drop_duplicates(subset=["image_id"], keep="first")
    frames = man[["sample_id", "instrument", "image_id", "target_date",
                  "obs_time", "file"]].copy()
    frames = frames.sort_values("obs_time").reset_index(drop=True)
    # deterministic per-row resized names in obs_time order
    frames["path"] = [resized_root / f"{instrument}_{i:06d}.png"
                      for i in range(len(frames))]
    return frames
