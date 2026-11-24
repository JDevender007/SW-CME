"""Stage 04: full-scale AIA feature extraction (11,300 FITS, parallel, resumable)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vssc_sw.data.aia import extract_all, to_wide


def main():
    long = extract_all(out_name="aia_features_long.parquet")
    wide = to_wide(long)
    out = Path(__file__).resolve().parents[1] / "data" / "processed" / "aia_features.parquet"
    wide.to_parquet(out, index=False)
    print(f"[aia] wide features: {wide.shape} -> {out}")
    print(f"[aia] dates covered: {wide['date'].nunique()} "
          f"({wide['date'].min()} .. {wide['date'].max()})")
    print("STAGE 04 OK")


if __name__ == "__main__":
    main()
