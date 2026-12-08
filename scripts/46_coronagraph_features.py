"""Stage 46 - coronagraph frame features (DEC-072, S-07).

Reads the verified frames DEC-070 acquired, extracts the frozen feature row for
each one (``vssc_sw.v2.coronagraph``), and writes:

* ``data/processed/coronagraph_features.parquet`` - one row per distinct frame;
* ``results/exp_33_coronagraph/summary.json`` - shape, coverage, quality counts
  and the per-feature distribution, computed from the written table;
* ``results/exp_33_coronagraph/coverage.csv`` - frames per year against the
  daily grid, so a coverage hole is visible rather than implied.

The stage is a pure function of the manifest and the raw frames: it always
rebuilds, never appends, so a re-run on the same corpus reproduces the table
bit for bit (DEC-044). Frames that fail to decode are counted and named, never
silently dropped from the tally.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import coronagraph as C  # noqa: E402

EXP = "exp_33_coronagraph"


def summarise(tab: pd.DataFrame, stats: dict, instrument: str) -> dict:
    feats = C.feature_columns(tab)
    per_feature = {}
    for c in feats:
        s = pd.to_numeric(tab[c], errors="coerce")
        per_feature[c] = {
            "n": int(s.notna().sum()),
            "nan_frac": float(s.isna().mean()) if len(s) else 1.0,
            "min": float(s.min()) if s.notna().any() else None,
            "median": float(s.median()) if s.notna().any() else None,
            "max": float(s.max()) if s.notna().any() else None,
        }
    quality = tab["quality"].value_counts().to_dict() if "quality" in tab else {}
    cov = C.coverage_by_year(tab)
    gaps = pd.to_numeric(tab["gap_hours"], errors="coerce").dropna() if len(tab) else pd.Series(dtype=float)
    return {
        "stage": 46,
        "decision": "DEC-072",
        "instrument": instrument,
        "n_frames": int(len(tab)),
        "n_features": len(feats),
        "features": feats,
        "source": stats,
        "quality_counts": {str(k): int(v) for k, v in quality.items()},
        "first_obs": str(tab["obs_time"].min()) if len(tab) else None,
        "last_obs": str(tab["obs_time"].max()) if len(tab) else None,
        "coverage_years": int((cov["frames"] > 0).sum()) if len(cov) else 0,
        "gap_hours_median": float(gaps.median()) if len(gaps) else None,
        "gap_hours_p95": float(gaps.quantile(0.95)) if len(gaps) else None,
        "per_feature": per_feature,
        "geometry": {"frame_shape": list(C.FRAME_SHAPE), "r_in_px": C.R_IN,
                     "r_out_px": C.R_OUT, "rings": C.N_RINGS,
                     "sectors": C.N_SECTORS, "bands": C.N_BANDS,
                     "max_age_hours": C.MAX_AGE_HOURS},
        "note": ("Display-space ratios: every radiance-like feature is divided by "
                 "the frame's own annulus median, so no absolute photometry is "
                 "claimed (DEC-072)."),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 46 - coronagraph features")
    ap.add_argument("--instrument", default="lasco_c2")
    ap.add_argument("--limit", type=int, default=0,
                    help="only the first N frames (smoke run; never used for results)")
    ap.add_argument("--workers", type=int, default=8,
                    help="decode workers; the table is assembled in frame order")
    args = ap.parse_args()

    P = paths()
    root = Path(P["coronagraph_dir"])
    exp = Path(P["results"]) / EXP
    exp.mkdir(parents=True, exist_ok=True)
    out_parquet = Path(P["processed"]) / "coronagraph_features.parquet"

    print("=" * 70, flush=True)
    print("STAGE 46 - coronagraph frame features (DEC-072)", flush=True)
    print("=" * 70, flush=True)

    frames = C.load_manifest_frames(root, instrument=args.instrument)
    print(f"[46] {len(frames)} distinct verified {args.instrument} frames "
          f"({frames['obs_time'].min()} .. {frames['obs_time'].max()})", flush=True)
    if not len(frames):
        raise SystemExit("[46] no verified frames - run scripts/download_coronagraph.py first")

    tab, stats = C.build_table(frames, limit=args.limit, workers=args.workers)
    if not len(tab):
        raise SystemExit("[46] every frame failed to decode")

    tmp = out_parquet.with_suffix(".parquet.tmp")
    tab.to_parquet(tmp, index=False)
    tmp.replace(out_parquet)

    summary = summarise(tab, stats, args.instrument)
    with open(exp / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    cov = C.coverage_by_year(tab)
    cov.to_csv(exp / "coverage.csv", index=False)

    print(f"[46] wrote {out_parquet} ({len(tab)} rows x {summary['n_features']} features)",
          flush=True)
    print(f"[46] coverage: {summary['coverage_years']} year(s) with frames, "
          f"{tab['obs_time'].min()} .. {tab['obs_time'].max()}", flush=True)
    print(f"[46] quality: {summary['quality_counts']}; unreadable frames: "
          f"{stats['frames_failed']}", flush=True)
    print(f"[46] gap between consecutive used frames: median "
          f"{summary['gap_hours_median']:.1f} h, p95 {summary['gap_hours_p95']:.1f} h",
          flush=True)
    print("STAGE 46 OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
