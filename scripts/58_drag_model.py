"""Stage 58 — drag-based arrival baseline (DEC-099).

Integrates the 1-D drag equation per primary event (v0 = CDAW linear speed,
w = OMNI speed at eruption, train-median fallback). gamma is selected on
train events only from the frozen DEC-099 grid; validation/test are scored
once with that gamma and paired against the frozen median/physics/LightGBM
arms on identical test rows. No adoption under any outcome.

Outputs: ``results/exp_45_drag_model/{summary.json,predictions/}``.
"""
from __future__ import annotations

import json
import math
import numbers
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import arrival as A  # noqa: E402
from vssc_sw.v2.dataset import load_omni  # noqa: E402
from vssc_sw.v2.drag_model import GAMMA_GRID, fit_gamma, transit_hours_drag  # noqa: E402


def _strict_json(obj):
    if isinstance(obj, dict):
        return {str(k): _strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_strict_json(v) for v in obj]
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, numbers.Integral):
        return int(obj)
    if isinstance(obj, numbers.Real):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj


def main() -> None:
    P = paths()
    exp = P["results"] / "exp_45_drag_model"
    (exp / "predictions").mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 58 — drag-based arrival baseline (DEC-099)", flush=True)
    print("=" * 70, flush=True)

    omni = load_omni()
    df = A.load_matched(P["cme_dir"], label_set="primary")
    y = df["transit_hours"].to_numpy(dtype=float)
    split = df["split"].to_numpy()
    idx = {s: np.flatnonzero(split == s) for s in ("train", "val", "test")}

    series = omni.set_index("timestamp_utc")["flow_speed_kms"].astype(float)
    # ambient wind as-of the event: last hourly OMNI obs at-or-before t (2 h tol).
    # An exact-hour reindex matches nothing (catalogue times carry minutes/seconds);
    # DEC-101 records this correction to DEC-099's wording.
    ev = pd.DataFrame({"t": pd.to_datetime(df["t"], utc=True)}).sort_values("t")
    merged = pd.merge_asof(ev, series.rename("w").reset_index(),
                           left_on="t", right_on="timestamp_utc",
                           direction="backward", tolerance=pd.Timedelta(hours=2))
    w_by_time = dict(zip(merged["t"], merged["w"], strict=False))
    w_raw = np.array([w_by_time.get(pd.Timestamp(t), np.nan)
                      for t in pd.to_datetime(df["t"], utc=True)], dtype=float)
    fallback = float(np.nanmedian(w_raw[idx["train"]]))
    w = np.where(np.isfinite(w_raw), w_raw, fallback)
    v0 = df["linear_speed_kms"].to_numpy(dtype=float)
    print(f"[58] ambient w: as-of matches={int(np.isfinite(w_raw).sum())}/{len(w_raw)} "
          f"fallback={fallback:.1f} km/s", flush=True)

    fit = fit_gamma(v0[idx["train"]], w[idx["train"]], y[idx["train"]])
    gamma = fit["gamma"]
    print(f"[58] gamma selected on train: {gamma:.3e} /km (train MAE {fit['train_mae_h']:.2f} h)",
          flush=True)

    pred_all = transit_hours_drag(v0, w, gamma)
    rec: dict = {"gamma_per_km": gamma, "train_mae_h": fit["train_mae_h"],
                 "gamma_curve": fit["curve"], "splits": {}, "paired_test": {}}
    for s in ("train", "val", "test"):
        rec["splits"][s] = A._score(y[idx[s]], pred_all[idx[s]])

    exp10 = P["results"] / "exp_10_cme_arrival"
    te = idx["test"]
    ts_te = pd.DatetimeIndex(pd.to_datetime(df["t"].to_numpy()[te], utc=True))
    for arm in ("median", "physics", "lightgbm"):
        bdf = pd.read_parquet(exp10 / f"arrival_primary_{arm}_test.parquet")
        bmap = dict(zip(pd.to_datetime(bdf["timestamp"], utc=True), bdf["y_pred"], strict=False))
        base_pred = np.array([bmap.get(t, np.nan) for t in ts_te], dtype=float)
        rec["paired_test"][arm] = A._paired_delta(y[te], base_pred, pred_all[te])
        print(f"[58] paired vs {arm:9s}: delta={rec['paired_test'][arm]['delta_mae']:+.2f}h "
              f"CI [{rec['paired_test'][arm]['ci'][0]:+.2f}, {rec['paired_test'][arm]['ci'][1]:+.2f}]",
              flush=True)

    pd.DataFrame({
        "timestamp": ts_te.to_numpy(),
        "event_id": df["event_id"].to_numpy()[te],
        "y_true": y[te],
        "y_pred_drag": pred_all[te],
        "v0_kms": v0[te], "w_kms": w[te],
    }).to_parquet(exp / "predictions" / "primary_drag_test.parquet", index=False)

    out = {"stage": 58, "decision": "DEC-099",
           "design": {"gamma_grid_per_km": list(GAMMA_GRID),
                      "selection": "gamma by train MAE only (DEC-099)",
                      "ambient_w": "OMNI flow speed at event hour, train-median fallback"},
           "ambient_fallback_kms": fallback,
           "ambient_exact_matches": int(np.isfinite(w_raw).sum()),
           "result": rec}
    with open(exp / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_strict_json(out), f, indent=2, allow_nan=False)
    print(f"[58] test MAE={rec['splits']['test']['MAE']:.2f}h within12={rec['splits']['test']['within_12h']:.1%} "
          f"-> {exp}", flush=True)
    print("STAGE 58 OK", flush=True)


if __name__ == "__main__":
    main()
