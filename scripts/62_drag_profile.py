"""Stage 62 — ambient-profile drag variant completing item 5 (DEC-107).

The DEC-099 drag model holds the ambient wind constant at its pre-event
value. This stage replaces it with a time-varying ambient profile: the OMNI
speed one Carrington rotation earlier along the trajectory (causal for all
primary transits, DEC-107). Gamma is refitted on train only from the frozen
DEC-099 grid; test is scored once and paired against stage-58 constant-w
drag, the frozen median and frozen LightGBM on identical rows. This is a
measured-recurrence profile proxy — not an ENLIL/WSA run (DEC-107 honesty
note). No adoption under any outcome.

Outputs: ``results/exp_49_drag_profile/{summary.json,predictions/}``.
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
from vssc_sw.v2.drag_model import (  # noqa: E402
    ambient_profile_matrix,
    fit_gamma_profile,
    transit_hours_drag_profile,
)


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
    exp = P["results"] / "exp_49_drag_profile"
    (exp / "predictions").mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 62 — ambient-profile drag (DEC-107)", flush=True)
    print("=" * 70, flush=True)

    omni = load_omni()
    df = A.load_matched(P["cme_dir"], label_set="primary")
    y = df["transit_hours"].to_numpy(dtype=float)
    split = df["split"].to_numpy()
    idx = {s: np.flatnonzero(split == s) for s in ("train", "val", "test")}
    v0 = df["linear_speed_kms"].to_numpy(dtype=float)

    W = ambient_profile_matrix(df["t"], omni["timestamp_utc"],
                               omni["flow_speed_kms"].to_numpy(dtype=float))
    print(f"[62] ambient profile matrix {W.shape} (Carrington-shifted OMNI)", flush=True)

    fit = fit_gamma_profile(v0[idx["train"]], W[idx["train"]], y[idx["train"]])
    gamma = fit["gamma"]
    print(f"[62] gamma selected on train: {gamma:.3e} /km (train MAE {fit['train_mae_h']:.2f} h)",
          flush=True)

    pred_all = transit_hours_drag_profile(v0, W, gamma)
    rec: dict = {"gamma_per_km": gamma, "train_mae_h": fit["train_mae_h"],
                 "gamma_curve": fit["curve"], "splits": {}, "paired_test": {}}
    for s in ("train", "val", "test"):
        rec["splits"][s] = A._score(y[idx[s]], pred_all[idx[s]])

    exp10 = P["results"] / "exp_10_cme_arrival"
    exp45 = P["results"] / "exp_45_drag_model/predictions"
    te = idx["test"]
    ts_te = pd.DatetimeIndex(pd.to_datetime(df["t"].to_numpy()[te], utc=True))

    def _aligned(path: Path, col: str) -> np.ndarray:
        bdf = pd.read_parquet(path)
        bmap = dict(zip(pd.to_datetime(bdf["timestamp"], utc=True), bdf[col], strict=False))
        return np.array([bmap.get(t, np.nan) for t in ts_te], dtype=float)

    refs = {
        "median": _aligned(exp10 / "arrival_primary_median_test.parquet", "y_pred"),
        "lightgbm": _aligned(exp10 / "arrival_primary_lightgbm_test.parquet", "y_pred"),
        "drag_const_w": _aligned(exp45 / "primary_drag_test.parquet", "y_pred_drag"),
    }
    for arm, base_pred in refs.items():
        rec["paired_test"][arm] = A._paired_delta(y[te], base_pred, pred_all[te])
        d = rec["paired_test"][arm]
        print(f"[62] paired vs {arm:12s}: delta={d['delta_mae']:+.2f}h "
              f"CI [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]", flush=True)

    pd.DataFrame({
        "timestamp": ts_te.to_numpy(),
        "event_id": df["event_id"].to_numpy()[te],
        "y_true": y[te],
        "y_pred_drag_profile": pred_all[te],
        "v0_kms": v0[te],
    }).to_parquet(exp / "predictions" / "primary_drag_profile_test.parquet", index=False)

    out = {"stage": 62, "decision": "DEC-107",
           "design": {"profile": "OMNI speed one Carrington rotation (27.2753 d) earlier, "
                                 "linearly interpolated; causal for transit < 27 d",
                      "gamma_selection": "train MAE only, DEC-099 frozen grid",
                      "scope_note": "measured-recurrence profile proxy; not an ENLIL/WSA run (DEC-107)"},
           "result": rec}
    with open(exp / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_strict_json(out), f, indent=2, allow_nan=False)
    print(f"[62] test MAE={rec['splits']['test']['MAE']:.2f}h "
          f"within12={rec['splits']['test']['within_12h']:.1%} -> {exp}", flush=True)
    print("STAGE 62 OK", flush=True)


if __name__ == "__main__":
    main()
