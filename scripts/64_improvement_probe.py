"""Stage 64 — bounded accuracy-improvement probe (DEC-114).

Pre-registered after the AIA 6-hourly recovery comparison (DEC-113). Frozen
design, written before the first fit:

* rows/features: the stage-49 protocol — core hourly splits, base 64 features,
  direct targets ``target_<param>_<h>h``, train split only for fitting
* candidates per cell: LightGBM (127 leaves, lr 0.02, 2000 rounds), XGBoost
  (depth 8, lr 0.02, 1500 rounds), ExtraTrees (600 trees), and the unweighted
  ensemble of the three
* reference: the committed selected-form predictions from stage 14
  (``results/predictions/v2/``), aligned on timestamp; the comparison is the
  paired 24-row block-bootstrap MAE delta (candidate minus committed, sign
  reported as committed-minus-candidate so positive = candidate helps, the
  stage-49 convention) on identical test rows, validation reported alongside
* measurement only: no adoption under any outcome, the 20 committed cells are
  unchanged, and fitted models are not persisted (they would only pollute the
  model store for a probe whose whole point is that it changes nothing)

Outputs: ``results/exp_52_improvement_probe/{summary.json,cells.csv,predictions/}``.
"""
from __future__ import annotations

import argparse
import json
import math
import numbers
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths, tree_device  # noqa: E402
from vssc_sw.v2 import eval as E  # noqa: E402
from vssc_sw.v2 import multimodal as M  # noqa: E402

SEED = 42
CANDIDATES = ("lgbm_big", "xgb_deep", "extratrees", "ensemble")


def _strict_json(obj):
    """Normalise a result tree to strict RFC-8259 JSON (non-finite -> null)."""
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


def make_candidate(name: str):
    """The three frozen DEC-114 candidate factories (seed 42 throughout)."""
    if name == "lgbm_big":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=2000, learning_rate=0.02, num_leaves=127,
                             subsample=0.8, colsample_bytree=0.8,
                             random_state=SEED, n_jobs=-1, verbosity=-1)
    if name == "xgb_deep":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=1500, learning_rate=0.02, max_depth=8,
                            subsample=0.8, colsample_bytree=0.8,
                            random_state=SEED, n_jobs=-1, tree_method="hist",
                            device=tree_device())
    if name == "extratrees":
        return Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("m", ExtraTreesRegressor(n_estimators=600,
                                                   random_state=SEED, n_jobs=-1))])
    raise ValueError(f"unknown candidate {name!r}")


def _prep(df: pd.DataFrame, feat_cols: list[str], target: str) -> pd.DataFrame:
    """Stage-49 row rule: usable target rows, base features, renamed target."""
    sub = df.loc[df[target].notna(), ["timestamp_utc"] + feat_cols + [target]].copy()
    sub = sub.rename(columns={target: "y"})
    sub["y"] = sub["y"].astype(float)
    return sub.reset_index(drop=True)


def _aligned(committed: pd.DataFrame, probe: pd.DataFrame) -> pd.DataFrame:
    """Inner-join probe predictions to committed ones on timestamp."""
    m = probe.merge(committed, on="timestamp", suffixes=("_probe", "_committed"))
    return m.sort_values("timestamp").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None,
                    help="smoke run: restrict to these cell keys (never used for results)")
    args = ap.parse_args()

    P = paths()
    exp = P["results"] / "exp_52_improvement_probe"
    (exp / "predictions").mkdir(parents=True, exist_ok=True)
    pred_dir = P["predictions"] / "v2"

    print("=" * 70, flush=True)
    print("STAGE 64 — accuracy-improvement probe (DEC-114)", flush=True)
    print("=" * 70, flush=True)

    manifest = json.loads((P["processed"] / "v2" / "manifest_core.json")
                          .read_text(encoding="utf-8"))
    feat_cols = manifest["feature_cols"]
    selected = pd.read_csv(P["results"] / "exp_03_trees" / "selected_models.csv")

    t0 = time.time()
    splits: dict[str, pd.DataFrame] = {}
    for s in ("train", "val", "test"):
        splits[s] = pd.read_parquet(P["processed"] / "v2" / f"ds_core_{s}.parquet")
        print(f"[64] {s}: {len(splits[s]):,} rows", flush=True)

    out: dict = {"stage": 64, "decision": "DEC-114",
                 "design": {
                     "question": ("can stronger capacity / deeper ensembles beat the "
                                  "committed selected forms on identical rows?"),
                     "protocol": ("stage-49 rows, base 64 features, direct targets, "
                                  "train fit only (DEC-114)"),
                     "candidates": {
                         "lgbm_big": "LightGBM leaves=127 lr=0.02 2000 rounds",
                         "xgb_deep": "XGBoost depth=8 lr=0.02 1500 rounds",
                         "extratrees": "ExtraTrees 600 trees (median imputer)",
                         "ensemble": "unweighted mean of the three level predictions"},
                     "reference": ("committed stage-14 selected-form predictions, "
                                   "aligned on timestamp"),
                     "statistic": ("paired MAE delta (committed minus candidate, "
                                   "positive = candidate helps) with a 24-row "
                                   "moving-block bootstrap 95% interval"),
                     "selection": ("none - measurement only; the 20 committed cells "
                                   "are unchanged and no probe model is persisted "
                                   "(DEC-114)")},
                 "cells": {}}

    csv_rows = []
    for _, srow in selected.iterrows():
        param, hz = str(srow["param"]), int(srow["horizon_h"])
        key = f"{param}_{hz}h"
        if args.only and key not in args.only:
            continue
        target = f"target_{param}_{hz}h"
        sel_model = str(srow["selected_model"])
        prep = {s: _prep(splits[s], feat_cols, target) for s in splits}
        X = {s: prep[s][feat_cols].reset_index(drop=True) for s in splits}
        y = {s: prep[s]["y"].to_numpy(dtype=float) for s in splits}
        ts = {s: pd.to_datetime(prep[s]["timestamp_utc"]).to_numpy() for s in splits}

        committed: dict[str, pd.DataFrame] = {}
        align_ok = True
        for s in ("val", "test"):
            path = pred_dir / f"{sel_model}_{param}_{hz}h_{s}.parquet"
            if not path.exists():
                print(f"[64] {key}: committed {s} predictions missing ({path.name})", flush=True)
                align_ok = False
                break
            cp = pd.read_parquet(path)
            cp["timestamp"] = pd.to_datetime(cp["timestamp"])
            committed[s] = cp.rename(columns={"y_pred": "y_pred_committed",
                                              "y_true": "y_true_committed"})
        if not align_ok:
            continue

        level: dict[str, dict[str, np.ndarray]] = {}
        fit_seconds: dict[str, float] = {}
        for cand in ("lgbm_big", "xgb_deep", "extratrees"):
            model = make_candidate(cand)
            t1 = time.time()
            model.fit(X["train"], y["train"])
            fit_seconds[cand] = round(time.time() - t1, 1)
            level[cand] = {"val": np.asarray(model.predict(X["val"]), dtype=float),
                           "test": np.asarray(model.predict(X["test"]), dtype=float)}
        level["ensemble"] = {
            s: np.mean([level[c][s] for c in ("lgbm_big", "xgb_deep", "extratrees")], axis=0)
            for s in ("val", "test")}

        cell = {"param": param, "horizon_h": hz, "selected_committed": sel_model,
                "n_rows": {s: int(len(prep[s])) for s in splits},
                "fit_seconds": fit_seconds, "candidates": {}}
        for cand in CANDIDATES:
            rec: dict = {"fit_seconds": fit_seconds.get(cand)}
            frames: dict[str, pd.DataFrame] = {}
            for s in ("val", "test"):
                probe = pd.DataFrame({"timestamp": ts[s], "y_true_probe": y[s],
                                      "y_pred_probe": level[cand][s]})
                m = _aligned(committed[s], probe)
                frames[s] = m
                yt = m["y_true_committed"].to_numpy(dtype=float)
                yp = m["y_pred_probe"].to_numpy(dtype=float)
                yc = m["y_pred_committed"].to_numpy(dtype=float)
                ydiff = float(np.max(np.abs(yt - m["y_true_probe"].to_numpy(dtype=float)))) \
                    if len(m) else float("nan")
                rec[s] = {"metrics_candidate": E.metrics(yt, yp),
                          "metrics_committed": E.metrics(yt, yc),
                          "paired": M.paired_block_delta(yt, yc, yp),
                          "n_common": int(len(m)), "max_abs_y_true_diff": ydiff}
            cell["candidates"][cand] = rec
            pd.DataFrame({"timestamp": frames["test"]["timestamp"],
                          "y_true": frames["test"]["y_true_committed"],
                          "y_pred_candidate": frames["test"]["y_pred_probe"],
                          "y_pred_committed": frames["test"]["y_pred_committed"]}
                         ).to_parquet(exp / "predictions" / f"{key}_{cand}_test.parquet",
                                      index=False)
            pt = rec["test"]["paired"]
            csv_rows.append({
                "cell": key, "param": param, "horizon_h": hz, "candidate": cand,
                "selected_committed": sel_model,
                "n_test_common": int(rec["test"]["n_common"]),
                "mae_committed_test": rec["test"]["metrics_committed"]["MAE"],
                "mae_candidate_test": rec["test"]["metrics_candidate"]["MAE"],
                "r2_committed_test": rec["test"]["metrics_committed"].get("R2"),
                "r2_candidate_test": rec["test"]["metrics_candidate"].get("R2"),
                "test_delta_mae": pt["delta"], "ci_low": pt["ci"][0], "ci_high": pt["ci"][1],
                "significant": bool(np.isfinite(pt["delta"])
                                    and not (pt["ci"][0] <= 0.0 <= pt["ci"][1])),
                "val_delta_mae": rec["val"]["paired"]["delta"],
            })
            print(f"[64] {key:28s} {cand:11s} MAE {pt['mae_omni']:.3f} -> "
                  f"{pt['mae_fused']:.3f} (delta {pt['delta']:+.3f}, "
                  f"CI {pt['ci'][0]:+.3f}..{pt['ci'][1]:+.3f})", flush=True)
        out["cells"][key] = cell

    tally = {}
    for cand in CANDIDATES:
        deltas = [c["candidates"][cand]["test"]["paired"]
                  for c in out["cells"].values() if cand in c["candidates"]]
        sig = [d for d in deltas
               if np.isfinite(d["delta"]) and not (d["ci"][0] <= 0.0 <= d["ci"][1])]
        tally[cand] = {
            "n_cells": len(deltas),
            "n_significant": len(sig),
            "n_candidate_helps": int(sum(1 for d in sig if d["delta"] > 0)),
            "n_candidate_hurts": int(sum(1 for d in sig if d["delta"] < 0)),
            "median_delta_mae": float(np.median([d["delta"] for d in deltas
                                                 if np.isfinite(d["delta"])])) if deltas else None,
        }
    out["tally"] = tally
    out["elapsed_s"] = round(time.time() - t0, 1)

    with open(exp / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_strict_json(out), f, indent=2, allow_nan=False)
    pd.DataFrame(csv_rows).to_csv(exp / "cells.csv", index=False)
    print(f"[64] {len(out['cells'])} cells x {len(CANDIDATES)} candidates in "
          f"{out['elapsed_s']:.0f}s -> {exp}", flush=True)
    for cand, t in tally.items():
        print(f"[64] {cand:11s} helps {t['n_candidate_helps']}/20 "
              f"hurts {t['n_candidate_hurts']}/20 significant, "
              f"median delta {t['median_delta_mae']}", flush=True)
    print("STAGE 64 OK", flush=True)


if __name__ == "__main__":
    main()
