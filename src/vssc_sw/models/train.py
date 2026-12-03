"""Tree model training per horizon (CRIT-1 corrected: y = target_speed_{h}h)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..config import load_config, paths, tree_device
from ..data.omni import load_splits, xy
from ..evaluation.metrics import compute_metrics


def make_model(name: str):
    cfg = load_config()["models"][name]
    if name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(**cfg)
    if name == "xgboost":
        from xgboost import XGBRegressor
        # DEC-046: the canonical tree device comes from config/paths.yaml, with a
        # loud fallback to cpu on a host without a usable CUDA device.
        return XGBRegressor(**{**cfg, "device": tree_device()})
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(**cfg)
    raise ValueError(name)


def _save_predictions(timestamps, y_true, y_pred, path: Path) -> None:
    pd.DataFrame({
        "timestamp": pd.to_datetime(timestamps),
        "y_true": np.asarray(y_true, dtype=float),
        "y_pred": np.asarray(y_pred, dtype=float),
    }).to_parquet(path, index=False)


def train_trees(models=("random_forest", "xgboost", "lightgbm"),
                horizons=None, splits=None) -> dict:
    """Train each model on each horizon with its own target; persist model/metrics/predictions."""
    cfg = load_config()
    horizons = horizons or cfg["run"]["horizons"]
    splits = splits or load_splits()
    meta = splits["meta"]
    out_metrics, out_models = {}, {}
    for mname in models:
        for h in horizons:
            t0 = time.time()
            model = make_model(mname)
            X_tr, y_tr = xy(splits["train"]["df"], meta["feature_cols"], h)
            X_va, y_va = xy(splits["val"]["df"], meta["feature_cols"], h)
            X_te, y_te = xy(splits["test"]["df"], meta["feature_cols"], h)
            model.fit(X_tr, y_tr)
            elapsed = time.time() - t0
            split_metrics = {}
            for sname, Xs, ys in (("train", X_tr, y_tr), ("val", X_va, y_va), ("test", X_te, y_te)):
                pred = model.predict(Xs)
                split_metrics[sname] = compute_metrics(ys, pred)
                if sname in ("val", "test"):
                    _save_predictions(
                        splits[sname]["df"].loc[Xs.index, "timestamp_utc"],
                        ys, pred,
                        paths()["predictions"] / f"{mname}_{h}h_{sname}.parquet",
                    )
            record = {"model": mname, "horizon_h": h, "train_seconds": round(elapsed, 2),
                      "n_features": X_tr.shape[1], "target": f"target_speed_{h}h",
                      "splits": split_metrics}
            out_metrics[f"{mname}_{h}h"] = record
            mpath = paths()["models"] / f"omni_{mname}_{h}h.joblib"
            joblib.dump(model, mpath)
            out_models[f"{mname}_{h}h"] = str(mpath)
            with open(paths()["metrics"] / f"{mname}_{h}h_metrics.json", "w") as f:
                json.dump(record, f, indent=2)
            print(f"[train] {mname} {h}h  test MAE={split_metrics['test']['MAE']:.4f} "
                  f"R2={split_metrics['test']['R2']:.5f}  ({elapsed:.1f}s)", flush=True)
    return {"metrics": out_metrics, "models": out_models}


def train_one(model_name: str, horizon: int, train_df, val_df, test_df, feature_cols):
    """Train a single model/horizon on provided frames (used by Dataset B/C)."""
    model = make_model(model_name)
    X_tr, y_tr = xy(train_df, feature_cols, horizon)
    X_va, y_va = xy(val_df, feature_cols, horizon)
    X_te, y_te = xy(test_df, feature_cols, horizon)
    model.fit(X_tr, y_tr)
    res = {
        "train": compute_metrics(y_tr, model.predict(X_tr)),
        "val": compute_metrics(y_va, model.predict(X_va)),
        "test": compute_metrics(y_te, model.predict(X_te)),
    }
    preds_test = pd.DataFrame({
        "timestamp": test_df.loc[X_te.index, "timestamp_utc"].values,
        "y_true": y_te.values,
        "y_pred": model.predict(X_te),
    })
    return model, res, preds_test
