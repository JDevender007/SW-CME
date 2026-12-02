"""Persistence baseline + ensemble (inverse val-MAE weighting)."""
from __future__ import annotations

import json

import pandas as pd

from ..config import load_config, paths
from ..data.omni import load_splits
from ..evaluation.metrics import compute_metrics


def persistence_baseline(splits=None) -> dict:
    """Predict v_sw(t) for target v_sw(t+h) — the standard persistence reference."""
    splits = splits or load_splits()
    out = {}
    for h in load_config()["run"]["horizons"]:
        rec = {"horizon_h": h, "definition": "y_pred(t) = flow_speed_kms(t)"}
        for sname in ("train", "val", "test"):
            df = splits[sname]["df"].dropna(subset=[f"target_speed_{h}h", "flow_speed_kms"])
            rec[sname] = compute_metrics(df[f"target_speed_{h}h"], df["flow_speed_kms"])
            if sname in ("val", "test"):
                pd.DataFrame({
                    "timestamp": df["timestamp_utc"].values,
                    "y_true": df[f"target_speed_{h}h"].values,
                    "y_pred": df["flow_speed_kms"].values,
                }).to_parquet(paths()["predictions"] / f"persistence_{h}h_{sname}.parquet", index=False)
        out[f"persistence_{h}h"] = rec
        with open(paths()["metrics"] / f"persistence_{h}h_metrics.json", "w") as f:
            json.dump(rec, f, indent=2)
        print(f"[persistence] {h}h test MAE={rec['test']['MAE']:.4f} R2={rec['test']['R2']:.5f}")
    return out


def ensemble_rf_xgb(horizons=None) -> dict:
    """Per-horizon inverse-val-MAE weighted ensemble of RF + XGB (weights from val only)."""
    horizons = horizons or load_config()["run"]["horizons"]
    out = {}
    for h in horizons:
        w = {}
        for m in ("random_forest", "xgboost", "lightgbm"):
            with open(paths()["metrics"] / f"{m}_{h}h_metrics.json") as f:
                w[m] = json.load(f)["splits"]["val"]["MAE"]
        # inverse-MAE weights over RF+XGB (design decision documented in MODEL_TRAINING.md)
        members = {m: 1.0 / max(w[m], 1e-9) for m in ("random_forest", "xgboost")}
        total = sum(members.values())
        weights = {m: v / total for m, v in members.items()}
        # val + test ensemble predictions
        rec = {"horizon_h": h, "members": list(weights), "weights": weights,
               "val_member_mae": {m: w[m] for m in weights}}
        for sname in ("val", "test"):
            parts = {}
            for m in weights:
                p = pd.read_parquet(paths()["predictions"] / f"{m}_{h}h_{sname}.parquet")
                parts[m] = p
            y_true = parts["random_forest"]["y_true"].to_numpy()
            # align on identical timestamps (they are — same split frames)
            y_pred = sum(weights[m] * parts[m]["y_pred"].to_numpy() for m in weights)
            rec[sname] = compute_metrics(y_true, y_pred)
            pd.DataFrame({
                "timestamp": parts["random_forest"]["timestamp"],
                "y_true": y_true, "y_pred": y_pred,
            }).to_parquet(paths()["predictions"] / f"ensemble_{h}h_{sname}.parquet", index=False)
        # skill vs persistence on test
        with open(paths()["metrics"] / f"persistence_{h}h_metrics.json") as f:
            pers = json.load(f)["test"]["MAE"]
        rec["skill_vs_persistence_test"] = 1.0 - rec["test"]["MAE"] / pers
        out[f"ensemble_{h}h"] = rec
        with open(paths()["metrics"] / f"ensemble_{h}h_metrics.json", "w") as f:
            json.dump(rec, f, indent=2)
        print(f"[ensemble] {h}h test MAE={rec['test']['MAE']:.4f} "
              f"(RF={w['random_forest']:.3f} XGB={w['xgboost']:.3f}) skill={rec['skill_vs_persistence_test']:.3f}")
    return out
