"""CME arrival-time (transit hours) models — separate module, never conflated with v_sw models."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from ..config import paths
from ..data.cme import feature_frame, scope_events
from ..evaluation.metrics import compute_metrics
from .train import make_model


def train_cme(models=("random_forest", "xgboost")) -> dict:
    events = scope_events()
    feats, y, cols = feature_frame(events)          # drops rows with NaN features/target
    dfm = events.loc[feats.index].reset_index(drop=True)   # aligned event rows
    n = len(dfm)
    n_tr, n_va = int(n * 0.70), int(n * 0.15)       # chronological 70/15/15 by arrival_time
    splits = {
        "train": (feats.iloc[:n_tr], y.iloc[:n_tr], dfm.iloc[:n_tr]),
        "val": (feats.iloc[n_tr:n_tr + n_va], y.iloc[n_tr:n_tr + n_va], dfm.iloc[n_tr:n_tr + n_va]),
        "test": (feats.iloc[n_tr + n_va:], y.iloc[n_tr + n_va:], dfm.iloc[n_tr + n_va:]),
    }

    out = {
        "n_events_scope": int(n),
        "feature_cols": cols,
        "split_counts": {k: len(v[0]) for k, v in splits.items()},
        "split_range": {k: [str(v[2]["arrival_time"].min()), str(v[2]["arrival_time"].max())]
                        for k, v in splits.items()},
        "note": "Transit-time prediction from CDAW eruption-time features; "
                "separate from solar-wind v_sw forecasting models.",
    }
    med = float(np.median(splits["train"][1]))
    for mname in models:
        model = make_model(mname)
        model.fit(splits["train"][0], splits["train"][1])
        joblib.dump(model, paths()["models"] / f"cme_{mname}.joblib")
        rec = {"model": mname, "target": "transit_hours",
               "median_baseline_train_h": med, "splits": {}}
        for sname, (Xs, ys, ev) in splits.items():
            pred = model.predict(Xs)
            rec["splits"][sname] = compute_metrics(ys, pred)
            pd.DataFrame({
                "arrival_time": ev["arrival_time"].to_numpy(),
                "y_true": ys.to_numpy(), "y_pred": pred,
            }).to_parquet(paths()["predictions"] / f"cme_{mname}_{sname}.parquet", index=False)
        rec["splits"]["test_median"] = compute_metrics(
            splits["test"][1], np.full(len(splits["test"][1]), med))
        out[mname] = rec
        with open(paths()["metrics"] / f"cme_{mname}_metrics.json", "w") as f:
            json.dump(rec, f, indent=2)
        print(f"[cme] {mname}: test MAE={rec['splits']['test']['MAE']:.2f}h "
              f"R2={rec['splits']['test']['R2']:.3f} (median baseline "
              f"MAE={rec['splits']['test_median']['MAE']:.2f}h)")
    with open(paths()["metrics"] / "cme_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    return out
