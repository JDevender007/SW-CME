"""Stage 10: per-parameter forecasting for all four OMNI quantities required by the brief.

Trains persistence, XGBoost and LightGBM for Vsw, Np, |B| and Bz at 1/3/6 h on a
single leak-free feature build, and reports MAE/RMSE/R2/bias, skill vs persistence
and a quiet/active/storm breakdown (RQ1 + RQ4 + brief section 14).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vssc_sw.config import load_config, paths
from vssc_sw.data.multitarget import (
    ACTIVITY_BINS,
    HORIZONS,
    PARAMS,
    add_targets,
    build_features,
    load_omni_clean,
    split_by_years,
)
from vssc_sw.evaluation.metrics import compute_metrics
from vssc_sw.models.train import make_model

MODELS = ("xgboost", "lightgbm")


def _skill(mae_model: float, mae_pers: float) -> float:
    return 100.0 * (mae_pers - mae_model) / mae_pers if mae_pers else float("nan")


def main():
    P = paths()
    cfg = load_config()
    outdir = P["metrics"] / "multitarget"
    outdir.mkdir(parents=True, exist_ok=True)
    mdir = P["models"] / "multitarget"
    mdir.mkdir(parents=True, exist_ok=True)

    src = P["dataset_root"] / "raw" / "Omniweb" / "processed" / "omni_2010_2026_clean.parquet"
    print("=" * 70, flush=True)
    print("STAGE 10 - multi-parameter forecasting (Vsw, Np, |B|, Bz)", flush=True)
    print("=" * 70, flush=True)
    df = load_omni_clean(src)
    print(f"[mt] raw rows: {len(df)}  {df['timestamp_utc'].min()} -> {df['timestamp_utc'].max()}")

    feats, feature_cols = build_features(df)
    print(f"[mt] features: {len(feature_cols)}")

    sy = cfg["run"]["split_years"]
    parts = split_by_years(feats, sy["train_end"], sy["val_end"])
    parts = {k: add_targets(v, HORIZONS) for k, v in parts.items()}
    for k, v in parts.items():
        print(f"[mt] {k}: {len(v)} rows  {v['timestamp_utc'].min()} -> {v['timestamp_utc'].max()}")

    rows = []
    t_all = time.time()
    for param, meta in PARAMS.items():
        for h in HORIZONS:
            tcol = f"target_{param}_{h}h"
            actcol = f"target_flow_speed_kms_{h}h"
            frames = {}
            for s in ("train", "val", "test"):
                d = parts[s]
                d = d.dropna(subset=[tcol, param]).reset_index(drop=True)
                frames[s] = d
            X_tr, y_tr = frames["train"][feature_cols], frames["train"][tcol]
            X_va, y_va = frames["val"][feature_cols], frames["val"][tcol]
            X_te, y_te = frames["test"][feature_cols], frames["test"][tcol]

            # persistence: y(t+h) := y(t)
            pers = {
                "train": compute_metrics(y_tr, frames["train"][param]),
                "val": compute_metrics(y_va, frames["val"][param]),
                "test": compute_metrics(y_te, frames["test"][param]),
            }
            for s in ("train", "val", "test"):
                rows.append({"parameter": param, "label": meta["label"], "unit": meta["unit"],
                             "horizon_h": h, "model": "persistence", "split": s,
                             "skill_vs_persistence": 0.0, **pers[s]})
            mae_pers = pers["test"]["MAE"]

            for mname in MODELS:
                t0 = time.time()
                model = make_model(mname)
                model.fit(X_tr, y_tr)
                elapsed = time.time() - t0
                res = {}
                preds = {}
                for s, Xs, ys in (("train", X_tr, y_tr), ("val", X_va, y_va), ("test", X_te, y_te)):
                    p = model.predict(Xs)
                    res[s] = compute_metrics(ys, p)
                    preds[s] = p
                    rows.append({"parameter": param, "label": meta["label"], "unit": meta["unit"],
                                 "horizon_h": h, "model": mname, "split": s,
                                 "skill_vs_persistence": _skill(res[s]["MAE"], pers[s]["MAE"]),
                                 **res[s]})
                # activity breakdown on the untouched test set
                act = frames["test"][actcol].to_numpy()
                for label, lo, hi in ACTIVITY_BINS:
                    m = (act > lo) & (act <= hi) & np.isfinite(act)
                    if m.sum() < 50:
                        continue
                    mm = compute_metrics(y_te.to_numpy()[m], preds["test"][m])
                    rows.append({"parameter": param, "label": meta["label"], "unit": meta["unit"],
                                 "horizon_h": h, "model": mname, "split": f"test_{label}",
                                 "skill_vs_persistence": float("nan"), **mm})
                pd.DataFrame({"timestamp": frames["test"]["timestamp_utc"],
                              "y_true": y_te.to_numpy(), "y_pred": preds["test"]}
                             ).to_parquet(P["predictions"] / f"mt_{param}_{mname}_{h}h_test.parquet",
                                          index=False)
                import joblib
                joblib.dump(model, mdir / f"{param}_{mname}_{h}h.joblib")
                rec = {"parameter": param, "unit": meta["unit"], "model": mname, "horizon_h": h,
                       "n_features": len(feature_cols), "train_seconds": round(elapsed, 2),
                       "persistence": pers, "splits": res,
                       "skill_vs_persistence_test_pct": _skill(res["test"]["MAE"], mae_pers)}
                with open(outdir / f"{param}_{mname}_{h}h_metrics.json", "w") as f:
                    json.dump(rec, f, indent=2)
                print(f"[mt] {meta['label']:>3s} {h}h {mname:9s} test MAE={res['test']['MAE']:8.3f} "
                      f"R2={res['test']['R2']:7.3f} skill={_skill(res['test']['MAE'], mae_pers):+6.1f}% "
                      f"({elapsed:.1f}s)", flush=True)

    table = pd.DataFrame(rows)
    order = {"persistence": 0, "xgboost": 1, "lightgbm": 2}
    table["_o"] = table["model"].map(order)
    table = table.sort_values(["parameter", "horizon_h", "_o", "split"]).drop(columns="_o")
    table.to_csv(P["results"] / "tables" / "multitarget_metrics.csv", index=False)

    summary = {"n_rows_raw": int(len(df)), "n_features": len(feature_cols),
               "feature_cols": feature_cols, "parameters": PARAMS,
               "split_years": sy,
               "split_rows": {k: int(len(v)) for k, v in parts.items()},
               "elapsed_seconds": round(time.time() - t_all, 1)}
    with open(P["logs"] / "stage10_multitarget.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n[mt] table rows: {len(table)} -> results/tables/multitarget_metrics.csv")
    print("STAGE 10 OK", flush=True)


if __name__ == "__main__":
    main()
