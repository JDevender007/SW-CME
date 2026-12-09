"""Stage 50 — capacity probe: do tripled boosting rounds help? (DEC-080).

Frozen design, pre-registered before the first fit exists:

* rows: the core hourly dataset, target = ``target_<param>_<h>h`` (direct)
* arms: frozen ``make_model`` form vs the identical form with n_estimators
  multiplied by three (LightGBM 600->1800, XGBoost 500->1500), same rows
* forms: LightGBM and XGBoost only (DEC-080 records why Random Forest is out)
* statistic: paired MAE difference (frozen minus boosted) with a 24-row
  moving-block bootstrap 95 % interval; the test split is read once per cell
* no selection, no adoption, no endorsed accuracy target: the 20 committed
  cells keep their models whatever the tally says

Stage 33 already predicts a null (saturation curves flatten; linear optimum
matches the shipped model in 8 of 20 tasks). This probe settles the round-count
question empirically instead of arguing it.

Outputs: ``results/exp_37_capacity_probe/{summary.json,cells.csv,predictions/}``.
"""
from __future__ import annotations

import argparse
import json
import math
import numbers
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import eval as E  # noqa: E402
from vssc_sw.v2 import multimodal as M  # noqa: E402
from vssc_sw.v2.capacity_probe import BOOST_FACTOR, make_capacity_model  # noqa: E402
from vssc_sw.v2.models import make_model  # noqa: E402
from vssc_sw.v2.rate_features import PARAM_ORDER  # noqa: E402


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


def cells_from_manifest(manifest: dict) -> list[tuple[str, int, str]]:
    """``(parameter, horizon, target_column)`` in a fixed, readable order."""
    out = []
    for col in manifest["target_cols"]:
        param, hz = col[len("target_"):].rsplit("_", 1)
        out.append((param, int(hz.rstrip("h")), col))
    out.sort(key=lambda r: (PARAM_ORDER.index(r[0]) if r[0] in PARAM_ORDER else 99, r[1]))
    return out


def prepare(df: pd.DataFrame, feat_cols: list[str], target: str) -> pd.DataFrame:
    """Rows with a usable target, carrying the base feature columns."""
    sub = df.loc[df[target].notna(), ["timestamp_utc"] + feat_cols + [target]].copy()
    sub = sub.rename(columns={target: "y"})
    sub["y"] = sub["y"].astype(float)
    return sub.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--forms", nargs="+", default=["lightgbm", "xgboost"])
    ap.add_argument("--only", nargs="*", default=None,
                    help="smoke run: restrict to these cell keys (never used for results)")
    args = ap.parse_args()

    P = paths()
    exp = P["results"] / "exp_37_capacity_probe"
    (exp / "predictions").mkdir(parents=True, exist_ok=True)
    model_dir = P["models"] / "v2" / "capacity"
    model_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 50 — capacity probe (tripled boosting rounds, DEC-080)", flush=True)
    print("=" * 70, flush=True)

    manifest = json.loads((P["processed"] / "v2" / "manifest_core.json")
                          .read_text(encoding="utf-8"))
    feat_cols = manifest["feature_cols"]
    cells = cells_from_manifest(manifest)

    t0 = time.time()
    splits = {s: pd.read_parquet(P["processed"] / "v2" / f"ds_core_{s}.parquet")
              for s in ("train", "val", "test")}

    out: dict = {"stage": 50, "decision": "DEC-080",
                 "design": {
                     "question": ("do tripled boosting rounds improve the frozen "
                                  "LightGBM/XGBoost forms on identical rows?"),
                     "arms": ["frozen", f"boosted_x{BOOST_FACTOR}"],
                     "forms": list(args.forms),
                     "statistic": ("paired MAE difference (frozen minus boosted) with a "
                                   "24-row moving-block bootstrap 95% interval"),
                     "selection": ("none - both arms and forms are reported; the 20 committed "
                                   "cells are unchanged (DEC-080)")},
                 "boost_factor": BOOST_FACTOR,
                 "cells": {}}

    csv_rows = []
    for param, hz, target in cells:
        key = f"{param}_{hz}h"
        if args.only and key not in args.only:
            continue
        prep = {s: prepare(splits[s], feat_cols, target) for s in splits}
        n_rows = {s: int(len(prep[s])) for s in splits}
        if n_rows["train"] < 100 or n_rows["test"] < 100:
            print(f"[50] {key}: too few rows, skipped", flush=True)
            continue

        X = {s: prep[s][feat_cols].reset_index(drop=True) for s in splits}
        y = {s: prep[s]["y"].to_numpy(dtype=float) for s in splits}

        cell = {"param": param, "horizon_h": hz, "n_rows": n_rows, "models": {}}
        for form in args.forms:
            rec = {}
            preds = {}
            for arm, factory in (("frozen", make_model), ("boosted", make_capacity_model)):
                model = factory(form)
                model.fit(X["train"], y["train"])
                joblib.dump(model, model_dir / f"{key}_{form}_{arm}.joblib")
                p = {"val": model.predict(X["val"]), "test": model.predict(X["test"])}
                preds[arm] = p
                rec[arm] = {"val": E.metrics(y["val"], p["val"]),
                            "test": E.metrics(y["test"], p["test"])}
            rec["paired"] = M.paired_block_delta(y["test"], preds["frozen"]["test"],
                                                 preds["boosted"]["test"])
            rec["val_delta"] = float(rec["frozen"]["val"]["MAE"] - rec["boosted"]["val"]["MAE"])
            rec["test_delta_mae"] = float(rec["frozen"]["test"]["MAE"] -
                                          rec["boosted"]["test"]["MAE"])
            cell["models"][form] = rec

            pd.DataFrame({"timestamp": prep["test"]["timestamp_utc"].to_numpy(),
                          "y_true": y["test"],
                          "y_pred_frozen": preds["frozen"]["test"],
                          "y_pred_boosted": preds["boosted"]["test"]}).to_parquet(
                exp / "predictions" / f"{key}_{form}.parquet", index=False)

            d = rec["paired"]
            print(f"[50] {key:28s} {form:9s} n={d['n']:6d} "
                  f"MAE {d['mae_omni']:.3f} -> {d['mae_fused']:.3f} "
                  f"(delta {d['delta']:+.3f}, CI {d['ci'][0]:+.3f}..{d['ci'][1]:+.3f})",
                  flush=True)
            csv_rows.append({
                "cell": key, "param": param, "horizon_h": hz, "form": form,
                "n_test": int(d["n"]),
                "mae_frozen_test": rec["frozen"]["test"]["MAE"],
                "mae_boosted_test": rec["boosted"]["test"]["MAE"],
                "val_delta": rec["val_delta"],
                "test_delta_mae": rec["test_delta_mae"],
                "paired_delta": d["delta"], "ci_low": d["ci"][0], "ci_high": d["ci"][1],
                "significant": bool(np.isfinite(d["delta"])
                                     and not (d["ci"][0] <= 0.0 <= d["ci"][1])),
            })
        out["cells"][key] = cell

    # a small, derived tally so the report cannot drift from the artefact
    tally = {}
    for form in args.forms:
        deltas = [c["models"][form]["paired"] for c in out["cells"].values()]
        sig = [d for d in deltas
               if np.isfinite(d["delta"]) and not (d["ci"][0] <= 0.0 <= d["ci"][1])]
        tally[form] = {
            "n_cells": len(deltas),
            "n_significant": len(sig),
            "n_boost_help": int(sum(1 for d in sig if d["delta"] > 0)),
            "n_boost_hurt": int(sum(1 for d in sig if d["delta"] < 0)),
            "median_delta": float(np.median([d["delta"] for d in deltas
                                             if np.isfinite(d["delta"])])) if deltas else float("nan"),
        }
    out["tally"] = tally
    out["elapsed_s"] = round(time.time() - t0, 1)

    with open(exp / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_strict_json(out), f, indent=2, allow_nan=False)
    pd.DataFrame(csv_rows).to_csv(exp / "cells.csv", index=False)
    print(f"[50] {len(out['cells'])} cells x {len(args.forms)} forms in "
          f"{out['elapsed_s']:.0f}s -> {exp}", flush=True)
    print("STAGE 50 OK", flush=True)


if __name__ == "__main__":
    main()
