"""Stage 49 — rate-of-change features experiment (DEC-078, work item W-06).

Frozen design, pre-registered before the first fit exists:

* rows: the core hourly dataset, one row per timestamp, target = ``target_<param>_<h>h``
* rate block: 20 first differences ``x(t) - x(t-k)`` (4 parameters x lags
  1/3/6/12/24 h) built from columns the 64-feature dataset already carries
* arms: base 64 features (A) vs base + rates (B), scored on the **same rows**
* forms: the frozen ``make_model`` ridge and LightGBM (stages 13/14)
* statistic: paired row-level MAE difference (A minus B) with a 24-row
  moving-block bootstrap 95 % interval; the test split is read once per cell
* no selection and no adoption: the 20 committed cells keep their models

The a-priori expectation is recorded in DEC-078: the differences lie in the
span of the existing columns, so ridge cannot gain information from them.

Outputs: ``results/exp_36_rate_of_change/{summary.json,cells.csv,predictions/}``.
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
from vssc_sw.v2.models import make_model  # noqa: E402
from vssc_sw.v2.rate_features import (  # noqa: E402
    PARAM_ORDER,
    add_rate_features,
    rate_columns,
)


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


def prepare(df: pd.DataFrame, feat_cols: list[str], rate_cols: list[str],
            target: str) -> pd.DataFrame:
    """Rows with a usable target, carrying base and rate columns."""
    sub = df.loc[df[target].notna(), ["timestamp_utc"] + feat_cols + rate_cols + [target]].copy()
    sub = sub.rename(columns={target: "y"})
    sub["y"] = sub["y"].astype(float)
    return sub.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--forms", nargs="+", default=["ridge", "lightgbm"])
    ap.add_argument("--only", nargs="*", default=None,
                    help="smoke run: restrict to these cell keys (never used for results)")
    args = ap.parse_args()

    P = paths()
    exp = P["results"] / "exp_36_rate_of_change"
    (exp / "predictions").mkdir(parents=True, exist_ok=True)
    model_dir = P["models"] / "v2" / "rate"
    model_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 49 — rate-of-change features (W-06, DEC-078)", flush=True)
    print("=" * 70, flush=True)

    manifest = json.loads((P["processed"] / "v2" / "manifest_core.json")
                          .read_text(encoding="utf-8"))
    feat_cols = manifest["feature_cols"]
    rate_cols = rate_columns()
    cells = cells_from_manifest(manifest)

    t0 = time.time()
    splits: dict[str, pd.DataFrame] = {}
    for s in ("train", "val", "test"):
        df = pd.read_parquet(P["processed"] / "v2" / f"ds_core_{s}.parquet")
        splits[s], _ = add_rate_features(df)
        print(f"[49] {s}: {len(df):,} rows, {len(feat_cols)} base + "
              f"{len(rate_cols)} rate columns", flush=True)

    out: dict = {"stage": 49, "decision": "DEC-078",
                 "design": {
                     "question": ("do explicit first differences improve the frozen "
                                  "ridge/LightGBM forms on identical rows?"),
                     "rate_block": ("x(t) - x(t-k) for the 4 core parameters, "
                                    "k in {1,3,6,12,24} h, from existing columns"),
                     "arms": ["base64", "base64+rates"], "forms": list(args.forms),
                     "statistic": ("paired MAE difference (base minus base+rates) with a "
                                   "24-row moving-block bootstrap 95% interval"),
                     "selection": ("none - both arms and forms are reported; the 20 committed "
                                   "cells are unchanged (DEC-078)")},
                 "n_features_base": len(feat_cols),
                 "n_features_rate": len(rate_cols),
                 "cells": {}}

    csv_rows = []
    for param, hz, target in cells:
        key = f"{param}_{hz}h"
        if args.only and key not in args.only:
            continue
        prep = {s: prepare(splits[s], feat_cols, rate_cols, target) for s in splits}
        n_rows = {s: int(len(prep[s])) for s in splits}
        if n_rows["train"] < 100 or n_rows["test"] < 100:
            print(f"[49] {key}: too few rows, skipped", flush=True)
            continue

        Xb = {s: prep[s][feat_cols].reset_index(drop=True) for s in splits}
        Xp = {s: prep[s][feat_cols + rate_cols].reset_index(drop=True) for s in splits}
        y = {s: prep[s]["y"].to_numpy(dtype=float) for s in splits}

        cell = {"param": param, "horizon_h": hz, "n_rows": n_rows, "models": {}}
        for form in args.forms:
            rec = {}
            preds = {}
            for arm, X in (("base", Xb), ("plus", Xp)):
                model = make_model(form)
                model.fit(X["train"], y["train"])
                joblib.dump(model, model_dir / f"{key}_{form}_{arm}.joblib")
                p = {"val": model.predict(X["val"]), "test": model.predict(X["test"])}
                preds[arm] = p
                rec[arm] = {"val": E.metrics(y["val"], p["val"]),
                            "test": E.metrics(y["test"], p["test"])}
            rec["paired"] = M.paired_block_delta(y["test"], preds["base"]["test"],
                                                 preds["plus"]["test"])
            rec["val_delta"] = float(rec["base"]["val"]["MAE"] - rec["plus"]["val"]["MAE"])
            rec["test_delta_mae"] = float(rec["base"]["test"]["MAE"] -
                                          rec["plus"]["test"]["MAE"])
            cell["models"][form] = rec

            pd.DataFrame({"timestamp": prep["test"]["timestamp_utc"].to_numpy(),
                          "y_true": y["test"],
                          "y_pred_base": preds["base"]["test"],
                          "y_pred_plus": preds["plus"]["test"]}).to_parquet(
                exp / "predictions" / f"{key}_{form}.parquet", index=False)

            d = rec["paired"]
            print(f"[49] {key:28s} {form:8s} n={d['n']:6d} "
                  f"MAE {d['mae_omni']:.3f} -> {d['mae_fused']:.3f} "
                  f"(delta {d['delta']:+.3f}, CI {d['ci'][0]:+.3f}..{d['ci'][1]:+.3f})",
                  flush=True)
            csv_rows.append({
                "cell": key, "param": param, "horizon_h": hz, "form": form,
                "n_test": int(d["n"]),
                "mae_base_test": rec["base"]["test"]["MAE"],
                "mae_plus_test": rec["plus"]["test"]["MAE"],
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
            "n_rates_help": int(sum(1 for d in sig if d["delta"] > 0)),
            "n_rates_hurt": int(sum(1 for d in sig if d["delta"] < 0)),
            "median_delta": float(np.median([d["delta"] for d in deltas
                                             if np.isfinite(d["delta"])])) if deltas else float("nan"),
        }
    out["tally"] = tally
    out["elapsed_s"] = round(time.time() - t0, 1)

    with open(exp / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_strict_json(out), f, indent=2, allow_nan=False)
    pd.DataFrame(csv_rows).to_csv(exp / "cells.csv", index=False)
    print(f"[49] {len(out['cells'])} cells x {len(args.forms)} forms in "
          f"{out['elapsed_s']:.0f}s -> {exp}", flush=True)
    print("STAGE 49 OK", flush=True)


if __name__ == "__main__":
    main()
