"""Stage 52 — multimodal ablation arms (DEC-085).

Frozen design, pre-registered before the first fit exists:

* rows: stage-47 rows (usable target + causal daily frame within 24 h), identical
  for every arm; CME features joined by timestamp on the same rows
* arms: omni / aia193 / aia211 / aia193211 / omni_aia / omni_cme / aia_cme / full
  (feature sets defined in vssc_sw.v2.multimodal_ablations)
* forms: frozen ``make_model`` ridge and LightGBM, direct targets, train fit only
* statistic: paired MAE difference vs the OMNI anchor on identical test rows,
  24-row moving-block bootstrap 95 % interval; test read once per cell
* not estimable (documented, not fitted): omni_lasco, five-branch attention (DEC-085)
* no selection and no adoption: the 20 committed cells keep their models

Outputs: ``results/exp_39_multimodal_ablations/{summary.json,cells.csv,predictions/}``.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import eval as E  # noqa: E402
from vssc_sw.v2 import multimodal as M  # noqa: E402
from vssc_sw.v2.cme_aware import CME_FEATURES  # noqa: E402
from vssc_sw.v2.dataset import load_omni  # noqa: E402
from vssc_sw.v2.models import make_model  # noqa: E402
from vssc_sw.v2.multimodal_ablations import (  # noqa: E402
    ARM_ORDER,
    NOT_ESTIMABLE,
    arm_columns,
    build_cme_features,
)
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
    out = []
    for col in manifest["target_cols"]:
        param, hz = col[len("target_"):].rsplit("_", 1)
        out.append((param, int(hz.rstrip("h")), col))
    out.sort(key=lambda r: (PARAM_ORDER.index(r[0]) if r[0] in PARAM_ORDER else 99, r[1]))
    return out


def prepare(df: pd.DataFrame, feat_cols: list[str], target: str,
            frames: pd.DataFrame, cme_key: pd.DataFrame) -> pd.DataFrame:
    """Usable-target rows + causal image join + CME features by timestamp."""
    sub = df.loc[df[target].notna(), ["timestamp_utc"] + feat_cols + [target]].copy()
    sub = sub.rename(columns={target: "y"})
    sub["y"] = sub["y"].astype(float)
    joined = M.join_causal(frames, sub["timestamp_utc"])
    out = pd.concat([sub.reset_index(drop=True), joined.reset_index(drop=True)], axis=1)
    cme = cme_key.reindex(pd.DatetimeIndex(pd.to_datetime(
        out["timestamp_utc"], utc=True))).reset_index(drop=True)
    out[CME_FEATURES] = cme[CME_FEATURES].to_numpy()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--forms", nargs="+", default=["ridge", "lightgbm"])
    ap.add_argument("--only", nargs="*", default=None,
                    help="smoke run: restrict to these cell keys (never used for results)")
    args = ap.parse_args()

    P = paths()
    exp = P["results"] / "exp_39_multimodal_ablations"
    (exp / "predictions").mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 52 — multimodal ablation arms (DEC-085)", flush=True)
    print("=" * 70, flush=True)

    manifest = json.loads((P["processed"] / "v2" / "manifest_core.json")
                          .read_text(encoding="utf-8"))
    feat_cols = manifest["feature_cols"]
    cells = cells_from_manifest(manifest)

    t0 = time.time()
    frames = M.frame_table(P["processed"] / "aia_images_64.npz", grid=8)
    img_cols = [c for c in frames.columns if c != "obs_time"]
    omni = load_omni()
    catalog = pd.read_parquet(P["cme_dir"] / "cme_catalog.parquet")
    cme_feats = build_cme_features(
        omni, catalog, P["models"],
        P["results"] / "exp_10_cme_arrival" / "arrival.json")
    cme_key = cme_feats.set_index("timestamp_utc")
    print(f"[52] {len(frames)} daily frames, {len(img_cols)} image columns, "
          f"CME features on {len(cme_key):,} hourly rows ({time.time() - t0:.0f}s)", flush=True)

    arms = {a: arm_columns(a, feat_cols, img_cols, CME_FEATURES) for a in ARM_ORDER}
    for a, cols in arms.items():
        print(f"[52] arm {a:10s} {len(cols)} columns", flush=True)

    splits = {s: pd.read_parquet(P["processed"] / "v2" / f"ds_core_{s}.parquet")
              for s in ("train", "val", "test")}

    out: dict = {"stage": 52, "decision": "DEC-085",
                 "design": {
                     "question": ("which modalities help the frozen forms on identical "
                                  "rows - per channel, CME features, and their union?"),
                     "arms": list(ARM_ORDER), "forms": list(args.forms),
                     "statistic": ("paired MAE difference (omni anchor minus arm) with a "
                                   "24-row moving-block bootstrap 95% interval"),
                     "selection": ("none - all arms reported; committed cells unchanged "
                                   "(DEC-085)"),
                     "not_estimable": NOT_ESTIMABLE},
                 "n_features": {a: len(c) for a, c in arms.items()},
                 "cells": {}}

    csv_rows = []
    for param, hz, target in cells:
        key = f"{param}_{hz}h"
        if args.only and key not in args.only:
            continue
        prep = {s: prepare(splits[s], feat_cols, target, frames, cme_key) for s in splits}
        keep = {s: prep[s]["aia_age_hours"].notna().to_numpy() for s in splits}
        n_rows = {s: int(keep[s].sum()) for s in splits}
        if n_rows["train"] < 100 or n_rows["test"] < 100:
            print(f"[52] {key}: too few paired rows, skipped", flush=True)
            continue
        y = {s: prep[s].loc[keep[s], "y"].to_numpy(dtype=float) for s in splits}
        X = {a: {s: prep[s].loc[keep[s], cols].reset_index(drop=True) for s in splits}
             for a, cols in arms.items()}

        cell = {"param": param, "horizon_h": hz, "n_rows": n_rows, "models": {}}
        for form in args.forms:
            rec = {"arms": {}, "paired_vs_omni": {}}
            preds = {}
            for arm in ARM_ORDER:
                model = make_model(form)
                model.fit(X[arm]["train"], y["train"])
                p = {"val": model.predict(X[arm]["val"]),
                     "test": model.predict(X[arm]["test"])}
                preds[arm] = p
                rec["arms"][arm] = {"val": E.metrics(y["val"], p["val"]),
                                    "test": E.metrics(y["test"], p["test"])}
            for arm in ARM_ORDER[1:]:
                rec["paired_vs_omni"][arm] = M.paired_block_delta(
                    y["test"], preds["omni"]["test"], preds[arm]["test"])
            cell["models"][form] = rec

            pdf = {"timestamp": prep["test"].loc[keep["test"], "timestamp_utc"].to_numpy(),
                   "y_true": y["test"]}
            for arm in ARM_ORDER:
                pdf[f"y_pred_{arm}"] = preds[arm]["test"]
            pd.DataFrame(pdf).to_parquet(
                exp / "predictions" / f"{key}_{form}.parquet", index=False)

            for arm in ARM_ORDER[1:]:
                d = rec["paired_vs_omni"][arm]
                csv_rows.append({
                    "cell": key, "param": param, "horizon_h": hz, "form": form,
                    "arm": arm, "n_test": int(d["n"]),
                    "mae_omni_test": rec["arms"]["omni"]["test"]["MAE"],
                    "mae_arm_test": rec["arms"][arm]["test"]["MAE"],
                    "paired_delta": d["delta"], "ci_low": d["ci"][0],
                    "ci_high": d["ci"][1],
                    "significant": bool(np.isfinite(d["delta"])
                                         and not (d["ci"][0] <= 0.0 <= d["ci"][1])),
                })
            d = rec["paired_vs_omni"]["full"]
            print(f"[52] {key:28s} {form:9s} full-vs-omni delta {d['delta']:+.3f} "
                  f"CI [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]", flush=True)
        out["cells"][key] = cell

    tally = {}
    for form in args.forms:
        tally[form] = {}
        for arm in ARM_ORDER[1:]:
            ds_ = [c["models"][form]["paired_vs_omni"][arm] for c in out["cells"].values()]
            sig = [d for d in ds_ if np.isfinite(d["delta"])
                   and not (d["ci"][0] <= 0.0 <= d["ci"][1])]
            tally[form][arm] = {
                "n_cells": len(ds_), "n_significant": len(sig),
                "n_help": int(sum(1 for d in sig if d["delta"] > 0)),
                "n_hurt": int(sum(1 for d in sig if d["delta"] < 0)),
                "median_delta": float(np.median([d["delta"] for d in ds_
                                                 if np.isfinite(d["delta"])])) if ds_ else float("nan"),
            }
    out["tally"] = tally
    out["elapsed_s"] = round(time.time() - t0, 1)

    with open(exp / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_strict_json(out), f, indent=2, allow_nan=False)
    pd.DataFrame(csv_rows).to_csv(exp / "cells.csv", index=False)
    print(f"[52] {len(out['cells'])} cells x {len(args.forms)} forms x {len(ARM_ORDER)} arms "
          f"in {out['elapsed_s']:.0f}s -> {exp}", flush=True)
    print("STAGE 52 OK", flush=True)


if __name__ == "__main__":
    main()
