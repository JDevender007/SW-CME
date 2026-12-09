"""Stage 47 — thin multimodal experiment (DEC-073).

Frozen design, pre-registered before the first fit exists:

* rows: the core hourly dataset, one row per timestamp, target = ``target_<param>_<h>h``
* image block: 8x8 block means of AIA 193 A and 211 A plus the difference against
  the previous daily frame, joined causally with a 24 h maximum age
* arms: OMNI only (A) vs OMNI + image block (B), scored on the **same rows**
* forms: the frozen ``make_model`` ridge and LightGBM (stages 13/14)
* statistic: paired row-level MAE difference (A minus B) with a 24-row moving-block
  bootstrap 95 % interval; the test split is read once per cell
* no selection and no adoption: the 20 committed cells keep their models

Outputs: ``results/exp_34_multimodal_thin/{summary.json,cells.csv,predictions/}``.
"""
from __future__ import annotations

import argparse
import json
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

PARAM_ORDER = ["flow_speed_kms", "proton_density_cm3", "b_field_mag_avg_nt", "bz_gsm_nt"]


def cells_from_manifest(manifest: dict) -> list[tuple[str, int, str]]:
    """``(parameter, horizon, target_column)`` in a fixed, readable order."""
    out = []
    for col in manifest["target_cols"]:
        param, hz = col[len("target_"):].rsplit("_", 1)
        out.append((param, int(hz.rstrip("h")), col))
    out.sort(key=lambda r: (PARAM_ORDER.index(r[0]) if r[0] in PARAM_ORDER else 99, r[1]))
    return out


def prepare(df: pd.DataFrame, feat_cols: list[str], target: str,
            frames: pd.DataFrame) -> pd.DataFrame:
    """Rows with a usable target, joined to the latest frame at or before the row."""
    sub = df.loc[df[target].notna(), ["timestamp_utc"] + feat_cols + [target]].copy()
    sub = sub.rename(columns={target: "y"})
    sub["y"] = sub["y"].astype(float)
    joined = M.join_causal(frames, sub["timestamp_utc"])
    return pd.concat([sub.reset_index(drop=True), joined.reset_index(drop=True)], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--forms", nargs="+", default=["ridge", "lightgbm"])
    ap.add_argument("--grid", type=int, default=M.GRID)
    ap.add_argument("--only", nargs="*", default=None,
                    help="smoke run: restrict to these cell keys (never used for results)")
    args = ap.parse_args()

    P = paths()
    exp = P["results"] / "exp_34_multimodal_thin"
    (exp / "predictions").mkdir(parents=True, exist_ok=True)
    model_dir = P["models"] / "v2" / "multimodal"
    model_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 47 — thin multimodal experiment (OMNI + AIA 193/211)", flush=True)
    print("=" * 70, flush=True)

    manifest = json.loads((P["processed"] / "v2" / "manifest_core.json")
                          .read_text(encoding="utf-8"))
    feat_cols = manifest["feature_cols"]
    cells = cells_from_manifest(manifest)

    t0 = time.time()
    frames = M.frame_table(P["processed"] / "aia_images_64.npz", grid=args.grid)
    img_cols = [c for c in frames.columns if c != "obs_time"]
    # DEC-073 registers the frame age as part of the image block: the join writes it,
    # and the fused arm must see it, otherwise the model cannot weigh a 1-hour-old
    # frame differently from a 24-hour-old one
    block_cols = img_cols + ["aia_age_hours"]
    print(f"[47] {len(frames)} daily frames, {len(img_cols)} image columns "
          f"(+ frame age = {len(block_cols)} block columns) "
          f"({frames['obs_time'].min()} .. {frames['obs_time'].max()}), "
          f"{time.time() - t0:.1f}s", flush=True)

    splits, coverage = {}, {}
    for s in ("train", "val", "test"):
        df = pd.read_parquet(P["processed"] / "v2" / f"ds_core_{s}.parquet")
        splits[s] = df
        joined = M.join_causal(frames, df["timestamp_utc"])
        age = joined["aia_age_hours"].to_numpy(dtype=float)
        ok = np.isfinite(age)
        coverage[s] = {
            "n_rows": int(len(df)),
            "n_with_frame": int(ok.sum()),
            "coverage": float(ok.mean()) if len(df) else float("nan"),
            "age_median_h": float(np.median(age[ok])) if ok.any() else float("nan"),
            "age_p95_h": float(np.percentile(age[ok], 95)) if ok.any() else float("nan"),
            "max_age_h": M.MAX_AGE_HOURS,
        }
        print(f"[47] {s}: {ok.sum():>6d}/{len(df):>6d} rows have a frame "
              f"({100 * ok.mean():.1f}%), median age "
              f"{coverage[s]['age_median_h']:.1f} h", flush=True)

    out: dict = {"stage": 47, "decision": "DEC-073",
                 "design": {
                     "question": ("does the daily 193/211 image block improve the frozen "
                                  "ridge/LightGBM forms on identical rows?"),
                     "image_block": (f"{args.grid}x{args.grid} block means per channel + "
                                     "difference vs previous frame + frame age"),
                     "join": f"latest frame at or before the row, max age {M.MAX_AGE_HOURS:.0f} h",
                     "arms": ["omni", "omni+aia"], "forms": list(args.forms),
                     "statistic": ("paired MAE difference (omni minus omni+aia) with a "
                                   "24-row moving-block bootstrap 95% interval"),
                     "selection": ("none - both arms and forms are reported; the 20 committed "
                                   "cells are unchanged (DEC-073)")},
                 "n_features_omni": len(feat_cols),
                 "n_features_image": len(block_cols),
                 "coverage": coverage,
                 "cells": {}}

    for param, hz, target in cells:
        key = f"{param}_{hz}h"
        if args.only and key not in args.only:
            continue
        prep = {s: prepare(splits[s], feat_cols, target, frames) for s in splits}
        keep = {s: prep[s]["aia_age_hours"].notna().to_numpy() for s in splits}

        n_omni = {s: int(len(prep[s])) for s in splits}
        n_rows = {s: int(keep[s].sum()) for s in splits}
        if n_rows["train"] < 100 or n_rows["test"] < 100:
            print(f"[47] {key}: too few paired rows, skipped", flush=True)
            continue

        Xo = {s: prep[s].loc[keep[s], feat_cols].reset_index(drop=True) for s in splits}
        Xf = {s: prep[s].loc[keep[s], feat_cols + block_cols].reset_index(drop=True)
              for s in splits}
        y = {s: prep[s].loc[keep[s], "y"].to_numpy(dtype=float) for s in splits}

        cell = {"param": param, "horizon_h": hz,
                "n_rows": n_rows, "n_omni_rows": n_omni,
                "image_coverage": {s: (n_rows[s] / n_omni[s] if n_omni[s] else float("nan"))
                                   for s in splits},
                "models": {}}
        for form in args.forms:
            rec = {}
            preds = {}
            for arm, X in (("omni", Xo), ("fused", Xf)):
                model = make_model(form)
                model.fit(X["train"], y["train"])
                joblib.dump(model, model_dir / f"{key}_{form}_{arm}.joblib")
                p = {"val": model.predict(X["val"]),
                     "test": model.predict(X["test"])}
                preds[arm] = p
                rec[arm] = {"val": E.metrics(y["val"], p["val"]),
                            "test": E.metrics(y["test"], p["test"])}
            rec["paired"] = M.paired_block_delta(y["test"], preds["omni"]["test"],
                                                 preds["fused"]["test"])
            rec["val_delta"] = float(rec["omni"]["val"]["MAE"] - rec["fused"]["val"]["MAE"])
            rec["test_delta_mae"] = float(rec["omni"]["test"]["MAE"] -
                                          rec["fused"]["test"]["MAE"])
            cell["models"][form] = rec

            pd.DataFrame({"timestamp": prep["test"].loc[keep["test"], "timestamp_utc"]
                          .to_numpy(),
                          "y_true": y["test"],
                          "y_pred_omni": preds["omni"]["test"],
                          "y_pred_fused": preds["fused"]["test"],
                          "aia_age_hours": prep["test"].loc[keep["test"], "aia_age_hours"]
                          .to_numpy()}).to_parquet(
                exp / "predictions" / f"{key}_{form}.parquet", index=False)

            d = rec["paired"]
            print(f"[47] {key:28s} {form:8s} n={d['n']:6d} "
                  f"MAE {d['mae_omni']:.3f} -> {d['mae_fused']:.3f} "
                  f"(delta {d['delta']:+.3f}, CI {d['ci'][0]:+.3f}..{d['ci'][1]:+.3f})",
                  flush=True)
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
            "n_images_help": int(sum(1 for d in sig if d["delta"] > 0)),
            "n_images_hurt": int(sum(1 for d in sig if d["delta"] < 0)),
            "median_delta": float(np.median([d["delta"] for d in deltas
                                             if np.isfinite(d["delta"])])) if deltas else float("nan"),
        }
    out["tally"] = tally
    out["elapsed_s"] = round(time.time() - t0, 1)

    cells_csv = []
    for key, c in out["cells"].items():
        for form, rec in c["models"].items():
            cells_csv.append({
                "cell": key, "param": c["param"], "horizon_h": c["horizon_h"],
                "form": form,
                "n_train": c["n_rows"]["train"], "n_val": c["n_rows"]["val"],
                "n_test": c["n_rows"]["test"],
                "image_coverage_train": c["image_coverage"]["train"],
                "MAE_omni_test": rec["omni"]["test"]["MAE"],
                "R2_omni_test": rec["omni"]["test"]["R2"],
                "MAE_fused_test": rec["fused"]["test"]["MAE"],
                "R2_fused_test": rec["fused"]["test"]["R2"],
                "val_delta_MAE": rec["val_delta"],
                "test_delta_MAE": rec["test_delta_mae"],
                "paired_delta": rec["paired"]["delta"],
                "ci_low": rec["paired"]["ci"][0], "ci_high": rec["paired"]["ci"][1],
            })
    pd.DataFrame(cells_csv).to_csv(exp / "cells.csv", index=False)
    with open(exp / "summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    print(f"[47] wrote {exp / 'summary.json'} ({len(out['cells'])} cells, "
          f"{len(cells_csv)} rows) in {out['elapsed_s']}s", flush=True)
    print("STAGE 47 OK", flush=True)


if __name__ == "__main__":
    main()
