"""Stage 05: Datasets B (AIA-only) and C (multimodal) + delay ablation + common-test A/B/C."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vssc_sw.config import load_config, paths
from vssc_sw.data.alignment import align, common_rows
from vssc_sw.data.omni import load_splits, xy
from vssc_sw.evaluation.metrics import compute_metrics
from vssc_sw.models.train import make_model, train_one


def _prepare_alignment(splits, images, delay: bool) -> dict:
    out = {}
    for name in ("train", "val", "test"):
        df = align(splits[name]["df"], images, delay=delay)
        out[name] = df
    return out


def _b_features(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c.startswith("c193_") or c.startswith("c211_")]


def _train_dataset(tag: str, frames: dict, feat_cols: list, horizons, models=("random_forest", "xgboost")):
    """Train models for one dataset definition; returns metrics + saves predictions/models."""
    P = paths()
    results = {}
    # frames: split -> dataframe (must contain feat_cols + targets + timestamp)
    clean = {}
    for s, df in frames.items():
        cols = feat_cols + [f"target_speed_{h}h" for h in horizons] + ["timestamp_utc"]
        clean[s] = df.dropna(subset=[c for c in cols if c in df.columns]).reset_index(drop=True)
        print(f"  [{tag}/{s}] rows after dropna: {len(clean[s])}")
    with open(P["processed"] / f"dataset_{tag}_feature_cols.json", "w") as f:
        json.dump(feat_cols, f, indent=2)
    for s, df in clean.items():
        df.to_parquet(P["processed"] / f"dataset_{tag}_{s}.parquet", index=False)
    for mname in models:
        for h in horizons:
            model, res, preds = train_one(mname, h, clean["train"], clean["val"], clean["test"], feat_cols)
            joblib.dump(model, P["models"] / f"{tag}_{mname}_{h}h.joblib")
            preds.to_parquet(P["predictions"] / f"{tag}_{mname}_{h}h_test.parquet", index=False)
            # val predictions for conformal
            X_va, y_va = xy(clean["val"], feat_cols, h)
            pd.DataFrame({
                "timestamp": clean["val"].loc[X_va.index, "timestamp_utc"].values,
                "y_true": y_va.values, "y_pred": model.predict(X_va),
            }).to_parquet(P["predictions"] / f"{tag}_{mname}_{h}h_val.parquet", index=False)
            rec = {"dataset": tag, "model": mname, "horizon_h": h,
                   "n_features": len(feat_cols),
                   "n_rows": {k: len(v) for k, v in clean.items()},
                   "splits": res}
            results[f"{tag}_{mname}_{h}h"] = rec
            with open(P["metrics"] / f"{tag}_{mname}_{h}h_metrics.json", "w") as f:
                json.dump(rec, f, indent=2)
            print(f"  [{tag}] {mname} {h}h test MAE={res['test']['MAE']:.4f} R2={res['test']['R2']:.5f}")
    return results, clean


def main():
    P = paths()
    cfg = load_config()
    horizons = cfg["run"]["horizons"]
    print("=" * 60, flush=True)
    print("STAGE 05 — Datasets B/C + delay ablation", flush=True)
    print("=" * 60, flush=True)

    splits = load_splits()
    images = pd.read_parquet(P["processed"] / "aia_features.parquet")
    print(f"[abc] AIA wide features: {images.shape}, {images['date'].nunique()} dates")

    aligned = _prepare_alignment(splits, images, delay=True)
    aligned_naive = _prepare_alignment(splits, images, delay=False)

    a_feat = splits["meta"]["feature_cols"]
    b_feat = _b_features(aligned["train"])
    c_feat = a_feat + b_feat

    # --- Dataset B ---
    print("\n[abc] Dataset B (AIA-only)...")
    res_b, clean_b = _train_dataset("B", aligned, b_feat, horizons)

    # --- Dataset C (delay-aware) ---
    print("\n[abc] Dataset C (OMNI+AIA, delay-aware)...")
    res_c, clean_c = _train_dataset("C", aligned, c_feat, horizons)

    # --- Dataset C naive (tau=0 ablation) ---
    print("\n[abc] Dataset C-naive (tau=0 ablation)...")
    res_cn, clean_cn = _train_dataset("Cnaive", aligned_naive, c_feat, horizons)

    # --- Fair A/B/C comparison on COMMON test rows (present in both delay and naive frames) ---
    print("\n[abc] Common-test comparison...")
    comparison = {"note": ("identical test rows for A, B, C, Cnaive (timestamps present in "
                           "both delay-aware and naive C test frames; AIA matched; targets present)")}
    for h in horizons:
        base_c = clean_c["test"]
        base_n = clean_cn["test"]
        cn_feat = [c for c in c_feat if c in base_n.columns]
        cn_part = base_n[["timestamp_utc"] + cn_feat + [f"target_speed_{h}h"]].rename(
            columns={c: f"{c}__n" for c in cn_feat})
        eval_df = base_c.merge(cn_part, on="timestamp_utc", how="inner",
                               suffixes=("", "_cn"))
        eval_df = eval_df.dropna(subset=[f"target_speed_{h}h", f"target_speed_{h}h_cn"])
        y_true = eval_df[f"target_speed_{h}h"].to_numpy()

        model_a = joblib.load(P["models"] / f"omni_random_forest_{h}h.joblib")
        a_cols = [c for c in a_feat if c in eval_df.columns]
        pred_a = model_a.predict(eval_df[a_cols])

        model_b = joblib.load(P["models"] / f"B_random_forest_{h}h.joblib")
        b_cols = [c for c in b_feat if c in eval_df.columns]
        pred_b = model_b.predict(eval_df[b_cols])

        model_c = joblib.load(P["models"] / f"C_random_forest_{h}h.joblib")
        c_cols = [c for c in c_feat if c in eval_df.columns]
        pred_c = model_c.predict(eval_df[c_cols])

        model_cn = joblib.load(P["models"] / f"Cnaive_random_forest_{h}h.joblib")
        cn_input = eval_df[[f"{c}__n" for c in cn_feat]].rename(columns={f"{c}__n": c for c in cn_feat})
        pred_cn = model_cn.predict(cn_input)

        comparison[f"horizon_{h}h"] = {
            "n_common": int(len(eval_df)),
            "A_RF_MAE": compute_metrics(y_true, pred_a)["MAE"],
            "B_RF_MAE": compute_metrics(y_true, pred_b)["MAE"],
            "C_RF_MAE": compute_metrics(y_true, pred_c)["MAE"],
            "Cnaive_RF_MAE": compute_metrics(y_true, pred_cn)["MAE"],
            "A_RF_R2": compute_metrics(y_true, pred_a)["R2"],
            "B_RF_R2": compute_metrics(y_true, pred_b)["R2"],
            "C_RF_R2": compute_metrics(y_true, pred_c)["R2"],
            "Cnaive_RF_R2": compute_metrics(y_true, pred_cn)["R2"],
        }
        pd.DataFrame({
            "timestamp": eval_df["timestamp_utc"].to_numpy(),
            "y_true": y_true, "y_pred_A": pred_a, "y_pred_B": pred_b,
            "y_pred_C": pred_c, "y_pred_Cnaive": pred_cn,
        }).to_parquet(P["predictions"] / f"abc_common_rf_{h}h_test.parquet", index=False)
        r = comparison[f"horizon_{h}h"]
        print(f"  h={h}h n={r['n_common']}  A={r['A_RF_MAE']:.3f} B={r['B_RF_MAE']:.3f} "
              f"C={r['C_RF_MAE']:.3f} Cnaive={r['Cnaive_RF_MAE']:.3f}")

    with open(P["metrics"] / "dataset_comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)
    with open(P["logs"] / "stage05_abc.json", "w") as f:
        json.dump({"n_b_features": len(b_feat), "n_c_features": len(c_feat),
                   "comparison": comparison}, f, indent=2, default=str)
    print("STAGE 05 OK")


if __name__ == "__main__":
    main()
