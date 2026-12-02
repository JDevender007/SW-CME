"""Stage 11: the CME-aware solar-wind experiment (brief section 12, RQ3 + RQ4).

Model A : OMNI observations only.
Model B : OMNI observations + CME information that would have been available at
          the forecast issue time (last observed CME parameters, CME count in the
          last 72 h, and an arrival time predicted by a CME model trained only on
          events before the evaluation period).

The comparison uses identical rows, targets, horizons and splits for A and B, and
reports the MAE/RMSE change on all / quiet / disturbed / storm / CME-window rows.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vssc_sw.config import load_config, paths
from vssc_sw.data.cme import chronological_split, feature_frame, scope_events
from vssc_sw.data.cme_features import CME_FEATURE_COLS, build_cme_hourly_features, cme_window_mask
from vssc_sw.data.multitarget import (
    ACTIVITY_BINS,
    add_targets,
    build_features,
    load_omni_clean,
    split_by_years,
)
from vssc_sw.evaluation.metrics import compute_metrics
from vssc_sw.models.train import make_model

HORIZONS = (1, 3, 6)
MODELS = ("lightgbm", "xgboost")

# CME feature groups for the ablation study
GROUP_TRANSIT = ["cme_next_arrival_h", "cme_in_transit", "cme_next_speed", "cme_next_width"]
GROUP_RECENT = ["cme_hours_since_last", "cme_count_72h", "cme_speed_last", "cme_width_last",
                "cme_accel_last", "cme_mass_log10_last", "cme_is_halo_last", "cme_any_valid"]


def _skill(mae_model: float, mae_pers: float) -> float:
    return 100.0 * (mae_pers - mae_model) / mae_pers if mae_pers else float("nan")


def train_arrival_model(P) -> tuple:
    """Fit the CME transit model on the CME TRAIN split only and predict every catalog CME."""
    cat = pd.read_parquet(P["cme_dir"] / "cme_catalog.parquet")
    matched = pd.read_parquet(P["cme_dir"] / "matched_events.parquet")
    scope = scope_events(matched)
    tr, va, te = chronological_split(scope)
    Xtr, ytr, cols = feature_frame(tr)
    Xva, yva, _ = feature_frame(va)

    model = make_model("random_forest")
    model.fit(Xtr, ytr)
    val_mae = compute_metrics(yva, model.predict(Xva))["MAE"]
    train_last_obs = pd.to_datetime(tr["cme_observation_time"], utc=True).max()
    median_transit = float(np.median(ytr))

    # predict transit for the whole catalog; median fallback when features are incomplete
    full = cat.copy()
    feats = pd.DataFrame(index=full.index)
    for c in ("linear_speed_kms", "speed2_final_kms", "width_deg", "central_pa_deg",
              "mpa_deg", "accel_mss"):
        feats[c] = pd.to_numeric(full[c], errors="coerce")
    feats["is_halo"] = pd.to_numeric(full["is_halo"], errors="coerce").fillna(0).astype(int)
    mass = pd.to_numeric(full["mass_g"], errors="coerce")
    feats["mass_log10"] = np.log10(mass.where(mass > 0))
    obs = pd.to_datetime(full["observation_time"], utc=True)
    feats["hour_of_day"] = obs.dt.hour
    feats["day_of_year"] = obs.dt.dayofyear
    feats["month"] = obs.dt.month
    feats = feats[cols]

    ok = feats.notna().all(axis=1)
    pred = np.full(len(full), median_transit, dtype=float)
    if ok.any():
        pred[ok.to_numpy()] = model.predict(feats[ok])
    pred = np.clip(pred, 1.0, 240.0)
    out = pd.DataFrame({
        "cme_id": full["cme_id"],
        "observation_time": obs,
        "pred_transit_hours": pred,
        "pred_arrival": obs + pd.to_timedelta(pred, unit="h"),
    })
    meta = {
        "arrival_model": "random_forest",
        "trained_on_cme_split": "train",
        "n_train_events": int(len(tr)),
        "n_val_events": int(len(va)),
        "val_mae_hours": float(val_mae),
        "train_last_observation_utc": str(train_last_obs),
        "median_transit_hours_fallback": median_transit,
        "n_catalog_cmes": int(len(full)),
        "n_predicted_from_features": int(ok.sum()),
        "n_predicted_from_median": int((~ok).sum()),
    }
    return out, meta, matched


def main():
    P = paths()
    cfg = load_config()
    outdir = P["metrics"] / "cme_aware"
    outdir.mkdir(parents=True, exist_ok=True)
    mdir = P["models"] / "cme_aware"
    mdir.mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 11 - CME-aware solar wind experiment (A vs B)", flush=True)
    print("=" * 70, flush=True)

    pred_arrivals, arrival_meta, matched = train_arrival_model(P)
    print(f"[cmea] arrival model: val MAE={arrival_meta['val_mae_hours']:.2f} h "
          f"trained on {arrival_meta['n_train_events']} events (obs <= "
          f"{arrival_meta['train_last_observation_utc']})", flush=True)

    src = P["dataset_root"] / "raw" / "Omniweb" / "processed" / "omni_2010_2026_clean.parquet"
    omni = load_omni_clean(src)
    feats, omni_cols = build_features(omni)

    cat = pd.read_parquet(P["cme_dir"] / "cme_catalog.parquet")
    cme_feats = build_cme_hourly_features(feats["timestamp_utc"], cat, pred_arrivals)
    feats = feats.merge(cme_feats, on="timestamp_utc", how="left")
    print(f"[cmea] OMNI features={len(omni_cols)}  CME features={len(CME_FEATURE_COLS)}", flush=True)
    print(f"[cmea] rows with a CME in transit: {int((feats['cme_in_transit'] > 0).sum())}", flush=True)

    sy = cfg["run"]["split_years"]
    parts = split_by_years(feats, sy["train_end"], sy["val_end"])
    parts = {k: add_targets(v, HORIZONS) for k, v in parts.items()}

    feature_sets = {
        "A_omni_only": omni_cols,
        "B_full": omni_cols + CME_FEATURE_COLS,
        "B_no_predicted_arrival": omni_cols + [c for c in CME_FEATURE_COLS if c not in GROUP_TRANSIT],
        "B_no_recent_cme": omni_cols + [c for c in CME_FEATURE_COLS if c not in GROUP_RECENT],
    }

    rows, importances = [], {}
    t_all = time.time()
    for h in HORIZONS:
        tcol = f"target_flow_speed_kms_{h}h"
        actcol = f"target_flow_speed_kms_{h}h"
        frames = {s: parts[s].dropna(subset=[tcol, "flow_speed_kms"]).reset_index(drop=True)
                  for s in ("train", "val", "test")}
        y_tr, y_va, y_te = (frames[s][tcol] for s in ("train", "val", "test"))
        pers = compute_metrics(y_te, frames["test"]["flow_speed_kms"])
        cme_mask = cme_window_mask(frames["test"]["timestamp_utc"], matched)
        act = frames["test"][actcol].to_numpy()

        for mname in MODELS:
            preds_by_set = {}
            for setname, cols in feature_sets.items():
                t0 = time.time()
                model = make_model(mname)
                model.fit(frames["train"][cols], y_tr)
                p_te = model.predict(frames["test"][cols])
                preds_by_set[setname] = p_te
                res = compute_metrics(y_te, p_te)
                rows.append({"horizon_h": h, "model": mname, "feature_set": setname,
                             "subset": "all", "n": res["n"], "MAE": res["MAE"],
                             "RMSE": res["RMSE"], "R2": res["R2"], "Bias": res["Bias"],
                             "skill_vs_persistence_pct": _skill(res["MAE"], pers["MAE"]),
                             "delta_MAE_vs_A": np.nan})
                for label, lo, hi in ACTIVITY_BINS:
                    m = (act > lo) & (act <= hi) & np.isfinite(act)
                    if m.sum() < 50:
                        continue
                    r = compute_metrics(y_te.to_numpy()[m], p_te[m])
                    rows.append({"horizon_h": h, "model": mname, "feature_set": setname,
                                 "subset": label, "n": r["n"], "MAE": r["MAE"],
                                 "RMSE": r["RMSE"], "R2": r["R2"], "Bias": r["Bias"],
                                 "skill_vs_persistence_pct": np.nan, "delta_MAE_vs_A": np.nan})
                if cme_mask.sum() >= 50:
                    r = compute_metrics(y_te.to_numpy()[cme_mask], p_te[cme_mask])
                    rows.append({"horizon_h": h, "model": mname, "feature_set": setname,
                                 "subset": "cme_window", "n": r["n"], "MAE": r["MAE"],
                                 "RMSE": r["RMSE"], "R2": r["R2"], "Bias": r["Bias"],
                                 "skill_vs_persistence_pct": np.nan, "delta_MAE_vs_A": np.nan})
                joblib.dump(model, mdir / f"{setname}_{mname}_{h}h.joblib")
                print(f"[cmea] {h}h {mname:9s} {setname:24s} test MAE={res['MAE']:8.3f} "
                      f"({time.time()-t0:.1f}s)", flush=True)

                if setname == "B_full":
                    try:
                        fi = pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False)
                        importances[f"{mname}_{h}h"] = fi.head(15).round(6).to_dict()
                    except Exception:
                        pass

            # delta vs A on identical rows
            base = compute_metrics(y_te, preds_by_set["A_omni_only"])["MAE"]
            for r in rows:
                if r["horizon_h"] == h and r["model"] == mname and r["subset"] == "all":
                    r["delta_MAE_vs_A"] = r["MAE"] - base
            pd.DataFrame({"timestamp": frames["test"]["timestamp_utc"],
                          "y_true": y_te.to_numpy(),
                          "y_pred_A": preds_by_set["A_omni_only"],
                          "y_pred_B": preds_by_set["B_full"]}
                         ).to_parquet(P["predictions"] / f"cmeaware_{mname}_{h}h_test.parquet",
                                      index=False)
            print(f"[cmea] {h}h {mname:9s} delta(B-A) = "
                  f"{compute_metrics(y_te, preds_by_set['B_full'])['MAE'] - base:+.3f} km/s", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(P["results"] / "tables" / "cme_aware_comparison.csv", index=False)

    summary = {"arrival_model": arrival_meta,
               "n_omni_features": len(omni_cols), "n_cme_features": len(CME_FEATURE_COLS),
               "cme_feature_cols": CME_FEATURE_COLS,
               "feature_sets": {k: len(v) for k, v in feature_sets.items()},
               "rows_with_cme_in_transit": int((feats["cme_in_transit"] > 0).sum()),
               "test_cme_window_rows": int(cme_window_mask(parts["test"]["timestamp_utc"], matched).sum()),
               "split_rows": {k: int(len(v)) for k, v in parts.items()},
               "top_importances_B_full": importances,
               "elapsed_seconds": round(time.time() - t_all, 1)}
    with open(outdir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    with open(P["logs"] / "stage11_cme_aware.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("\n[cmea] --- all-rows MAE by horizon/model ---")
    allrows = table[table["subset"] == "all"]
    for (h, m), g in allrows.groupby(["horizon_h", "model"]):
        a = g.loc[g["feature_set"] == "A_omni_only", "MAE"].iloc[0]
        b = g.loc[g["feature_set"] == "B_full", "MAE"].iloc[0]
        print(f"  {h}h {m:9s} A={a:8.3f}  B={b:8.3f}  delta={b-a:+8.3f}")
    print("STAGE 11 OK", flush=True)


if __name__ == "__main__":
    main()
