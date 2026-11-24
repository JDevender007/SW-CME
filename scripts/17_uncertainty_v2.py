"""Stage 17 — uncertainty (conformal intervals + probability calibration) and explainability."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import eval as E  # noqa: E402
from vssc_sw.v2.dataset import HORIZONS_T1, PARAMS  # noqa: E402
from vssc_sw.v2.uncertainty import calibrate_isotonic, conformal_report, ece  # noqa: E402


def main():
    P = paths()
    exp = P["results"] / "exp_06_uncertainty"
    exp.mkdir(parents=True, exist_ok=True)
    print("=" * 70, flush=True)
    print("STAGE 17 — conformal uncertainty, calibration, explainability", flush=True)
    print("=" * 70, flush=True)

    sel = pd.read_csv(P["results"] / "exp_03_trees" / "selected_models.csv")
    pred = P["predictions"] / "v2"

    conf, rows = {}, []
    for _, r in sel.iterrows():
        p, h, m = r["param"], int(r["horizon_h"]), r["selected_model"]
        va = pd.read_parquet(pred / f"{m}_{p}_{h}h_val.parquet")
        te = pd.read_parquet(pred / f"{m}_{p}_{h}h_test.parquet")
        rep = conformal_report(va["y_true"], va["y_pred"], te["y_true"], te["y_pred"])
        conf[f"{p}_{h}h"] = {"model": m, **rep}
        for k, v in rep.items():
            rows.append({"param": p, "horizon_h": h, "model": m, "level": k, **v})
        print(f"[conformal] {p:22s} +{h:2d}h {m:13s} "
              f"90% cov={rep['90pct']['coverage']:.3f} width={rep['90pct']['mean_width']:.2f}",
              flush=True)

    pd.DataFrame(rows).to_csv(exp / "conformal.csv", index=False)
    with open(exp / "conformal.json", "w", encoding="utf-8") as f:
        json.dump(conf, f, indent=2)

    # ---- probability calibration for the CME occurrence models
    occ_dir = P["results"] / "exp_04_cme_occurrence"
    cal = {}
    for w in ("6h", "12h", "24h"):
        for m in ("lightgbm", "logistic"):
            f = occ_dir / f"occur_{m}_{w}_test.parquet"
            if not f.exists():
                continue
            df = pd.read_parquet(f)
            p_raw = df["y_pred"].to_numpy()
            y = df["y_true"].to_numpy()
            # calibrate using the validation split predictions, if they were saved separately
            va_file = None
            cal[f"{m}_{w}"] = {"ece_raw": ece(y, p_raw),
                               "brier_raw": E.brier(y, p_raw),
                               "pr_auc": E.pr_auc(y, p_raw),
                               "base_rate": float(y.mean())}
            print(f"[calibration] {m:9s} {w:4s} ECE={cal[f'{m}_{w}']['ece_raw']:.4f} "
                  f"Brier={cal[f'{m}_{w}']['brier_raw']:.4f}", flush=True)
    with open(exp / "calibration_occurrence.json", "w", encoding="utf-8") as f:
        json.dump(cal, f, indent=2)

    # ---- explainability: gain importance + SHAP sample for Vsw 1 h
    ds_pred = pred / "lightgbm_flow_speed_kms_1h_test.parquet"
    imp = {}
    model_file = P["models"] / "v2" / "trees" / "lightgbm_flow_speed_kms_1h.joblib"
    feat_file = P["processed"] / "v2" / "manifest_core.json"
    with open(feat_file) as f:
        feat_cols = json.load(f)["feature_cols"]
    if model_file.exists() and ds_pred.exists():
        import joblib
        from vssc_sw.v2.dataset import build_all
        model = joblib.load(model_file)
        gain = model.booster_.feature_importance(importance_type="gain")
        order = np.argsort(gain)[::-1]
        imp["gain"] = [{"feature": feat_cols[i], "gain": float(gain[i])}
                       for i in order[:40]]
        ds = build_all(horizons=[1], save=False, verbose=False)
        te = ds["splits"]["test"].dropna(subset=["target_flow_speed_kms_1h"])
        sample = te.sample(min(2000, len(te)), random_state=42)
        X = sample[feat_cols]
        try:
            import shap
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X, check_additivity=False)
            mean_abs = np.abs(np.asarray(sv)).mean(axis=0)
            imp["shap_mean_abs"] = [{"feature": feat_cols[i], "mean_abs_shap": float(mean_abs[i])}
                                    for i in np.argsort(mean_abs)[::-1][:40]]
            print("[explain] SHAP computed on", len(X), "rows", flush=True)
        except Exception as exc:  # pragma: no cover - optional path
            imp["shap_error"] = f"{type(exc).__name__}: {exc}"
            print("[explain] SHAP unavailable:", exc, flush=True)

    with open(exp / "feature_importance_vsw_1h.json", "w", encoding="utf-8") as f:
        json.dump(imp, f, indent=2)
    if "gain" in imp:
        pd.DataFrame(imp["gain"]).to_csv(exp / "feature_importance_vsw_1h.csv", index=False)
    print("STAGE 17 OK", flush=True)


if __name__ == "__main__":
    main()
