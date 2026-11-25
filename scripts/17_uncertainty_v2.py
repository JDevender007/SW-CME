"""Stage 17 — uncertainty (conformal intervals + probability calibration) and explainability.

Conformal intervals are split-conformal: the quantile of absolute validation residuals
is applied to the test predictions. Coverage is a finite-sample statement about the
test sample, not a physical bound.

Probability calibration is measured, not assumed: isotonic regression is fitted on the
validation probabilities and applied to test, and the expected calibration error is
reported before and after. No calibration is fitted on test.
"""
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
from vssc_sw.v2.uncertainty import (calibrate_isotonic, conformal_report,
                                    conformal_report_rolling, ece)  # noqa: E402


def conformal_block(P):
    exp = P["results"] / "exp_06_uncertainty"
    sel = pd.read_csv(P["results"] / "exp_03_trees" / "selected_models.csv")
    pred = P["predictions"] / "v2"
    conf, rows = {}, []
    for _, r in sel.iterrows():
        p, h, m = r["param"], int(r["horizon_h"]), r["selected_model"]
        va = pd.read_parquet(pred / f"{m}_{p}_{h}h_val.parquet")
        te = pd.read_parquet(pred / f"{m}_{p}_{h}h_test.parquet")
        rep = conformal_report(va["y_true"], va["y_pred"], te["y_true"], te["y_pred"])
        roll = conformal_report_rolling(te["y_true"], te["y_pred"])
        conf[f"{p}_{h}h"] = {"model": m, **rep, "rolling": roll}
        for k in ("90pct", "80pct"):
            rows.append({"param": p, "horizon_h": h, "model": m, "level": k, **rep[k]})
            rows.append({"param": p, "horizon_h": h, "model": m, "level": f"rolling_{k}",
                         **roll[k]})
        print(f"[conformal] {p:22s} +{h:2d}h {m:15s} "
              f"90% cov={rep['90pct']['coverage']:.3f} "
              f"(rolling {roll['90pct']['coverage_second_half']:.3f}) "
              f"width={rep['90pct']['mean_width']:.2f}", flush=True)
    pd.DataFrame(rows).to_csv(exp / "conformal.csv", index=False)
    with open(exp / "conformal.json", "w", encoding="utf-8") as f:
        json.dump(conf, f, indent=2)
    return conf


def calibration_block(P):
    exp = P["results"] / "exp_06_uncertainty"
    occ = P["results"] / "exp_04_cme_occurrence"
    cal = {}
    for kind in ("halo", "any"):
        for w in ("6h", "12h", "24h"):
            for m in ("lightgbm", "logistic"):
                fv = occ / f"occur_{kind}_{m}_{w}_val.parquet"
                ft = occ / f"occur_{kind}_{m}_{w}_test.parquet"
                if not (fv.exists() and ft.exists()):
                    continue
                va = pd.read_parquet(fv)
                te = pd.read_parquet(ft)
                y_va, p_va = va["y_true"].to_numpy(), va["y_pred"].to_numpy()
                y, p_raw = te["y_true"].to_numpy(), te["y_pred"].to_numpy()
                p_cal, _ = calibrate_isotonic(p_va, y_va, p_raw)
                rec = {
                    "label_kind": kind, "window": w, "model": m,
                    "ece_raw": ece(y, p_raw), "ece_calibrated": ece(y, p_cal),
                    "brier_raw": E.brier(y, p_raw), "brier_calibrated": E.brier(y, p_cal),
                    "pr_auc": E.pr_auc(y, p_raw), "pr_auc_calibrated": E.pr_auc(y, p_cal),
                    "base_rate_val": float(y_va.mean()), "base_rate_test": float(y.mean()),
                    "calibration_transfers": bool(ece(y, p_cal) < ece(y, p_raw)),
                    "n_val": int(len(y_va)), "n_test": int(len(y)),
                }
                # second calibrator: fitted on chronological out-of-fold TRAIN probabilities.
                # The validation block is a deep minimum, so a calibration map learnt there
                # describes a regime that the test period does not share. The training
                # period brackets a maximum, so its out-of-fold base rate is closer to the
                # test period's. No validation or test label is used either way.
                fo = occ / f"occur_{kind}_{m}_{w}_oof.parquet"
                if fo.exists():
                    oo = pd.read_parquet(fo)
                    y_oof, p_oof = oo["y_true"].to_numpy(), oo["y_pred"].to_numpy()
                    p_cv, _ = calibrate_isotonic(p_oof, y_oof, p_raw)
                    rec.update({
                        "base_rate_oof": float(y_oof.mean()),
                        "ece_cv_calibrated": ece(y, p_cv),
                        "brier_cv_calibrated": E.brier(y, p_cv),
                        "pr_auc_cv_calibrated": E.pr_auc(y, p_cv),
                        "cv_transfers": bool(ece(y, p_cv) < ece(y, p_raw)),
                        "n_oof": int(len(y_oof)),
                    })
                cal[f"{kind}_{m}_{w}"] = rec
                print(f"[calibration] {kind:4s} {w:4s} {m:9s} "
                      f"ECE raw {rec['ece_raw']:.4f} | val-fit {rec['ece_calibrated']:.4f} "
                      f"| oof-fit {rec.get('ece_cv_calibrated', float('nan')):.4f}"
                      f"  base rates val={rec['base_rate_val']:.3f} "
                      f"oof={rec.get('base_rate_oof', float('nan')):.3f} "
                      f"test={rec['base_rate_test']:.3f}",
                      flush=True)
    with open(exp / "calibration_occurrence.json", "w", encoding="utf-8") as f:
        json.dump(cal, f, indent=2)
    pd.DataFrame(cal.values()).to_csv(exp / "calibration_occurrence.csv", index=False)
    return cal


def importance_block(P):
    """Gain importance of the selected Vsw +1 h model, plus SHAP if it is a tree model."""
    exp = P["results"] / "exp_06_uncertainty"
    sel = pd.read_csv(P["results"] / "exp_03_trees" / "selected_models.csv")
    row = sel[(sel["param"] == "flow_speed_kms") & (sel["horizon_h"] == 1)].iloc[0]
    m = row["selected_model"]
    model_file = P["models"] / "v2" / "trees" / f"{m}_flow_speed_kms_1h.joblib"
    with open(P["processed"] / "v2" / "manifest_core.json", encoding="utf-8") as f:
        feat_cols = json.load(f)["feature_cols"]

    imp = {"model": m, "param": "flow_speed_kms", "horizon_h": 1}
    if not model_file.exists():
        imp["error"] = f"model artefact missing: {model_file.name}"
        print("[explain] missing", model_file.name, flush=True)
        return imp

    import joblib
    model = joblib.load(model_file)
    if hasattr(model, "booster_"):
        gain = np.asarray(model.booster_.feature_importance(importance_type="gain"), dtype=float)
        imp["importance_type"] = "lightgbm_gain"
    elif hasattr(model, "feature_importances_"):
        gain = np.asarray(model.feature_importances_, dtype=float)
        imp["importance_type"] = "sklearn_impurity_or_gain"
    else:
        imp["error"] = f"no native importance on {type(model).__name__}"
        gain = None
    if gain is not None and gain.size == len(feat_cols):
        order = np.argsort(gain)[::-1]
        imp["importance"] = [{"feature": feat_cols[i], "value": float(gain[i])}
                             for i in order[:40]]

    # SHAP on a fixed 1,500-row test sample (only for tree ensembles)
    try:
        from vssc_sw.v2.dataset import build_all
        import shap
        ds = build_all(horizons=[1], save=False, verbose=False)
        te = ds["splits"]["test"].dropna(subset=["target_flow_speed_kms_1h"])
        sample = te.sample(min(1500, len(te)), random_state=42)
        X = sample[feat_cols]
        explainer = shap.TreeExplainer(model)
        sv = np.asarray(explainer.shap_values(X, check_additivity=False))
        mean_abs = np.abs(sv).mean(axis=0)
        imp["shap_mean_abs"] = [{"feature": feat_cols[i], "mean_abs_shap": float(mean_abs[i])}
                                for i in np.argsort(mean_abs)[::-1][:40]]
        print(f"[explain] SHAP on {len(X)} rows, model={m}", flush=True)
    except Exception as exc:  # optional path
        imp["shap_error"] = f"{type(exc).__name__}: {exc}"
        print("[explain] SHAP unavailable:", exc, flush=True)

    with open(exp / "feature_importance_vsw_1h.json", "w", encoding="utf-8") as f:
        json.dump(imp, f, indent=2)
    if "importance" in imp:
        pd.DataFrame(imp["importance"]).to_csv(exp / "feature_importance_vsw_1h.csv", index=False)
    if "shap_mean_abs" in imp:
        pd.DataFrame(imp["shap_mean_abs"]).to_csv(exp / "shap_vsw_1h.csv", index=False)
    return imp


def main():
    P = paths()
    exp = P["results"] / "exp_06_uncertainty"
    exp.mkdir(parents=True, exist_ok=True)
    print("=" * 70, flush=True)
    print("STAGE 17 — conformal uncertainty, calibration, explainability", flush=True)
    print("=" * 70, flush=True)
    conformal_block(P)
    calibration_block(P)
    importance_block(P)
    print("STAGE 17 OK", flush=True)


if __name__ == "__main__":
    main()
