"""Feature importance: permutation on val (always) + SHAP TreeExplainer (if available)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..config import paths
from ..data.omni import load_splits, xy


def permutation_importance_model(model, X, y, n_repeats: int = 5, seed: int = 42,
                                 max_rows: int = 5000) -> dict:
    from sklearn.inspection import permutation_importance
    if len(X) > max_rows:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X), size=max_rows, replace=False)
        X = X.iloc[idx]
        y = y.iloc[idx]
    r = permutation_importance(model, X, y, n_repeats=n_repeats, random_state=seed, n_jobs=1)
    order = np.argsort(-r.importances_mean)
    return {
        "features": [X.columns[i] for i in order],
        "importances_mean": [float(r.importances_mean[i]) for i in order],
        "importances_std": [float(r.importances_std[i]) for i in order],
        "n_rows": int(len(X)),
        "n_repeats": int(n_repeats),
    }


def shap_importance(model, X, max_rows: int = 2000, seed: int = 42) -> dict | None:
    try:
        import shap
    except ImportError:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(max_rows, len(X)), replace=False)
    Xs = X.iloc[idx]
    try:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(Xs)
        if isinstance(sv, list):
            sv = sv[0]
        mean_abs = np.mean(np.abs(sv), axis=0)
        order = np.argsort(-mean_abs)
        return {
            "features": [X.columns[i] for i in order],
            "shap_mean_abs": [float(mean_abs[i]) for i in order],
            "n_rows": int(len(Xs)),
        }
    except Exception as e:
        return {"error": str(e)[:200]}


def run_importance() -> dict:
    splits = load_splits()
    meta = splits["meta"]
    out = {}
    # Dataset A: RF 1h
    import joblib
    model = joblib.load(paths()["models"] / "omni_random_forest_1h.joblib")
    X_va, y_va = xy(splits["val"]["df"], meta["feature_cols"], 1)
    print("[importance] A permutation...", flush=True)
    perm = permutation_importance_model(model, X_va, y_va)
    print("[importance] A shap...", flush=True)
    shp = shap_importance(model, X_va)
    out["A_rf_1h"] = {"permutation": perm, "shap": shp}
    print("[importance] A done", flush=True)
    # Dataset C if present
    feat_list_path = paths()["processed"] / "dataset_C_feature_cols.json"
    mpath = paths()["models"] / "C_random_forest_1h.joblib"
    if feat_list_path.exists() and mpath.exists():
        with open(feat_list_path) as f:
            feat_c = json.load(f)
        mc = joblib.load(mpath)
        va = pd.read_parquet(paths()["processed"] / "dataset_C_val.parquet")
        Xv = va[[c for c in feat_c if c in va.columns]]
        yv = va["target_speed_1h"]
        m = Xv.notna().all(axis=1) & yv.notna()
        print("[importance] C permutation...", flush=True)
        out["C_rf_1h"] = {
            "permutation": permutation_importance_model(mc, Xv[m], yv[m]),
            "shap": shap_importance(mc, Xv[m]),
        }
        print("[importance] C done", flush=True)
    with open(paths()["metrics"] / "feature_importance.json", "w") as f:
        json.dump(out, f, indent=2)
    # perm (dataset A's permutation importance) is the same object as
    # out["A_rf_1h"]["permutation"]; reading it directly keeps the type exact
    # because shap_importance may legitimately return None
    top = perm["features"][:10]
    print(f"[importance] A/RF-1h top-10: {top}")
    return out
