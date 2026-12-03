"""Split-conformal uncertainty intervals (fit on val, evaluate on test)."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from ..config import load_config, paths


def conformal_level(n: int, alpha: float) -> tuple[int, int]:
    """Finite-sample corrected quantile index k = ceil((n+1)*(1-alpha)).

    Both elements are ints (the index and its 1-based rank); annotating the
    first as float let `resid[k - 1]` reach ndarray.__getitem__ as a float,
    which numpy's stricter stubs reject.
    """
    k = math.ceil((n + 1) * (1 - alpha))
    k = min(max(k, 1), n)
    return k, k


def intervals_for(model_tag: str, alpha: float | None = None) -> dict:
    cfg = load_config()
    alpha = alpha or (1.0 - cfg["run"]["persistence_level"])
    val = pd.read_parquet(paths()["predictions"] / f"{model_tag}_val.parquet")
    test = pd.read_parquet(paths()["predictions"] / f"{model_tag}_test.parquet")
    resid_val = np.abs(val["y_true"].to_numpy() - val["y_pred"].to_numpy())
    k, _ = conformal_level(len(resid_val), alpha)
    q = float(np.sort(resid_val)[k - 1])
    resid_test = np.abs(test["y_true"].to_numpy() - test["y_pred"].to_numpy())
    cover = float(np.mean(resid_test <= q))
    rec = {
        "model": model_tag,
        "nominal_coverage": 1 - alpha,
        "n_val": int(len(resid_val)), "n_test": int(len(resid_test)),
        "q_km_s": q,
        "test_coverage": cover,
        "test_mean_width_km_s": 2 * q,
        "test_mae_km_s": float(np.mean(resid_test)),
        "rmse_mae_ratio": float(np.sqrt(np.mean((test["y_true"] - test["y_pred"]) ** 2)) /
                                max(np.mean(resid_test), 1e-9)),
    }
    return rec


def conformal_all(model_tags=None, level: float | None = None) -> dict:
    level = level or load_config()["run"]["persistence_level"]
    alpha = 1.0 - level
    if model_tags is None:
        model_tags = []
        for m in ("random_forest", "xgboost", "lightgbm", "lstm", "gru", "tcn", "ensemble", "persistence"):
            for h in load_config()["run"]["horizons"]:
                p = paths()["predictions"] / f"{m}_{h}h_val.parquet"
                if p.exists() and (paths()["predictions"] / f"{m}_{h}h_test.parquet").exists():
                    model_tags.append(f"{m}_{h}h")
    out = {}
    for tag in model_tags:
        try:
            out[tag] = intervals_for(tag, alpha)
        except FileNotFoundError:
            continue
    with open(paths()["metrics"] / "uncertainty_conformal.json", "w") as f:
        json.dump(out, f, indent=2)
    for tag, r in out.items():
        print(f"[conformal] {tag}: coverage={r['test_coverage']:.3f} "
              f"(nominal {r['nominal_coverage']:.2f}) width=±{r['q_km_s']:.2f} km/s")
    return out
