"""Model factories and the per-(parameter, horizon) training engine.

Model selection uses the validation split only; the test split is touched once per
finalised model (DEC-006). Every fit writes its metrics, its validation and test
predictions, and the fitted artefact.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..config import tree_device
from . import eval as E

SEED = 42

def make_model(name: str, seed: int = SEED):
    if name == "ridge":
        from sklearn.linear_model import Ridge
        return Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc", StandardScaler()),
                         ("m", Ridge(alpha=1.0, random_state=seed))])
    if name == "svr":
        from sklearn.compose import TransformedTargetRegressor
        from sklearn.svm import SVR
        base = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc", StandardScaler()),
                         ("m", SVR(kernel="rbf", C=10.0, epsilon=0.01, cache_size=2000))])
        # scale the target too, otherwise epsilon=0.1 nT is meaningless for Vsw ~ 400 km/s
        return TransformedTargetRegressor(regressor=base, transformer=StandardScaler())
    if name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1,
                                     min_samples_leaf=2)
    if name == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6,
                            subsample=0.8, colsample_bytree=0.8, random_state=seed,
                            n_jobs=-1, tree_method="hist", device=tree_device())
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=31,
                             subsample=0.8, colsample_bytree=0.8, random_state=seed,
                             n_jobs=-1, verbosity=-1)
    raise ValueError(f"unknown model {name!r}")


def _slice_xy(df: pd.DataFrame, cols: list[str], target: str):
    sub = df.dropna(subset=[target])
    return sub[cols], sub[target].to_numpy(dtype=float), sub["timestamp_utc"].to_numpy()


def run_one(name: str, param: str, horizon: int, splits: dict, cols: list[str],
            out_dir: Path, pred_dir: Path, model_dir: Path,
            svr_max_train: int = 6000, residual: bool = False,
            family: str | None = None, verbose: bool = True) -> dict:
    """Fit one model on one (parameter, horizon) task and persist everything.

    ``residual=True`` fits the *change* ``y(t+h) - y(t)`` instead of the level. The
    prediction is then ``y(t) + delta_hat``, so the model starts from persistence and
    only departs from it where the features carry signal. This is the residual-target
    experiment required by the protocol.
    """
    target = f"target_{param}_{horizon}h"
    Xtr, ytr, ttr = _slice_xy(splits["train"], cols, target)
    Xva, yva, tva = _slice_xy(splits["val"], cols, target)
    Xte, yte, tte = _slice_xy(splits["test"], cols, target)

    base_tr = splits["train"].loc[Xtr.index, param].to_numpy(dtype=float)
    base_va = splits["val"].loc[Xva.index, param].to_numpy(dtype=float)
    base_te = splits["test"].loc[Xte.index, param].to_numpy(dtype=float)

    if residual:
        # the residual target needs the *current* value, so rows without one are unusable
        keep = np.isfinite(base_tr)
        Xtr, ytr, ttr, base_tr = Xtr[keep], ytr[keep], ttr[keep], base_tr[keep]
        keep = np.isfinite(base_va)
        Xva, yva, tva, base_va = Xva[keep], yva[keep], tva[keep], base_va[keep]
        keep = np.isfinite(base_te)
        Xte, yte, tte, base_te = Xte[keep], yte[keep], tte[keep], base_te[keep]
        ytr_fit = ytr - base_tr
    else:
        ytr_fit = ytr

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    if name == "svr" and len(Xtr) > svr_max_train:
        rng = np.random.default_rng(SEED)
        idx = np.sort(rng.choice(len(Xtr), svr_max_train, replace=False))
        Xtr, ytr, ttr = Xtr.iloc[idx], ytr[idx], ttr[idx]
        ytr_fit, base_tr = ytr_fit[idx], base_tr[idx]

    model_family = family or name
    model = make_model(model_family)
    t0 = time.time()
    model.fit(Xtr, ytr_fit)
    elapsed = time.time() - t0

    if model_family == "xgboost":
        # Train on the configured device, but predict and serialise on CPU.
        # Tree traversal is exact, so this only makes the metrics and the saved
        # artefact independent of whether the reading host has a GPU (DEC-046).
        model.get_booster().set_param({"device": "cpu"})

    res: dict[str, Any] = {"model": name, "param": param, "horizon_h": horizon,
                           "target": target,
           "residual_target": bool(residual),
           "n_features": int(Xtr.shape[1]), "train_seconds": round(elapsed, 2),
           "n_train": int(len(Xtr)), "splits": {}}
    preds = {}
    for sname, X, y, ts, base in (("train", Xtr, ytr, ttr, base_tr),
                                  ("val", Xva, yva, tva, base_va),
                                  ("test", Xte, yte, tte, base_te)):
        p = model.predict(X)
        if residual:
            p = p + base
        res["splits"][sname] = E.metrics(y, p)
        preds[sname] = pd.DataFrame({"timestamp": pd.to_datetime(ts),
                                     "y_true": y, "y_pred": p})
    preds["val"].to_parquet(pred_dir / f"{name}_{param}_{horizon}h_val.parquet", index=False)
    preds["test"].to_parquet(pred_dir / f"{name}_{param}_{horizon}h_test.parquet", index=False)
    joblib.dump(model, model_dir / f"{name}_{param}_{horizon}h.joblib")
    with open(out_dir / f"{name}_{param}_{horizon}h.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    if verbose:
        print(f"[{name:13s}] {param:22s} +{horizon:2d}h  "
              f"val MAE={res['splits']['val']['MAE']:9.4f}  "
              f"test MAE={res['splits']['test']['MAE']:9.4f}  ({elapsed:.1f}s)", flush=True)
    return res


def summarise_table(all_results: list[dict], selected: dict) -> pd.DataFrame:
    """Long table of every (model, param, horizon) with val/test metrics and skill."""
    rows = []
    for r in all_results:
        row = {"model": r["model"], "param": r["param"], "horizon_h": r["horizon_h"],
               "n_features": r["n_features"], "train_seconds": r["train_seconds"]}
        for sname in ("train", "val", "test"):
            m = r["splits"][sname]
            for k in ("n", "MAE", "RMSE", "R2", "Bias", "MAPE"):
                row[f"{sname}_{k}"] = m.get(k)
        row["selected"] = selected.get((r["param"], r["horizon_h"])) == r["model"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["param", "horizon_h", "model"]).reset_index(drop=True)


def add_skill(table: pd.DataFrame, ref: pd.DataFrame, ref_col: str = "test_MAE") -> pd.DataFrame:
    """Attach skill relative to a reference model's test MAE for each (param, horizon)."""
    lookup = {(r["param"], r["horizon_h"]): r[ref_col] for _, r in ref.iterrows()}
    table = table.copy()
    table["skill_vs_ref"] = [
        1.0 - row[ref_col] / lookup.get((row["param"], row["horizon_h"]), np.nan)
        for _, row in table.iterrows()
    ]
    return table
