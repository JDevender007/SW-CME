"""Accuracy ceiling analysis (DEC-047).

Every model family this project holds - ridge, SVR, random forest, XGBoost,
LightGBM and four deep architectures - is fitted on the same 64 features and
scored on the same frozen test split. They agree to within a few thousandths of
R^2 at every task. That agreement is the empirical evidence for a ceiling: if
nine independent model classes converge on the same number, adding capacity is
not the binding constraint.

This module measures, per task:

  * ``r2_persistence``      predict y(t+h) = y(t)
  * ``r2_linear_optimum``    ridge on all 64 features - the best *linear*
                             predictor the available information supports
  * ``r2_nonlinear``         histogram gradient boosting on the same features
  * ``r2_committed``         the model stage 14 selected (by validation MAE)
  * ``headroom``             0.90 - max(all of the above)

and answers one question: is R2 >= 0.90 attainable for this task with the data
the project holds?  A task is ``REACHABLE`` if any of those predictors attains
it, otherwise the measured gap is reported with ``UNREACHABLE`` - never a
tuned or redefined number.

Nothing here selects a model on test data: the linear and non-linear references
are fitted on train and scored once on test, and the committed value is copied
from stage 14 exactly as published.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

#: The four forecast parameters of the brief, in report order.
PARAMS = ("flow_speed_kms", "proton_density_cm3", "b_field_mag_avg_nt", "bz_gsm_nt")
HORIZONS = (1, 3, 6, 12, 24)

#: The threshold the brief asked for, as a fraction of explained variance.
THRESHOLD = 0.90

#: Training fractions used for the saturation curves (cheap linear probe).
CURVE_FRACTIONS = (0.25, 0.50, 0.75, 1.00)

#: Tasks on which the saturation curve is measured: one per behaviour class.
CURVE_TASKS = (
    "flow_speed_kms_24h",
    "proton_density_cm3_12h",
    "b_field_mag_avg_nt_6h",
    "bz_gsm_nt_6h",
)

SEED = 42


def r2(y_true, y_pred) -> float:
    """Coefficient of determination, the project's accuracy metric (DEC-010)."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot == 0.0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def split_task(train: pd.DataFrame, test: pd.DataFrame, param: str, horizon: int,
               cols: list[str]) -> dict:
    """Slice one task into finite train/test matrices, dropping NaN rows."""
    tgt = f"target_{param}_{horizon}h"
    tr = train.dropna(subset=[tgt, param])
    te = test.dropna(subset=[tgt, param])
    return {
        "x_train": tr[cols].to_numpy(dtype=float),
        "y_train": tr[tgt].to_numpy(dtype=float),
        "persist_train": tr[param].to_numpy(dtype=float),
        "x_test": te[cols].to_numpy(dtype=float),
        "y_test": te[tgt].to_numpy(dtype=float),
        "persist_test": te[param].to_numpy(dtype=float),
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
    }


def impute_fit(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median imputation parameters, fitted on train only."""
    med = np.nanmedian(x_train, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    return med, med


def impute_apply(x: np.ndarray, med: np.ndarray) -> np.ndarray:
    out = np.where(np.isfinite(x), x, med)
    return out


def linear_optimum(x_train: np.ndarray, y_train: np.ndarray,
                   x_test: np.ndarray) -> np.ndarray:
    """Best linear predictor on all available features (ridge, alpha=1)."""
    from sklearn.linear_model import Ridge

    med, _ = impute_fit(x_train)
    model = Ridge(alpha=1.0, random_state=SEED)
    model.fit(impute_apply(x_train, med), y_train)
    return model.predict(impute_apply(x_test, med))


def nonlinear_reference(x_train: np.ndarray, y_train: np.ndarray,
                        x_test: np.ndarray, max_iter: int = 300) -> np.ndarray:
    """Capacity-heavy non-linear reference on the same features."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    med, _ = impute_fit(x_train)
    model = HistGradientBoostingRegressor(
        max_iter=max_iter, learning_rate=0.1, random_state=SEED
    )
    model.fit(impute_apply(x_train, med), y_train)
    return model.predict(impute_apply(x_test, med))


def saturation_curve(x_train: np.ndarray, y_train: np.ndarray,
                     x_val: np.ndarray, y_val: np.ndarray,
                     fractions=CURVE_FRACTIONS) -> list[dict]:
    """Validation R^2 of the linear optimum as the training set grows.

    A curve that is still climbing steeply at 100 % says more data would help;
    a curve that has flattened says the information in the features is spent.
    Rows are taken from the head of the chronological train split, so the curve
    never leaks future rows into a smaller training set.
    """
    out = []
    n = len(y_train)
    for frac in fractions:
        k = max(int(round(frac * n)), 500)
        pred = linear_optimum(x_train[:k], y_train[:k], x_val)
        out.append({"fraction": frac, "n_train": k, "r2_val": r2(y_val, pred)})
    return out


def summarise_task(task: str, n_test: int, r2_persistence: float,
                   r2_linear: float, r2_nonlinear: float,
                   r2_committed: float) -> dict:
    """One ceiling row: the best measured predictor and the gap to the threshold."""
    best = max(r2_persistence, r2_linear, r2_nonlinear, r2_committed)
    return {
        "task": task,
        "n_test": int(n_test),
        "r2_persistence": round(float(r2_persistence), 6),
        "r2_linear_optimum": round(float(r2_linear), 6),
        "r2_nonlinear": round(float(r2_nonlinear), 6),
        "r2_committed": round(float(r2_committed), 6),
        "r2_best": round(float(best), 6),
        "headroom_to_threshold": round(float(THRESHOLD - best), 6),
        "verdict": "REACHABLE" if best >= THRESHOLD else "UNREACHABLE",
    }


def summarise(rows: list[dict]) -> dict:
    """Aggregate: how many tasks reach the threshold, and by how much the rest miss."""
    reach = [r for r in rows if r["verdict"] == "REACHABLE"]
    miss = [r for r in rows if r["verdict"] == "UNREACHABLE"]
    gaps = sorted(r["headroom_to_threshold"] for r in miss)
    return {
        "threshold": THRESHOLD,
        "n_tasks": len(rows),
        "n_reachable": len(reach),
        "n_unreachable": len(miss),
        "reachable_tasks": [r["task"] for r in reach],
        "smallest_gap": gaps[0] if gaps else 0.0,
        "median_gap": float(np.median(gaps)) if gaps else 0.0,
        "largest_gap": gaps[-1] if gaps else 0.0,
        "method": (
            "persistence, ridge on all 64 features (linear optimum), histogram "
            "gradient boosting (non-linear reference) and the stage-14 selected "
            "model, all scored on the frozen test split"
        ),
    }
