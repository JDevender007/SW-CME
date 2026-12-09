"""Optional outputs (W-04): CME arrival speed and CME-associated disturbance.

Two optional deliverables are defined by the master prompt (section 15) and are
built here **only to the extent the frozen data supports them**. DEC-075 fixes
the design before either is run; nothing in this module selects a model on the
test split, and nothing replaces a committed number.

Arrival speed
-------------
Label: ``v_icme`` in ``matched_events.parquet`` — the ICME speed measured at L1
during the documented Richardson–Cane association. It is a *target* here and was
excluded as an *input* everywhere else precisely because it is measured after
arrival.

The physics arm is the propagation geometry named in the brief:

    v_arrival = v_linear + a * tau

with ``v_linear`` the CDAW linear-fit speed, ``a`` the catalogue acceleration
(m/s^2) and ``tau`` the transit time. Two variants are reported because they
answer different questions:

``physics_observed``
    ``tau`` is the *observed* transit time. This is a diagnostic of whether the
    propagation geometry explains the arrival speed; it is **not** a forecast.
``physics_predicted``
    ``tau`` is the stage-22 predicted transit time. This is the honest forecast
    arm, and it compounds the arrival-time error.

Two learned forms (ridge, LightGBM) are fitted on the same eruption-time design
matrix as stage 22, so the reader can see whether a fitted correction beats the
geometry rather than being told that it does not.

Disturbance
-----------
Label: ``dst_min <= -50 nT`` (the standard moderate-storm threshold, G1) for the
same documented associations. It is an event-level binary target. The
conditioning caveat is structural and is stated with the result: membership in
``matched_events`` already implies the CME reached Earth, so this is
P(storm | associated ICME), not P(storm | CME).

The validation block has 9 events, which cannot support a choice, so the two
forms are fixed a priori and both are reported (same rule as stage 22, DEC-027).
A guard refuses to fit if the training block lacks either class, and the test
block is read once.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import eval as E
from .arrival import arrival_features, load_matched
from .cme_tasks import _aia_previous_day, _pre_event_features

AU_KM = 149_597_870.7
SPEED_MIN_KMS = 100.0
SPEED_MAX_KMS = 3000.0
STORM_THRESHOLD_NT = -50.0
#: features the catalogue label is derived from; must never enter the design
LABEL_COLUMNS = ("dst_min", "v_icme", "v_max", "b_max_nt", "quality",
                 "disturbance_time", "arrival_time", "icme_start", "icme_end")


# --------------------------------------------------------------------------------------
# Arrival speed
# --------------------------------------------------------------------------------------

def physics_arrival_speed(df: pd.DataFrame, tau_hours) -> np.ndarray:  # noqa: ANN001
    """``v_linear + a * tau`` clipped to a physically plausible range.

    ``accel_mss`` is m/s^2 and ``tau`` is hours, so the acceleration term is
    converted to km/s with ``a * tau * 3600 / 1000``. A missing acceleration is
    treated as zero (no acceleration), which reduces the arm to constant-speed
    propagation and is stated in the result rather than silently imputed by a
    tree.
    """
    v = df["linear_speed_kms"].to_numpy(dtype=float)
    a = df["accel_mss"].to_numpy(dtype=float)
    a = np.where(np.isfinite(a), a, 0.0)
    tau = np.asarray(tau_hours, dtype=float)
    dv = a * (tau * 3600.0) / 1000.0
    out = v + dv
    return np.clip(out, SPEED_MIN_KMS, SPEED_MAX_KMS)


def _medae(y, p) -> float:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    ok = np.isfinite(y) & np.isfinite(p)
    if not ok.any():
        return float("nan")
    return float(np.median(np.abs(y[ok] - p[ok])))


def _hit(y, p, tol: float) -> float:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    ok = np.isfinite(y) & np.isfinite(p)
    if not ok.any():
        return float("nan")
    return float(np.mean(np.abs(y[ok] - p[ok]) <= tol))


def score_speed(y, p, ref=None) -> dict:
    """Regression metrics for a speed arm, with a paired bootstrap interval on MAE."""
    m = E.metrics(y, p)
    m["MedAE"] = _medae(y, p)
    for tol in (50, 100):
        m[f"within_{tol}kms"] = _hit(y, p, tol)
    lo, hi = E.block_bootstrap_ci(y, p, block=5, n_boot=1000)
    # a 9-event validation block is too small for a block bootstrap; the interval is
    # reported as unavailable rather than as NaN, because the artefact is strict JSON
    m["ci_mae"] = [lo, hi] if np.isfinite(lo) and np.isfinite(hi) else [None, None]
    if ref is not None:
        m["skill_vs_ref"] = E.skill_score(y, p, ref)
    return m


def _paired_speed_delta(y, a, b, seed: int = 42, n_boot: int = 1000) -> dict:
    """Paired MAE difference ``MAE(a) - MAE(b)`` on the same events (positive = b better)."""
    y, a, b = (np.asarray(x, dtype=float) for x in (y, a, b))
    ok = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return {"n": int(ok.sum()), "delta_mae": float("nan"),
                "ci": [float("nan"), float("nan")]}
    d = np.abs(y[ok] - a[ok]) - np.abs(y[ok] - b[ok])
    rng = np.random.default_rng(seed)
    boot = np.array([d[rng.integers(0, d.size, d.size)].mean() for _ in range(n_boot)])
    return {"n": int(ok.sum()), "delta_mae": float(d.mean()),
            "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def run_arrival_speed(cme_dir, omni, out_dir, model_dir=None,
                      label_set: str = "primary") -> dict:
    """Fit the two learned forms and score every arm on validation and test."""
    import joblib
    from lightgbm import LGBMRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = out_dir / "speed_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    df = load_matched(cme_dir, label_set=label_set)
    df = df[np.isfinite(df["v_icme"].astype(float))].reset_index(drop=True)
    X, cols = arrival_features(df, omni)
    y = df["v_icme"].to_numpy(dtype=float)
    split = df["split"].to_numpy()
    idx = {s: np.where(split == s)[0] for s in ("train", "val", "test")}
    n = {s: int(len(idx[s])) for s in idx}
    if n["train"] < 20 or n["test"] < 20:
        raise RuntimeError(f"arrival speed: too few events for {label_set!r}: {n}")

    ytr, yte = y[idx["train"]], y[idx["test"]]
    med = float(np.median(ytr))

    ridge = Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler()),
                      ("m", Ridge(alpha=1.0))])
    lgbm = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15,
                         min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
                         random_state=42, n_jobs=-1, verbosity=-1)
    fitted = {}
    for name, model in (("ridge", ridge), ("lightgbm", lgbm)):
        model.fit(X.iloc[idx["train"]], ytr)
        fitted[name] = model
        joblib.dump(model, out_dir / f"speed_{label_set}_{name}.joblib")

    tau_obs = df["transit_hours"].to_numpy(dtype=float)

    # forecast transit time from the frozen stage-22 model; never fitted here
    tau_pred = np.full(len(df), np.nan)
    mdir = Path(model_dir) if model_dir is not None else out_dir
    tau_path = mdir / f"arrival_{label_set}_lightgbm.joblib"
    tau_source = "unavailable"
    if tau_path.exists():
        tau_model = joblib.load(tau_path)
        tau_pred = np.clip(np.asarray(tau_model.predict(X), dtype=float), 6.0, 240.0)
        tau_source = str(tau_path)

    arms = {
        "median": np.full(len(df), med),
        "physics_constant_speed": physics_arrival_speed(df, np.zeros(len(df))),
        "physics_observed": physics_arrival_speed(df, tau_obs),
        "physics_predicted": physics_arrival_speed(df, tau_pred),
        "ridge": fitted["ridge"].predict(X),
        "lightgbm": fitted["lightgbm"].predict(X),
    }
    # DEC-075 pre-registers the five arms above the constant-speed diagnostic; the
    # diagnostic was added after the first scoring run to separate two failure causes
    # (acceleration extrapolation vs the geometry itself). It is reported for
    # interpretation only and selects nothing.
    preregistered = {"median", "physics_observed", "physics_predicted", "ridge", "lightgbm"}

    ref_obs = arms["physics_observed"][idx["test"]]
    ref_med = arms["median"][idx["test"]]
    res: dict[str, Any] = {
        "label_set": label_set,
        "label": "v_icme (ICME speed measured at L1)",
        "n": n,
        "median_train_kms": med,
        "n_features": len(cols),
        "features": cols,
        "physics": "v_arrival = v_linear + a * tau, clipped to "
                   f"[{SPEED_MIN_KMS}, {SPEED_MAX_KMS}] km/s",
        "transit_source": tau_source,
        "selection": "none — arms fixed a priori, all reported (DEC-075)",
        "arms": {},
    }

    for name, p in arms.items():
        rec: dict[str, Any] = {
            "val": score_speed(y[idx["val"]], p[idx["val"]]),
            "test": score_speed(yte, p[idx["test"]]),
            "forecast": name in ("physics_constant_speed", "physics_predicted",
                                 "ridge", "lightgbm"),
            "preregistered": name in preregistered,
        }
        rec["test"]["skill_vs_median"] = E.skill_score(yte, p[idx["test"]], ref_med)
        rec["test"]["skill_vs_physics_observed"] = E.skill_score(yte, p[idx["test"]], ref_obs)
        res["arms"][name] = rec

        pd.DataFrame({"timestamp": df["t"].to_numpy()[idx["test"]],
                      "y_true": yte, "y_pred": p[idx["test"]]}).to_parquet(
            pred_dir / f"speed_{label_set}_{name}_test.parquet", index=False)

    res["paired"] = {
        "constant_speed_minus_median": _paired_speed_delta(
            yte, arms["median"][idx["test"]], arms["physics_constant_speed"][idx["test"]]),
        "physics_predicted_minus_median": _paired_speed_delta(
            yte, arms["median"][idx["test"]], arms["physics_predicted"][idx["test"]]),
        "ridge_minus_median": _paired_speed_delta(
            yte, arms["median"][idx["test"]], arms["ridge"][idx["test"]]),
        "lightgbm_minus_median": _paired_speed_delta(
            yte, arms["median"][idx["test"]], arms["lightgbm"][idx["test"]]),
    }
    return res


# --------------------------------------------------------------------------------------
# CME-associated disturbance
# --------------------------------------------------------------------------------------

def build_disturbance_table(cme_dir, omni, aia_path, label_set: str = "primary",
                            threshold_nt: float = STORM_THRESHOLD_NT
                            ) -> tuple[pd.DataFrame, list[str]]:
    """One row per documented association: causal features + the storm label.

    The feature block is stage 16's pre-eruption builder (trailing 6 h L1 state,
    previous-day AIA summary, month terms) plus ``is_halo``, which the catalogue
    reports at first appearance. No geomagnetic quantity is an input; ``dst_min``
    is the target and is asserted absent from the design.
    """
    df = load_matched(cme_dir, label_set=label_set)
    df = df[np.isfinite(df["dst_min"].astype(float))].reset_index(drop=True)
    t = pd.to_datetime(df["t"], utc=True)

    pre = _pre_event_features(omni, t)
    aia = _aia_previous_day(aia_path, t)
    feat = pd.concat([pre.drop(columns=["timestamp_utc"]).reset_index(drop=True),
                      aia.drop(columns=["date"]).reset_index(drop=True)], axis=1)
    feat["month_sin"] = np.sin(2 * np.pi * t.dt.month / 12.0)
    feat["month_cos"] = np.cos(2 * np.pi * t.dt.month / 12.0)
    feat["is_halo"] = (df["is_halo"].astype("boolean").fillna(False)
                       .astype(bool).astype(float).to_numpy())
    feat = feat.loc[:, ~feat.columns.duplicated()]
    feat.insert(0, "timestamp_utc", t.to_numpy())
    feat["y"] = (df["dst_min"].to_numpy(dtype=float) <= threshold_nt).astype(int)
    feat["dst_min"] = df["dst_min"].to_numpy(dtype=float)
    feat["split"] = df["split"].to_numpy()

    cols = [c for c in feat.columns
            if c not in ("timestamp_utc", "y", "dst_min", "split")]
    leaked = sorted(set(cols) & set(LABEL_COLUMNS))
    if leaked:
        raise ValueError(f"disturbance design reads a post-arrival column: {leaked}")
    return feat, cols


def run_disturbance(table: pd.DataFrame, cols: list[str], out_dir,
                    threshold_nt: float = STORM_THRESHOLD_NT) -> dict:
    """Fit the two a-priori forms and score the fixed 0.5 threshold once on test."""
    from lightgbm import LGBMClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split = table["split"].to_numpy()
    idx = {s: np.where(split == s)[0] for s in ("train", "val", "test")}
    n = {s: int(len(idx[s])) for s in idx}
    y = table["y"].to_numpy(dtype=int)
    out: dict[str, Any] = {
        "label": f"dst_min <= {threshold_nt:g} nT",
        "conditioning": "P(storm | CME with a documented Earth association); "
                        "membership in matched_events already implies arrival",
        "n": n, "positives": {s: int(y[idx[s]].sum()) for s in idx},
        "base_rate": {s: float(y[idx[s]].mean()) if len(idx[s]) else float("nan")
                      for s in idx},
        "n_features": len(cols),
        "threshold": 0.5,
        "selection": "none — two forms fixed a priori (DEC-075)",
        "models": {},
    }
    n_pos = out["positives"]["train"]
    n_neg = n["train"] - n_pos
    if n_pos < 10 or n_neg < 10:
        out["verdict"] = "NOT ESTIMABLE"
        out["reason"] = f"train block has {n_pos} positives and {n_neg} negatives"
        return out

    forms = {
        "logistic": Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("sc", StandardScaler()),
                              ("m", LogisticRegression(max_iter=2000, random_state=42))]),
        "lightgbm": LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                                   min_child_samples=10, subsample=0.8,
                                   colsample_bytree=0.8, random_state=42,
                                   n_jobs=-1, verbosity=-1),
    }

    Xtr, ytr = table[cols].iloc[idx["train"]], y[idx["train"]]
    usable = [c for c in cols if Xtr[c].notna().any()]
    dropped = sorted(set(cols) - set(usable))
    out["n_features_used"] = len(usable)
    out["dropped_all_nan"] = dropped
    Xtr = Xtr[usable]
    for name, model in forms.items():
        model.fit(Xtr, ytr)
        p = model.predict_proba(table[usable])[:, 1]
        rec: dict[str, Any] = {"val": {}, "test": {}}
        for s in ("val", "test"):
            ys, ps = y[idx[s]], p[idx[s]]
            rec[s] = {
                "pr_auc": E.pr_auc(ys, ps),
                "roc_auc": E.roc_auc(ys, ps),
                "brier": E.brier(ys, ps),
                "base_rate": float(ys.mean()) if len(ys) else float("nan"),
                **E.threshold_report(ys, ps, 0.5),
            }
        out["models"][name] = rec
        pd.DataFrame({"timestamp": table["timestamp_utc"].to_numpy()[idx["test"]],
                      "y_true": y[idx["test"]],
                      "y_pred": p[idx["test"]]}).to_parquet(
            out_dir / f"disturbance_{name}_test.parquet", index=False)

    # the reference is the training base rate, not the test base rate
    base = float(y[idx["train"]].mean())
    out["climatology"] = {"base_rate_train": base,
                          "test_pr_auc": E.pr_auc(y[idx["test"]],
                                                  np.full(len(idx["test"]), base)),
                          "test_brier": E.brier(y[idx["test"]],
                                                np.full(len(idx["test"]), base))}
    out["verdict"] = "ESTIMABLE"
    return out
