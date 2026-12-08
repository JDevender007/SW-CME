"""CME transit-time (arrival) forecasting — v2 stage 22.

What this task is
-----------------
Given a CME that has just left the Sun (CDAW catalogue entry: linear speed, angular
width, position angle, acceleration, mass) and the L1 state *before* the event, predict
how many hours the CME will take to reach Earth. This is a causally well-posed task: the
CME has already erupted, so the prediction is a transit-time estimate, not a launch
forecast.

Label policy
------------
DEC-008 makes ``match_method == "catalog_association"`` the primary label set: those are
the documented Richardson–Cane associations. The geometric ``nearest_in_window`` matches
(47.5 % of the full table) are a sensitivity analysis only, because they are a
time-window heuristic rather than a documented correspondence.

Why nothing is selected on validation
-------------------------------------
The primary label set has 79 train, **9 validation** and 89 test events. Nine events
cannot support a model choice, and selecting on them would be noise. The four model
forms are therefore fixed a priori (DEC-027) and all four are reported on test:

* ``median``   — constant train-period median transit (climatological reference),
* ``physics``  — constant-speed propagation, ``tau = 1 AU / v_linear`` (the standard
  first-order baseline), fitted with no parameters,
* ``ridge``    — linear correction on the eruption-time features,
* ``lightgbm`` — non-linear correction on the same features.

The primary comparison is ``ridge`` versus ``physics``; it was fixed before the test
split was touched.

Excluded on purpose
-------------------
``v_icme``, ``v_max``, ``b_max_nt``, ``dst_min`` and ``quality`` are measured during or
after the ICME passage, so they would leak the answer. Only eruption-time catalogue
quantities, the pre-event L1 state and calendar terms are used as inputs.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import eval as E
from .cme_tasks import _pre_event_features
from .coronagraph import MAX_AGE_HOURS, join_causal

AU_KM = 149_597_870.7
MIN_SPEED_KMS = 50.0

#: Eruption-time inputs. Every one is measured at or before CME first appearance.
CME_ERUPTION_COLS = ("linear_speed_kms", "width_deg", "mpa_deg", "central_pa_deg",
                     "accel_mss", "mass_g", "is_halo")


def _halo_mask(s: pd.Series) -> pd.Series:
    """Robust boolean for the ``is_halo`` column (stored as bool in the catalogue and as
    ``object`` with one missing value in the matched table)."""
    if s.dtype == bool:
        return s
    return s.astype("boolean").fillna(False).astype(bool)


def load_matched(cme_dir, label_set: str = "primary") -> pd.DataFrame:
    """Load Richardson–Cane matches and tag each event with its chronological split.

    ``label_set='primary'`` keeps documented associations; ``'all'`` is the sensitivity
    set that also includes the geometric time-window matches.
    """
    import yaml

    from ..config import PROJECT_ROOT

    df = pd.read_parquet(cme_dir / "matched_events.parquet")
    if label_set == "primary":
        df = df[df["match_method"] == "catalog_association"].copy()
    df = df.dropna(subset=["transit_hours", "cme_observation_time"]).copy()
    df["t"] = pd.to_datetime(df["cme_observation_time"], utc=True)
    df["arrival"] = pd.to_datetime(df["arrival_time"], utc=True)

    with open(PROJECT_ROOT / "configs" / "splits.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    tr = pd.Timestamp(cfg["splits"]["train"]["start"], tz="UTC")
    tr_end = pd.Timestamp(cfg["splits"]["train"]["end"], tz="UTC") + pd.Timedelta(1, unit="D")
    va = pd.Timestamp(cfg["splits"]["val"]["start"], tz="UTC")
    va_end = pd.Timestamp(cfg["splits"]["val"]["end"], tz="UTC") + pd.Timedelta(1, unit="D")

    split = np.full(len(df), "test", dtype=object)
    split[df["t"] < tr] = "pre"
    split[(df["t"] >= tr) & (df["t"] < tr_end)] = "train"
    split[(df["t"] >= va) & (df["t"] < va_end)] = "val"
    df["split"] = split
    df = df[df["split"] != "pre"]
    return df.sort_values("t").reset_index(drop=True)


def arrival_features(cmes: pd.DataFrame, omni: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Build the causal design matrix for any CME table (matched events or the catalogue).

    ``cmes`` needs ``t`` (first appearance) and the eruption-time catalogue columns.
    """
    out = pd.DataFrame(index=cmes.index)
    v = cmes["linear_speed_kms"].astype(float)
    out["linear_speed_kms"] = v
    out["log_linear_speed"] = np.log1p(v.clip(lower=0))
    out["width_deg"] = cmes["width_deg"].astype(float)
    out["accel_mss"] = cmes["accel_mss"].astype(float)
    out["log_mass"] = np.log1p(cmes["mass_g"].astype(float).clip(lower=0))
    out["is_halo"] = _halo_mask(cmes["is_halo"]).astype(float)

    for src, tag in (("mpa_deg", "mpa"), ("central_pa_deg", "cpa")):
        rad = np.deg2rad(cmes[src].astype(float))
        out[f"{tag}_sin"] = np.sin(rad)
        out[f"{tag}_cos"] = np.cos(rad)

    t = pd.to_datetime(cmes["t"], utc=True)
    out["month_sin"] = np.sin(2 * np.pi * t.dt.month / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * t.dt.month / 12.0)

    # pre-event L1 state: trailing 6 h, strictly before the eruption
    pre = _pre_event_features(omni, t)
    for c in pre.columns:
        if c == "timestamp_utc" or pre[c].notna().sum() < max(10, 0.2 * len(pre)):
            continue
        out[c] = pre[c].to_numpy()

    cols = list(out.columns)
    return out, cols


def physics_transit(cmes: pd.DataFrame) -> np.ndarray:
    """Constant-speed propagation: 1 AU divided by the measured linear speed."""
    v = cmes["linear_speed_kms"].astype(float).to_numpy()
    v = np.where(np.isfinite(v), np.maximum(v, MIN_SPEED_KMS), np.nan)
    return AU_KM / v / 3600.0


def hit_rate(y, p, tol: float) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    ok = np.isfinite(y) & np.isfinite(p)
    if not ok.any():
        return float("nan")
    return float(np.mean(np.abs(y[ok] - p[ok]) <= tol))


def _score(y, p, ref=None) -> dict:
    m = E.metrics(y, p)
    m["ci_mae"] = E.block_bootstrap_ci(y, p, block=1, n_boot=1000)
    for tol in (6, 12, 24):
        m[f"within_{tol}h"] = hit_rate(y, p, tol)
    if ref is not None:
        m["skill_vs_ref"] = E.skill_score(y, p, ref)
    return m


def _paired_delta(y, pred_a, pred_b, seed: int = 42, n_boot: int = 1000) -> dict:
    """Paired MAE difference on a common event set (positive = B better than A).

    The same events are scored twice, so the comparison is paired: the quantity
    is ``mean(|y - a|) - mean(|y - b|)`` and its bootstrap interval resamples
    events, not rows of two unrelated samples.
    """
    y = np.asarray(y, dtype=float)
    a = np.asarray(pred_a, dtype=float)
    b = np.asarray(pred_b, dtype=float)
    ok = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return {"n": int(ok.sum()),
                "mae_without_coronagraph": float("nan"),
                "mae_with_coronagraph": float("nan"),
                "delta_mae": float("nan"),
                "ci": [float("nan"), float("nan")]}
    ea, eb = np.abs(y[ok] - a[ok]), np.abs(y[ok] - b[ok])
    rng = np.random.default_rng(seed)
    diffs = ea - eb
    boot = np.array([diffs[rng.integers(0, len(diffs), len(diffs))].mean()
                     for _ in range(n_boot)])
    return {"n": int(ok.sum()),
            "mae_without_coronagraph": float(ea.mean()),
            "mae_with_coronagraph": float(eb.mean()),
            "delta_mae": float(diffs.mean()),
            "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def run_arrival(cme_dir, omni, out_dir, label_set: str = "primary", model_dir=None,
                coronagraph_table=None) -> dict:
    """Fit the four a-priori models and score them on validation and test.

    ``coronagraph_table`` (stage 46) switches on the **coronagraph arm** frozen in
    DEC-072: the same two learned forms, the same hyperparameters and the same
    events, with the causally joined frame features appended. The four a-priori
    models and their numbers do not change; the arm is judged by the paired MAE
    difference on the events that actually have a frame, and the covered count
    travels with it so an uncovered period cannot be mistaken for a result.
    """
    import joblib
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if model_dir is None:
        model_dir = out_dir
    model_dir.mkdir(parents=True, exist_ok=True)

    df = load_matched(cme_dir, label_set=label_set)
    X, cols = arrival_features(df, omni)
    y = df["transit_hours"].to_numpy(dtype=float)
    split = df["split"].to_numpy()
    idx = {s: np.where(split == s)[0] for s in ("train", "val", "test")}

    n = {s: int(len(idx[s])) for s in idx}
    print(f"[arrival {label_set}] events train={n['train']} val={n['val']} test={n['test']}",
          flush=True)
    if n["train"] < 20 or n["test"] < 20:
        raise RuntimeError(f"arrival: too few events for {label_set!r}: {n}")

    ytr, yva, yte = y[idx["train"]], y[idx["val"]], y[idx["test"]]
    med = float(np.nanmedian(ytr))

    ridge = Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler()),
                      ("m", Ridge(alpha=1.0))])
    from lightgbm import LGBMRegressor
    lgbm = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15,
                         min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
                         random_state=42, n_jobs=-1, verbosity=-1)

    fitted = {}
    for name, model in (("ridge", ridge), ("lightgbm", lgbm)):
        model.fit(X.iloc[idx["train"]], ytr)
        fitted[name] = model
        joblib.dump(model, model_dir / f"arrival_{label_set}_{name}.joblib")

    preds = {
        "median": {"all": np.full(len(df), med)},
        "physics": {"all": physics_transit(df)},
        "ridge": {"all": fitted["ridge"].predict(X)},
        "lightgbm": {"all": fitted["lightgbm"].predict(X)},
    }

    res: dict[str, Any] = {"label_set": label_set, "n": n,
                           "median_train_hours": med,
           "features": cols, "n_features": len(cols),
           "physics_reference": "tau = 1 AU / v_linear",
           "selection": "none — four a-priori forms, all reported (DEC-027)",
           "models": {}}
    for name, p_all in preds.items():
        p = p_all["all"]
        rec = {
            "val": _score(yva, p[idx["val"]]),
            "test": _score(yte, p[idx["test"]], ref=p_all["all"][idx["test"]]),
        }
        # skill of every learned model is stated against the physics baseline, not itself
        rec["test"]["skill_vs_physics"] = E.skill_score(yte, p[idx["test"]],
                                                        preds["physics"]["all"][idx["test"]])
        rec["test"]["skill_vs_median"] = E.skill_score(yte, p[idx["test"]],
                                                       preds["median"]["all"][idx["test"]])
        res["models"][name] = rec

        pd.DataFrame({"timestamp": df["t"].to_numpy()[idx["test"]],
                      "y_true": yte, "y_pred": p[idx["test"]]}).to_parquet(
            out_dir / f"arrival_{label_set}_{name}_test.parquet", index=False)
        if len(idx["val"]):
            pd.DataFrame({"timestamp": df["t"].to_numpy()[idx["val"]],
                          "y_true": yva, "y_pred": p[idx["val"]]}).to_parquet(
                out_dir / f"arrival_{label_set}_{name}_val.parquet", index=False)

    for name, rec in res["models"].items():
        t = rec["test"]
        lo, hi = t["ci_mae"]
        print(f"[arrival {label_set} {name:8s}] test MAE={t['MAE']:6.2f} h "
              f"CI [{lo:6.2f},{hi:6.2f}]  R2={t['R2']:+.3f}  "
              f"within12h={t['within_12h']:.2f}  "
              f"skill_vs_physics={t['skill_vs_physics']:+.3f}", flush=True)

    if coronagraph_table is not None and len(coronagraph_table):
        res["coronagraph_arm"] = _coronagraph_arm(
            df, X, y, idx, fitted, preds, out_dir, label_set, coronagraph_table)
    return res


def _coronagraph_arm(df: pd.DataFrame, X: pd.DataFrame, y: np.ndarray, idx: dict,
                     fitted: dict, preds: dict, out_dir, label_set: str,
                     table) -> dict:
    """DEC-072 arm: same forms, same hyperparameters, frame features appended."""
    import joblib
    from lightgbm import LGBMRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    joined = join_causal(table, df["t"], max_age_h=MAX_AGE_HOURS)
    feats = [c for c in joined.columns if c != "coro_age_hours"]
    # a column with no value at all in train cannot be imputed; it is dropped and
    # named rather than left to poison the scaler with NaN
    all_nan = [c for c in feats if not joined[c].iloc[idx["train"]].notna().any()]
    feats = [c for c in feats if c not in all_nan]
    Xb = pd.concat([X.reset_index(drop=True), joined.reset_index(drop=True)], axis=1)

    covered = joined["coro_age_hours"].notna().to_numpy()
    n_covered = {s: int(covered[idx[s]].sum()) for s in ("train", "val", "test")}
    age = joined["coro_age_hours"].to_numpy(dtype=float)

    ridge = Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler()),
                      ("m", Ridge(alpha=1.0))])
    lgbm = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15,
                         min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
                         random_state=42, n_jobs=-1, verbosity=-1)
    arm = {}
    for name, model in (("ridge", ridge), ("lightgbm", lgbm)):
        model.fit(Xb.iloc[idx["train"]], y[idx["train"]])
        joblib.dump(model, out_dir / f"arrival_{label_set}_{name}_coronagraph.joblib")
        p = model.predict(Xb)
        rec = {"val": _score(y[idx["val"]], p[idx["val"]]),
               "test": _score(y[idx["test"]], p[idx["test"]])}
        rec["test"]["skill_vs_physics"] = E.skill_score(
            y[idx["test"]], p[idx["test"]], preds["physics"]["all"][idx["test"]])
        arm[name] = rec
        # paired test comparison on the events that actually have a frame
        te = idx["test"][covered[idx["test"]]]
        base = preds[name]["all"]
        arm[name]["paired_test"] = _paired_delta(y[te], base[te], p[te])
        if len(te):
            pd.DataFrame({"timestamp": df["t"].to_numpy()[te],
                          "y_true": y[te], "y_pred_base": base[te],
                          "y_pred_coronagraph": p[te],
                          "frame_age_hours": age[te]}).to_parquet(
                out_dir / f"arrival_{label_set}_{name}_coronagraph_test.parquet",
                index=False)
        d = arm[name]["paired_test"]
        print(f"[arrival {label_set} {name:8s} +coronagraph] n={d['n']:3d} "
              f"MAE {d['mae_without_coronagraph']:.2f} -> "
              f"{d['mae_with_coronagraph']:.2f} h "
              f"(delta {d['delta_mae']:+.2f} h, CI {d['ci'][0]:+.2f}..{d['ci'][1]:+.2f})",
              flush=True)

    return {
        "arm": "coronagraph (DEC-072)",
        "n_features_added": len(feats),
        "features": feats,
        "dropped_all_nan_features": all_nan,
        "n_covered": n_covered,
        "coverage_frac": {s: (n_covered[s] / len(idx[s]) if len(idx[s]) else float("nan"))
                          for s in ("train", "val", "test")},
        "max_age_hours": MAX_AGE_HOURS,
        "note": ("The four a-priori models above are unchanged. This arm adds the "
                 "causally joined frame features to the same forms and is compared "
                 "by a paired MAE difference on the test events that have a frame "
                 "at or before the eruption (max age "
                 f"{MAX_AGE_HOURS:.0f} h)."),
        "models": arm,
    }
