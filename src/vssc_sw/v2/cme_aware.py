"""CME-aware solar-wind forecasting — v2 stage 23 (tests blocked claim X-001).

The question
------------
"Does knowing that CMEs are in transit improve a 6–24 h solar-wind forecast?"

The feature, and why it is causal
---------------------------------
At forecast time ``t`` we may only use CMEs that have *already been observed*. Each
catalogued CME is assigned a predicted transit time by the stage-22 arrival model, which
uses only eruption-time catalogue quantities and the pre-``t`` L1 state. A CME is
"in transit" at ``t`` when

    observation_time + cme_lag_h  <=  t  <  observation_time + predicted_transit .

``cme_lag_h = 6`` is a conservative reporting delay: a CDAW entry is not assumed to be
usable the instant the CME appears. Nothing about the CME's eventual arrival is used, and
no CME that appears after ``t`` is visible to the model.

The five features
-----------------
``cme_n_active``        number of CMEs currently in transit
``cme_n_halo_active``   of those, how many are halo (Earth-directed candidates)
``cme_hours_to_next``   hours until the earliest predicted arrival
``cme_speed_next``      linear speed of the CME predicted to arrive first
``cme_width_next``      angular width of that CME

Honest caveat carried in the results
------------------------------------
The arrival model behind these features is itself uncertain (stage 22: median absolute
error ~13 h on the primary label set). The CME timing feature is therefore a noisy
estimate, and a null result here does not prove that accurate CME knowledge is useless —
it proves that *this* pipeline's CME knowledge does not help. Both readings are reported.
"""
from __future__ import annotations

import heapq
from typing import Any

import numpy as np
import pandas as pd

from . import eval as E
from .aia import paired_block_delta
from .arrival import arrival_features

CME_LAG_H = 6


def predict_catalog_transit(catalog: pd.DataFrame, omni: pd.DataFrame, model,
                            feature_cols: list[str], year_min: int = 2010,
                            year_max: int = 2026) -> pd.DataFrame:
    """Apply the arrival model to every catalogued CME in the project window."""
    cat = catalog.copy()
    cat["t"] = pd.to_datetime(cat["observation_time"], utc=True)
    cat = cat[(cat["t"].dt.year >= year_min) & (cat["t"].dt.year <= year_max)]
    cat = cat.dropna(subset=["linear_speed_kms"]).sort_values("t").reset_index(drop=True)
    X, _ = arrival_features(cat, omni)
    for c in feature_cols:
        if c not in X.columns:
            X[c] = np.nan
    X = X[feature_cols]
    tau = np.asarray(model.predict(X), dtype=float)
    tau = np.clip(tau, 6.0, 240.0)  # physically plausible transit window

    out = pd.DataFrame({
        "cme_id": cat["cme_id"].to_numpy(),
        "t_obs": cat["t"].to_numpy(),
        "pred_transit_h": tau,
        "pred_arrival": cat["t"].to_numpy() + pd.to_timedelta(tau, unit="h"),
        "linear_speed_kms": cat["linear_speed_kms"].to_numpy(dtype=float),
        "width_deg": cat["width_deg"].to_numpy(dtype=float),
        "is_halo": cat["is_halo"].astype(bool).to_numpy(),
    })
    return out.sort_values("pred_arrival").reset_index(drop=True)


def _sweep(times: pd.Series, events: pd.DataFrame, lag_h: int, prefix: str,
           timing: bool = True) -> pd.DataFrame:
    """Heap sweep over one event subset. Returns count (and optionally timing) columns."""
    t_ns = pd.to_datetime(times, utc=True).to_numpy("datetime64[ns]").astype("int64")
    start = (pd.to_datetime(events["t_obs"], utc=True)
             + pd.Timedelta(lag_h, unit="h")).to_numpy("datetime64[ns]").astype("int64")
    end = pd.to_datetime(events["pred_arrival"], utc=True).to_numpy("datetime64[ns]").astype("int64")
    speed = events["linear_speed_kms"].to_numpy(dtype=float)
    width = events["width_deg"].to_numpy(dtype=float)
    # sentinel speed/width so the tuple stays comparable even when a value is missing
    speed = np.where(np.isfinite(speed), speed, -1.0)
    width = np.where(np.isfinite(width), width, -1.0)

    order = np.argsort(start, kind="stable")
    n = len(t_ns)
    n_active = np.zeros(n, dtype=np.int32)
    # allocated unconditionally (the values only enter `out` when timing is on);
    # a conditional None here would make every guarded write a type error
    hours_to = np.full(n, np.nan)
    sp_next = np.full(n, np.nan)
    wd_next = np.full(n, np.nan)

    heap: list[tuple[int, float, float]] = []
    j = 0
    m = len(order)
    for i in range(n):
        t = t_ns[i]
        while j < m and start[order[j]] <= t:
            k = order[j]
            heapq.heappush(heap, (int(end[k]), float(speed[k]), float(width[k])))
            j += 1
        while heap and heap[0][0] <= t:
            heapq.heappop(heap)
        n_active[i] = len(heap)
        if timing and heap:
            e, s, w = heap[0]
            hours_to[i] = (e - t) / 3.6e12  # ns -> h
            sp_next[i] = s if s >= 0 else np.nan
            wd_next[i] = w if w >= 0 else np.nan

    out = {"timestamp_utc": pd.to_datetime(times, utc=True).to_numpy(),
           f"{prefix}_n_active": n_active}
    if timing:
        out[f"{prefix}_hours_to_next"] = hours_to
        out[f"{prefix}_speed_next"] = sp_next
        out[f"{prefix}_width_next"] = wd_next
    return pd.DataFrame(out)


def in_transit_features(times: pd.Series, events: pd.DataFrame,
                        lag_h: int = CME_LAG_H) -> pd.DataFrame:
    """Per-hour in-transit CME features.

    Two sweeps: every catalogued CME contributes to the count, but the *timing* features
    use halo CMEs only. The catalogue contains many limb events that cannot reach Earth,
    so a "next arrival" taken over all CMEs would sit near zero almost permanently and
    carry no information.
    """
    allc = _sweep(times, events, lag_h, "cme", timing=False)
    halo = _sweep(times, events[events["is_halo"].astype(bool)], lag_h, "cme_halo",
                  timing=True)
    return allc.merge(halo, on="timestamp_utc", how="left")


CME_FEATURES = ["cme_n_active", "cme_halo_n_active", "cme_halo_hours_to_next",
                "cme_halo_speed_next", "cme_halo_width_next"]


def attach_cme_features(splits: dict, cme_feats: pd.DataFrame, feature_cols: list[str]):
    """Return {split: (X_omni, X_plus, y_base_frame)} with identical row ordering."""
    key = cme_feats.set_index("timestamp_utc")
    out = {}
    for name, df in splits.items():
        ts = pd.to_datetime(df["timestamp_utc"], utc=True)
        joined = key.reindex(pd.DatetimeIndex(ts))
        Xo = df[feature_cols].reset_index(drop=True)
        Xc = pd.concat([Xo, joined.reset_index(drop=True)[CME_FEATURES]], axis=1)
        out[name] = {"omni": Xo, "plus": Xc, "df": df.reset_index(drop=True)}
    return out


def _fit_arm(Xtr, ytr_fit, Xte, seed: int):
    from lightgbm import LGBMRegressor
    m = LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=31,
                      subsample=0.8, colsample_bytree=0.8, random_state=seed,
                      n_jobs=-1, verbosity=-1)
    m.fit(Xtr, ytr_fit)
    return m.predict(Xte)


def run_cme_aware(ds: dict, cme_feats: pd.DataFrame, params=("flow_speed_kms",),
                  horizons=(6, 12, 24), seeds=(42,), residual: bool = True) -> dict:
    """Paired OMNI-only vs OMNI+CME comparison on identical rows."""
    feature_cols = ds["feature_cols"]
    data = attach_cme_features(ds["splits"], cme_feats, feature_cols)
    out: dict[str, Any] = {"cme_lag_h": CME_LAG_H, "features": CME_FEATURES,
           "residual_target": bool(residual), "tasks": {}}

    for p in params:
        for h in horizons:
            target = f"target_{p}_{h}h"
            frames = {}
            for s in ("train", "test"):
                d = data[s]
                df = d["df"]
                ok = df[target].notna() & np.isfinite(df[p].to_numpy(dtype=float))
                frames[s] = {"omni": d["omni"][ok], "plus": d["plus"][ok],
                             "y": df[target].to_numpy(dtype=float)[ok.to_numpy()],
                             "base": df[p].to_numpy(dtype=float)[ok.to_numpy()]}
            ytr = frames["train"]["y"]
            btr = frames["train"]["base"]
            yte = frames["test"]["y"]
            bte = frames["test"]["base"]
            ytr_fit = ytr - btr if residual else ytr

            per_seed = []
            for seed in seeds:
                pa = _fit_arm(frames["train"]["omni"], ytr_fit,
                              frames["test"]["omni"], seed)
                pb = _fit_arm(frames["train"]["plus"], ytr_fit,
                              frames["test"]["plus"], seed)
                if residual:
                    pa = pa + bte
                    pb = pb + bte
                diff = paired_block_delta(yte, pa, pb, block=24, n_boot=500, seed=seed)
                per_seed.append({"seed": seed, "delta": diff,
                                 "mae_omni": E.mae(yte, pa),
                                 "mae_plus": E.mae(yte, pb),
                                 "pr_auc_note": None})
                print(f"[cme-aware {p:20s} +{h:2d}h seed={seed}] "
                      f"MAE omni={E.mae(yte, pa):.4f} plus={E.mae(yte, pb):.4f} "
                      f"dMAE={diff['delta_mae']:+.4f} "
                      f"CI [{diff['ci_low']:+.4f}, {diff['ci_high']:+.4f}] "
                      f"sig={diff['significant']}", flush=True)

            deltas = [r["delta"]["delta_mae"] for r in per_seed]
            sig = [r["delta"]["significant"] for r in per_seed]
            out["tasks"][f"{p}_{h}h"] = {
                "param": p, "horizon_h": h, "n_train": int(len(ytr)),
                "n_test": int(len(yte)), "per_seed": per_seed,
                "delta_mean": float(np.mean(deltas)),
                "delta_min": float(np.min(deltas)), "delta_max": float(np.max(deltas)),
                "n_significant": int(np.sum(sig)), "n_seeds": len(seeds),
                "cme_feature_coverage_test": float(
                    frames["test"]["plus"]["cme_n_active"].notna().mean()),
                "frac_test_with_cme_in_transit": float(
                    (frames["test"]["plus"]["cme_n_active"] > 0).mean()),
            }
    return out


def load_arrival_model(models_dir, label_set: str = "primary", kind: str = "ridge"):
    import joblib
    return joblib.load(models_dir / "v2" / "arrival" / f"arrival_{label_set}_{kind}.joblib")
