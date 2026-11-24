"""Required baselines: persistence, 27-day recurrence, climatology, Ridge, SVR.

Persistence and recurrence are computed from the observed series itself and are
therefore label-free. Climatology is a (month, hour) mean fitted on the training
period only. Ridge and SVR are trained on the same causal feature matrix as the
gradient-boosted models, so any gain over them is attributable to non-linearity
rather than to a richer input set.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import eval as E
from .dataset import PARAMS, load_omni
from .models import make_model

RECURRENCE_H = 27 * 24  # 648 h


def recurrence_series() -> pd.DataFrame:
    """27-day (Carrington-scale) recurrence: observed value one solar rotation earlier."""
    omni = load_omni()
    out = pd.DataFrame({"timestamp_utc": omni["timestamp_utc"]})
    for p in PARAMS:
        out[f"rec_{p}"] = omni[p].astype(float).shift(RECURRENCE_H)
    return out


def climatology_table(train: pd.DataFrame) -> dict:
    """(month, hour) -> mean. Fitted on train rows only, never on val/test."""
    ts = pd.to_datetime(train["timestamp_utc"])
    key = pd.DataFrame({"month": ts.dt.month, "hour": ts.dt.hour})
    table = {}
    for p in PARAMS:
        s = train[p].astype(float)
        grp = s.groupby([key["month"], key["hour"]]).mean()
        table[p] = grp.to_dict()
    return table


def _clim_lookup(table: dict, param: str, ts: pd.Series) -> np.ndarray:
    keys = list(zip(pd.to_datetime(ts).dt.month, pd.to_datetime(ts).dt.hour))
    m = table[param]
    return np.array([m.get(k, np.nan) for k in keys], dtype=float)


def _activity_class(v: np.ndarray) -> np.ndarray:
    out = np.full(len(v), "unknown", dtype=object)
    ok = np.isfinite(v)
    out[ok & (v < 400)] = "quiet"
    out[ok & (v >= 400) & (v < 600)] = "disturbed"
    out[ok & (v >= 600)] = "storm"
    return out


def run_baselines(splits: dict, horizons, out_dir, pred_dir=None) -> dict:
    """Evaluate the non-learned baselines (persistence, recurrence, climatology)."""
    rec = recurrence_series().set_index("timestamp_utc")
    clim = climatology_table(splits["train"])
    results, rows = {}, []
    for p, meta in PARAMS.items():
        for h in horizons:
            target = f"target_{p}_{h}h"
            rec_map = {}
            for sname in ("train", "val", "test"):
                df = splits[sname]
                y = df[target].to_numpy(dtype=float)
                ts = pd.to_datetime(df["timestamp_utc"])
                # persistence: value at forecast time t
                pers = df[p].to_numpy(dtype=float)
                # recurrence: value at t - 27 d
                rr = rec["rec_%s" % p].reindex(ts).to_numpy(dtype=float)
                # climatology: train (month, hour) mean
                cl = _clim_lookup(clim, p, ts)
                for bname, pred in (("persistence", pers),
                                    ("recurrence27d", rr),
                                    ("climatology", cl)):
                    key = f"{bname}_{p}_{h}h"
                    m = E.metrics(y, pred)
                    m["skill_vs_persistence"] = E.skill_score(y, pred, pers)
                    results.setdefault(key, {})[sname] = m
                    if sname == "test":
                        rows.append({"baseline": bname, "param": p, "horizon_h": h, **m})
                    if sname == "test" and pred_dir is not None:
                        ok = np.isfinite(y) & np.isfinite(pred)
                        pd.DataFrame({"timestamp": ts[ok], "y_true": y[ok],
                                      "y_pred": pred[ok]}).to_parquet(
                            pred_dir / f"{key}_test.parquet", index=False)

    table = pd.DataFrame(rows)
    table["activity"] = "all"
    # activity breakdown on the storm/quiet split for Vsw only (defined on the target)
    breakdown = []
    for b in ("persistence", "recurrence27d", "climatology"):
        for h in horizons:
            target = f"target_flow_speed_kms_{h}h"
            df = splits["test"]
            for a in ("quiet", "disturbed", "storm"):
                y = df[target].to_numpy(dtype=float)
                pred = (df["flow_speed_kms"].to_numpy(dtype=float) if b == "persistence"
                        else rec["rec_flow_speed_kms"].reindex(df["timestamp_utc"]).to_numpy(dtype=float)
                        if b == "recurrence27d"
                        else _clim_lookup(clim, "flow_speed_kms", df["timestamp_utc"]))
                mask = _activity_class(y) == a
                m = E.metrics(y[mask], pred[mask])
                breakdown.append({"baseline": b, "param": "flow_speed_kms",
                                  "horizon_h": h, "activity": a, **m})
    btable = pd.DataFrame(breakdown)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "baselines_test.csv", index=False)
    btable.to_csv(out_dir / "baselines_activity_vsw.csv", index=False)
    with open(out_dir / "baselines.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=float)

    # persistence reference MAE per (param, horizon) used for skill scores elsewhere
    ref = table[table["baseline"] == "persistence"][["param", "horizon_h", "MAE"]]
    ref = ref.rename(columns={"MAE": "persistence_MAE"})
    ref.to_csv(out_dir / "persistence_reference.csv", index=False)
    print(table.pivot_table(index=["param", "horizon_h"], columns="baseline",
                            values="MAE").round(3).to_string(), flush=True)
    return {"results": results, "table": table, "activity": btable,
            "persistence_ref": ref, "recurrence": rec, "climatology": clim}


def run_linear_models(splits: dict, feature_cols, horizons, out_dir, pred_dir,
                      model_dir, param: str = "flow_speed_kms") -> dict:
    """Ridge and SVR on the shared feature matrix (Vsw primary task)."""
    from .models import run_one

    out = {}
    for name in ("ridge", "svr"):
        for h in horizons:
            out[f"{name}_{h}h"] = run_one(name, param, h, splits, feature_cols,
                                          out_dir, pred_dir, model_dir)
    return out
