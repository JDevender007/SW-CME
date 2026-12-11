"""Stage 57 — STEREO +48 h window and A+B arm (DEC-098).

Completes the DEC-095 design grid: (a) STEREO-A joined as-of eruption+48 h
(evaluable = transit > 48 h and both A instruments covered at issue), and
(b) STEREO A+B joined as-of eruption+24 h (evaluable = transit > 24 h and A
covered; B columns are auxiliary). Stage-22 forms/hyperparameters, primary
label set, train fit only, paired vs the frozen base arm. No adoption.
"""
from __future__ import annotations

import copy
import json
import math
import numbers
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import arrival as A  # noqa: E402
from vssc_sw.v2.coronagraph import MAX_AGE_HOURS, join_causal  # noqa: E402
from vssc_sw.v2.dataset import load_omni  # noqa: E402
from vssc_sw.v2.stereo_features import INSTRUMENTS_A, INSTRUMENTS_ALL  # noqa: E402

MIN_EVALUABLE = 30


def _strict_json(obj):
    if isinstance(obj, dict):
        return {str(k): _strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_strict_json(v) for v in obj]
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, numbers.Integral):
        return int(obj)
    if isinstance(obj, numbers.Real):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj


def _forms():
    from lightgbm import LGBMRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "ridge": Pipeline([("imp", SimpleImputer(strategy="median")),
                           ("sc", StandardScaler()),
                           ("m", Ridge(alpha=1.0))]),
        "lightgbm": LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15,
                                  min_child_samples=10, subsample=0.8,
                                  colsample_bytree=0.8, random_state=42, n_jobs=-1,
                                  verbosity=-1),
    }


def main() -> None:
    P = paths()
    exp = P["results"] / "exp_44_stereo_w48"
    (exp / "predictions").mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 57 — STEREO +48h window and A+B arm (DEC-098)", flush=True)
    print("=" * 70, flush=True)

    omni = load_omni()
    df = A.load_matched(P["cme_dir"], label_set="primary")
    X, _cols = A.arrival_features(df, omni)
    y = df["transit_hours"].to_numpy(dtype=float)
    split = df["split"].to_numpy()
    idx = {s: np.flatnonzero(split == s) for s in ("train", "val", "test")}
    t0 = pd.DatetimeIndex(pd.to_datetime(df["t"], utc=True))

    table = pd.read_parquet(P["processed"] / "stereo_features.parquet")

    def joined_at(offset_h: int, instruments) -> dict:
        issue = t0 + pd.Timedelta(hours=offset_h)
        return {inst: join_causal(table[table["instrument"] == inst], issue,
                                  max_age_h=MAX_AGE_HOURS, prefix=f"{inst}_")
                for inst in instruments}

    j48 = joined_at(48, INSTRUMENTS_A)
    j24 = joined_at(24, INSTRUMENTS_ALL)

    def cov_of(joined: dict, instruments) -> np.ndarray:
        m = np.ones(len(df), dtype=bool)
        for inst in instruments:
            m &= joined[inst][f"{inst}_age_hours"].notna().to_numpy()
        return m

    cov_a48 = cov_of(j48, INSTRUMENTS_A)
    cov_a24 = cov_of(j24, INSTRUMENTS_A)
    ev48 = cov_a48 & (y > 48)
    ev24 = cov_a24 & (y > 24)
    coverage = {}
    for s in ("train", "val", "test"):
        m = split == s
        coverage[s] = {"n": int(m.sum()), "n_evaluable_w48": int((ev48 & m).sum()),
                       "n_evaluable_w24": int((ev24 & m).sum())}
    print(f"[57] coverage: {coverage}", flush=True)

    def design(parts):
        return pd.concat([X.reset_index(drop=True)]
                         + [p.reset_index(drop=True) for p in parts], axis=1)

    arms_X = {
        "stereo_a_w48": design([j48[i] for i in INSTRUMENTS_A]),
        "stereo_ab_w24": design([j24[i] for i in INSTRUMENTS_ALL]),
    }
    ev_sets = {"stereo_a_w48": ev48, "stereo_ab_w24": ev24}

    exp10 = P["results"] / "exp_10_cme_arrival"
    te = idx["test"]
    ts_te = pd.DatetimeIndex(pd.to_datetime(df["t"].to_numpy()[te], utc=True))

    out: dict = {
        "stage": 57, "decision": "DEC-098",
        "design": {"arms": list(arms_X), "forms": ["ridge", "lightgbm"],
                   "evaluable_w48": "transit>48h and both A covered at +48h",
                   "evaluable_w24": "transit>24h and A covered at +24h"},
        "coverage_primary": coverage,
        "models": {},
    }

    for form, proto in _forms().items():
        base_df = pd.read_parquet(exp10 / f"arrival_primary_{form}_test.parquet")
        base_map = dict(zip(pd.to_datetime(base_df["timestamp"], utc=True),
                            base_df["y_pred"], strict=False))
        base_pred = np.array([base_map.get(t, np.nan) for t in ts_te], dtype=float)
        rec: dict = {}
        store: dict[str, np.ndarray] = {}
        for arm, Xb in arms_X.items():
            model = copy.deepcopy(proto)
            model.fit(Xb.iloc[idx["train"]], y[idx["train"]])
            pred_all = np.asarray(model.predict(Xb), dtype=float)
            store[arm] = pred_all[te]
            m_ = ev_sets[arm][te]
            rec[arm] = {
                "test_evaluable": A._score(y[te][m_], pred_all[te][m_], ref=base_pred[m_]),
                "paired_vs_base": A._paired_delta(y[te][m_], base_pred[m_], pred_all[te][m_]),
                "n_test_evaluable": int(m_.sum()),
            }
            d = rec[arm]["paired_vs_base"]
            print(f"[57] {form:9s} {arm:14s} n={int(m_.sum())} delta={d['delta_mae']:+.2f}h "
                  f"CI [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]", flush=True)
        out["models"][form] = rec
        pd.DataFrame({
            "timestamp": ts_te.to_numpy(),
            "event_id": df["event_id"].to_numpy()[te],
            "y_true": y[te], "transit_hours": y[te],
            "y_pred_base": base_pred,
            "y_pred_stereo_a_w48": store["stereo_a_w48"],
            "y_pred_stereo_ab_w24": store["stereo_ab_w24"],
            "evaluable_w48": ev48[te], "evaluable_w24": ev24[te],
        }).to_parquet(exp / "predictions" / f"primary_{form}_test.parquet", index=False)

    out["estimable_w48"] = bool(coverage["test"]["n_evaluable_w48"] >= MIN_EVALUABLE)
    out["estimable_w24"] = bool(coverage["test"]["n_evaluable_w24"] >= MIN_EVALUABLE)
    out["verdict"] = "ESTIMABLE" if (out["estimable_w48"] or out["estimable_w24"]) else "NOT ESTIMABLE"

    with open(exp / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_strict_json(out), f, indent=2, allow_nan=False)
    pd.DataFrame([{"split": s, **c} for s, c in coverage.items()]).to_csv(
        exp / "coverage.csv", index=False)
    print(f"[57] verdict={out['verdict']} w48={coverage['test']['n_evaluable_w48']} "
          f"w24={coverage['test']['n_evaluable_w24']} -> {exp}", flush=True)
    print("STAGE 57 OK", flush=True)


if __name__ == "__main__":
    main()
