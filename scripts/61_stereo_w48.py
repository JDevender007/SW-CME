"""Stage 61 — STEREO +48h window and B-headline arms (DEC-105).

Completes the DEC-095 design grid: (a) STEREO-A joined as-of eruption+48 h
(evaluable = transit > 48 h and both A instruments covered at issue), and
(b) STEREO-B headline arm joined as-of eruption+24 h (COR1-B+COR2-B only).
STEREO-B contact ended 2014-09-27, so test coverage is zero by construction:
the B arm's pre-registered verdict is NOT ESTIMABLE on validation/test, and
its train-era paired diagnostic (fit on train, scored on covered train
events vs the frozen base model) is reported as in-sample diagnostics only.
Stage-22 forms/hyperparameters, primary label set. No adoption.

Outputs: ``results/exp_48_stereo_w72/{summary.json,coverage.csv,predictions/}``.
"""
from __future__ import annotations

import copy
import json
import math
import numbers
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import arrival as A  # noqa: E402
from vssc_sw.v2.coronagraph import MAX_AGE_HOURS, join_causal  # noqa: E402
from vssc_sw.v2.dataset import load_omni  # noqa: E402
from vssc_sw.v2.stereo_features import INSTRUMENTS_A, INSTRUMENTS_B  # noqa: E402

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
    exp = P["results"] / "exp_48_stereo_w72"
    (exp / "predictions").mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 61 — STEREO +48h window and B-headline arms (DEC-105)", flush=True)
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

    def cov_of(joined: dict, instruments) -> np.ndarray:
        m = np.ones(len(df), dtype=bool)
        for inst in instruments:
            m &= joined[inst][f"{inst}_age_hours"].notna().to_numpy()
        return m

    j48 = joined_at(48, INSTRUMENTS_A)
    j24b = joined_at(24, INSTRUMENTS_B)
    cov_a48 = cov_of(j48, INSTRUMENTS_A)
    cov_b24 = cov_of(j24b, INSTRUMENTS_B)
    ev48 = cov_a48 & (y > 48)

    coverage = {}
    for s in ("train", "val", "test"):
        m = split == s
        coverage[s] = {"n": int(m.sum()),
                       "n_evaluable_w48": int((ev48 & m).sum()),
                       "n_b_covered_w24": int((cov_b24 & m).sum())}
    print(f"[61] coverage: {coverage}", flush=True)

    def design(parts):
        return pd.concat([X.reset_index(drop=True)]
                         + [p.reset_index(drop=True) for p in parts], axis=1)

    arms_X = {
        "stereo_a_w48": design([j48[i] for i in INSTRUMENTS_A]),
        "stereo_b_w24": design([j24b[i] for i in INSTRUMENTS_B]),
    }

    exp10 = P["results"] / "exp_10_cme_arrival"
    te = idx["test"]
    ts_te = pd.DatetimeIndex(pd.to_datetime(df["t"].to_numpy()[te], utc=True))

    out: dict = {
        "stage": 61, "decision": "DEC-105",
        "design": {"arms": list(arms_X), "forms": ["ridge", "lightgbm"],
                   "evaluable_w48": "transit>48h and both A covered at +48h",
                   "b_headline": ("COR1-B+COR2-B only at +24h; B contact ended "
                                  "2014-09-27 so test coverage is zero by construction")},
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
            if arm == "stereo_a_w48":
                m_ = ev48[te]
                rec[arm] = {
                    "test_evaluable": A._score(y[te][m_], pred_all[te][m_], ref=base_pred[m_]),
                    "paired_vs_base": A._paired_delta(y[te][m_], base_pred[m_], pred_all[te][m_]),
                    "n_test_evaluable": int(m_.sum()),
                }
            else:
                # B headline: test coverage is zero by construction (B ended 2014);
                # report the train-era diagnostic vs the frozen base model instead.
                base_model = joblib.load(
                    P["models"] / "v2/arrival" / f"arrival_primary_{form}.joblib")
                base_train_pred = np.asarray(base_model.predict(X.iloc[idx["train"]]),
                                             dtype=float)
                diag_mask = cov_b24[idx["train"]] & (y[idx["train"]] > 24)
                rec[arm] = {
                    "test_b_covered": int(cov_b24[te].sum()),
                    "train_diagnostic_paired_vs_base": A._paired_delta(
                        y[idx["train"]][diag_mask], base_train_pred[diag_mask],
                        pred_all[idx["train"]][diag_mask]),
                    "n_train_diagnostic": int(diag_mask.sum()),
                    "note": "in-sample diagnostic only; B has no val/test coverage",
                }
            d = rec[arm].get("paired_vs_base") or rec[arm]["train_diagnostic_paired_vs_base"]
            print(f"[61] {form:9s} {arm:14s} delta={d['delta_mae']:+.2f}h "
                  f"CI [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]", flush=True)
        out["models"][form] = rec
        pd.DataFrame({
            "timestamp": ts_te.to_numpy(),
            "event_id": df["event_id"].to_numpy()[te],
            "y_true": y[te], "transit_hours": y[te],
            "y_pred_base": base_pred,
            "y_pred_stereo_a_w48": store["stereo_a_w48"],
            "y_pred_stereo_b_w24": store["stereo_b_w24"],
            "evaluable_w48": ev48[te], "b_covered_w24": cov_b24[te],
        }).to_parquet(exp / "predictions" / f"primary_{form}_test.parquet", index=False)

    out["estimable_w48"] = bool(coverage["test"]["n_evaluable_w48"] >= MIN_EVALUABLE)
    out["b_test_covered"] = int(coverage["test"]["n_b_covered_w24"])
    out["verdict_w48"] = "ESTIMABLE" if out["estimable_w48"] else "NOT ESTIMABLE"
    out["verdict_b_headline"] = ("NOT ESTIMABLE" if out["b_test_covered"] < MIN_EVALUABLE
                                 else "ESTIMABLE")

    with open(exp / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_strict_json(out), f, indent=2, allow_nan=False)
    pd.DataFrame([{"split": s, **c} for s, c in coverage.items()]).to_csv(
        exp / "coverage.csv", index=False)
    print(f"[61] w48={out['verdict_w48']} ({coverage['test']['n_evaluable_w48']}) "
          f"B-headline={out['verdict_b_headline']} (test covered={out['b_test_covered']}) "
          f"-> {exp}", flush=True)
    print("STAGE 61 OK", flush=True)


if __name__ == "__main__":
    main()
