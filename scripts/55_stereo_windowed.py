"""Stage 55 — windowed STEREO arm: features as-of eruption+24 h (DEC-095).

Completes remaining-work item 4. The DEC-091 event-window frames sit at offsets
0..+48 h after eruption, so the DEC-093 event-time join could use almost none
of them (17/89 test events). This stage moves the issue time to eruption+24 h —
still pre-arrival for the evaluated subset (transit_hours > 24 required) — and
joins each STEREO-A instrument's latest frame at-or-before issue (48 h max age).

Arms (primary label set, stage-22 forms/hyperparameters, train fit only):
``stereo_a_w24`` (base + STEREO-A@+24h) paired vs the frozen base arm, and
``lasco_stereo_a_w24`` (base + LASCO@event + STEREO-A@+24h) paired vs the
frozen stage-53 LASCO arm. Estimable iff >= 30 evaluable test events
(transit > 24 h and both A instruments covered at issue). No adoption.

Outputs: ``results/exp_42_stereo_windowed/{summary.json,coverage.csv,predictions/}``.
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
from vssc_sw.v2.stereo_features import INSTRUMENTS_A  # noqa: E402

ISSUE_OFFSET_H = 24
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
    exp = P["results"] / "exp_42_stereo_windowed"
    (exp / "predictions").mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 55 — windowed STEREO arm, issue at eruption+24h (DEC-095)", flush=True)
    print("=" * 70, flush=True)

    omni = load_omni()
    df = A.load_matched(P["cme_dir"], label_set="primary")
    X, _cols = A.arrival_features(df, omni)
    y = df["transit_hours"].to_numpy(dtype=float)
    split = df["split"].to_numpy()
    idx = {s: np.flatnonzero(split == s) for s in ("train", "val", "test")}
    issue_times = pd.DatetimeIndex(pd.to_datetime(df["t"], utc=True)) + pd.Timedelta(
        hours=ISSUE_OFFSET_H)

    stereo_table = pd.read_parquet(P["processed"] / "stereo_features.parquet")
    stereo_joined = {}
    for inst in INSTRUMENTS_A:
        sub = stereo_table[stereo_table["instrument"] == inst]
        stereo_joined[inst] = join_causal(sub, issue_times, max_age_h=MAX_AGE_HOURS,
                                          prefix=f"{inst}_")
    cov_stereo = np.ones(len(df), dtype=bool)
    for inst in INSTRUMENTS_A:
        cov_stereo &= stereo_joined[inst][f"{inst}_age_hours"].notna().to_numpy()

    lasco_table = pd.read_parquet(P["processed"] / "coronagraph_features.parquet")
    lasco_joined = join_causal(lasco_table, df["t"], max_age_h=MAX_AGE_HOURS)
    arrival = json.loads((P["results"] / "exp_10_cme_arrival/arrival.json")
                         .read_text(encoding="utf-8"))
    lasco_feats = arrival["primary"]["coronagraph_arm"]["features"]
    lasco_cols = [c for c in lasco_joined.columns
                  if c in set(lasco_feats) | {"coro_age_hours"}]
    cov_lasco = lasco_joined["coro_age_hours"].notna().to_numpy()

    evaluable = cov_stereo & (y > ISSUE_OFFSET_H)
    coverage = {}
    for s in ("train", "val", "test"):
        m = split == s
        coverage[s] = {"n": int(m.sum()),
                       "n_evaluable": int((evaluable & m).sum()),
                       "n_stereo_covered": int((cov_stereo & m).sum()),
                       "n_lasco_covered": int((cov_lasco & m).sum())}
    print(f"[55] coverage: {coverage}", flush=True)

    def design(parts: list[pd.DataFrame]) -> pd.DataFrame:
        return pd.concat([X.reset_index(drop=True)]
                         + [p.reset_index(drop=True) for p in parts], axis=1)

    arms_X = {
        "stereo_a_w24": design([stereo_joined[i] for i in INSTRUMENTS_A]),
        "lasco_stereo_a_w24": design([lasco_joined[lasco_cols]]
                                     + [stereo_joined[i] for i in INSTRUMENTS_A]),
    }

    exp10 = P["results"] / "exp_10_cme_arrival"
    exp40 = P["results"] / "exp_40_coronagraph_coverage/predictions"
    te = idx["test"]
    ts_te = pd.DatetimeIndex(pd.to_datetime(df["t"].to_numpy()[te], utc=True))
    ev_te = evaluable[te]
    both_te = ev_te & cov_lasco[te]

    out: dict = {
        "stage": 55, "decision": "DEC-095",
        "design": {"issue_offset_h": ISSUE_OFFSET_H,
                   "arms": list(arms_X), "forms": ["ridge", "lightgbm"],
                   "evaluable_rule": (f"transit_hours > {ISSUE_OFFSET_H} and both "
                                      "STEREO-A instruments covered at issue"),
                   "min_evaluable": MIN_EVALUABLE},
        "coverage_primary": coverage,
        "models": {},
    }

    for form, proto in _forms().items():
        base_df = pd.read_parquet(exp10 / f"arrival_primary_{form}_test.parquet")
        base_map = dict(zip(pd.to_datetime(base_df["timestamp"], utc=True),
                            base_df["y_pred"], strict=False))
        base_pred = np.array([base_map.get(t, np.nan) for t in ts_te], dtype=float)
        lasco_map = {}
        lp = exp40 / f"primary_{form}_test_covered.parquet"
        if lp.exists():
            ldf = pd.read_parquet(lp)
            lasco_map = dict(zip(pd.to_datetime(ldf["timestamp"], utc=True),
                                 ldf["y_pred_coronagraph"], strict=False))
        lasco_pred = np.array([lasco_map.get(t, np.nan) for t in ts_te], dtype=float)

        rec: dict = {}
        preds_store: dict[str, np.ndarray] = {}
        for arm, Xb in arms_X.items():
            model = copy.deepcopy(proto)
            model.fit(Xb.iloc[idx["train"]], y[idx["train"]])
            pred_all = np.asarray(model.predict(Xb), dtype=float)
            preds_store[arm] = pred_all[te]
            if arm == "stereo_a_w24":
                m_ = ev_te
                rec[arm] = {
                    "test_evaluable": A._score(y[te][m_], pred_all[te][m_], ref=base_pred[m_]),
                    "paired_vs_base": A._paired_delta(y[te][m_], base_pred[m_], pred_all[te][m_]),
                    "n_test_evaluable": int(m_.sum()),
                }
            else:
                m_ = both_te
                rec[arm] = {
                    "test_evaluable_both": A._score(y[te][m_], pred_all[te][m_],
                                                    ref=lasco_pred[m_]),
                    "paired_vs_lasco": A._paired_delta(y[te][m_], lasco_pred[m_],
                                                       pred_all[te][m_]),
                    "paired_vs_base": A._paired_delta(y[te][m_], base_pred[m_],
                                                      pred_all[te][m_]),
                    "n_test_evaluable_both": int(m_.sum()),
                }
            print(f"[55] {form:9s} {arm:18s} fitted", flush=True)
        out["models"][form] = rec
        pd.DataFrame({
            "timestamp": ts_te.to_numpy(),
            "event_id": df["event_id"].to_numpy()[te],
            "y_true": y[te],
            "transit_hours": y[te],
            "y_pred_base": base_pred,
            "y_pred_lasco": lasco_pred,
            "y_pred_stereo_a_w24": preds_store["stereo_a_w24"],
            "y_pred_lasco_stereo_a_w24": preds_store["lasco_stereo_a_w24"],
            "evaluable": ev_te, "lasco_covered": cov_lasco[te],
        }).to_parquet(exp / "predictions" / f"primary_{form}_test.parquet", index=False)

    n_eval = coverage["test"]["n_evaluable"]
    out["estimable"] = bool(n_eval >= MIN_EVALUABLE)
    out["verdict"] = "ESTIMABLE" if out["estimable"] else "NOT ESTIMABLE"

    with open(exp / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_strict_json(out), f, indent=2, allow_nan=False)
    pd.DataFrame([{"split": s, **c} for s, c in coverage.items()]).to_csv(
        exp / "coverage.csv", index=False)
    print(f"[55] verdict={out['verdict']} evaluable test={n_eval} -> {exp}", flush=True)
    print("STAGE 55 OK", flush=True)


if __name__ == "__main__":
    main()
