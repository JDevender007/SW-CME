"""Stage 60 — C3-only coronagraph arm (DEC-104).

Fits base+C3-only arrival models (stage-22 forms/hyperparameters, primary label
set, train fit only) on the stage-56 C3 feature extraction, and pairs them
against the frozen base arm and the frozen stage-53 LASCO arm on identical
covered test rows. No adoption under any outcome.

Outputs: ``results/exp_47_c3_only/{summary.json,coverage.csv,predictions/}``.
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

MIN_COVERED = 30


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
    exp = P["results"] / "exp_47_c3_only"
    (exp / "predictions").mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 60 — C3-only arm (DEC-104)", flush=True)
    print("=" * 70, flush=True)

    omni = load_omni()
    df = A.load_matched(P["cme_dir"], label_set="primary")
    X, _cols = A.arrival_features(df, omni)
    y = df["transit_hours"].to_numpy(dtype=float)
    split = df["split"].to_numpy()
    idx = {s: np.flatnonzero(split == s) for s in ("train", "val", "test")}

    c3_table = pd.read_parquet(P["processed"] / "c3_features.parquet")
    c3_joined = join_causal(c3_table, df["t"], max_age_h=MAX_AGE_HOURS, prefix="c3_")
    Xb = pd.concat([X.reset_index(drop=True), c3_joined.reset_index(drop=True)], axis=1)
    cov_c3 = c3_joined["c3_age_hours"].notna().to_numpy()

    lasco_table = pd.read_parquet(P["processed"] / "coronagraph_features.parquet")
    lasco_joined = join_causal(lasco_table, df["t"], max_age_h=MAX_AGE_HOURS)
    cov_lasco = lasco_joined["coro_age_hours"].notna().to_numpy()

    coverage = {}
    for s in ("train", "val", "test"):
        m = split == s
        coverage[s] = {"n": int(m.sum()), "n_c3": int((cov_c3 & m).sum()),
                       "n_both": int((cov_c3 & cov_lasco & m).sum())}
    print(f"[60] coverage: {coverage}", flush=True)

    exp10 = P["results"] / "exp_10_cme_arrival"
    exp40 = P["results"] / "exp_40_coronagraph_coverage/predictions"
    te = idx["test"]
    ts_te = pd.DatetimeIndex(pd.to_datetime(df["t"].to_numpy()[te], utc=True))

    out: dict = {"stage": 60, "decision": "DEC-104",
                 "design": {"arm": "base + C3-only (stage-56 extraction)",
                            "paired_vs": ["frozen base", "frozen LASCO (stage 53)"]},
                 "coverage_primary": coverage, "models": {}}

    for form, proto in _forms().items():
        model = copy.deepcopy(proto)
        model.fit(Xb.iloc[idx["train"]], y[idx["train"]])
        pred_all = np.asarray(model.predict(Xb), dtype=float)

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

        m_c3 = cov_c3[te]
        m_both = cov_c3[te] & cov_lasco[te]
        rec = {
            "test_c3_covered": A._score(y[te][m_c3], pred_all[te][m_c3], ref=base_pred[m_c3]),
            "paired_vs_base": A._paired_delta(y[te][m_c3], base_pred[m_c3], pred_all[te][m_c3]),
            "paired_vs_lasco_both": A._paired_delta(y[te][m_both], lasco_pred[m_both],
                                                    pred_all[te][m_both]),
            "n_test_c3": int(m_c3.sum()), "n_test_both": int(m_both.sum()),
        }
        out["models"][form] = rec
        pd.DataFrame({
            "timestamp": ts_te.to_numpy(),
            "event_id": df["event_id"].to_numpy()[te],
            "y_true": y[te],
            "y_pred_base": base_pred,
            "y_pred_lasco": lasco_pred,
            "y_pred_c3_only": pred_all[te],
            "c3_covered": cov_c3[te], "lasco_covered": cov_lasco[te],
        }).to_parquet(exp / "predictions" / f"primary_{form}_test.parquet", index=False)
        d = rec["paired_vs_base"]
        print(f"[60] {form:9s} C3-covered n={int(m_c3.sum())} delta_vs_base={d['delta_mae']:+.2f}h "
              f"CI [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]", flush=True)

    n_cov = coverage["test"]["n_c3"]
    out["estimable"] = bool(n_cov >= MIN_COVERED)
    out["verdict"] = "ESTIMABLE" if out["estimable"] else "NOT ESTIMABLE"

    with open(exp / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_strict_json(out), f, indent=2, allow_nan=False)
    pd.DataFrame([{"split": s, **c} for s, c in coverage.items()]).to_csv(
        exp / "coverage.csv", index=False)
    print(f"[60] verdict={out['verdict']} C3-covered test={n_cov} -> {exp}", flush=True)
    print("STAGE 60 OK", flush=True)


if __name__ == "__main__":
    main()
