"""Stage 56 — C3 coronagraph arm (DEC-097).

Completes remaining item 2: the Tier-1 acquisition delivered verified LASCO C3
frames (5,628) but no C3 feature definition existed. Per DEC-097, every verified
C3 frame is resized to 1024x1024 and passed through the verbatim DEC-072
extractor/geometry; the arm (base + LASCO-C2 + C3) is fitted with the stage-22
forms on train only and paired against the frozen stage-53 LASCO arm on test
events covered by both joins. No adoption under any outcome.

Outputs: ``data/processed/c3_features.parquet`` (gitignored) and
``results/exp_43_c3_arm/{summary.json,coverage.csv,predictions/}``.
"""
from __future__ import annotations

import copy
import json
import math
import numbers
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import arrival as A  # noqa: E402
from vssc_sw.v2 import coronagraph as COR  # noqa: E402
from vssc_sw.v2.dataset import load_omni  # noqa: E402
from vssc_sw.v2.stereo_features import write_resized_copies  # noqa: E402

CORO_ROOT = ROOT / "data/raw/coronagraph"
RESIZED_ROOT = ROOT / "data/processed/c3_resized"
MIN_BOTH_COVERED = 30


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
    exp = P["results"] / "exp_43_c3_arm"
    (exp / "predictions").mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 56 — C3 coronagraph arm (DEC-097)", flush=True)
    print("=" * 70, flush=True)
    t0 = time.time()

    man = pd.read_csv(CORO_ROOT / "download_manifest_coronagraph.csv", low_memory=False)
    man = man[(man["instrument"] == "lasco_c3") & (man["status"] == "verified")].copy()
    man["obs_time"] = pd.to_datetime(man["obs_time"], utc=True, errors="coerce")
    man["target_date"] = pd.to_datetime(man["target_date"], utc=True, errors="coerce")
    man = man.dropna(subset=["obs_time"]).sort_values(["obs_time", "target_date"])
    man = man.drop_duplicates(subset=["image_id"], keep="first").reset_index(drop=True)
    man["path"] = [RESIZED_ROOT / f"lasco_c3_{i:06d}.png" for i in range(len(man))]

    tasks = [(str(CORO_ROOT / f), str(p)) for f, p in zip(man["file"], man["path"], strict=False)]
    todo = [t for t in tasks if not Path(t[1]).exists()]
    print(f"[56] {len(tasks)} distinct C3 frames, {len(todo)} resized copies to write", flush=True)
    shapes = write_resized_copies(todo, workers=8) if todo else {}
    problems = [s for s in shapes.values() if "unreadable" in s or "failed" in s]
    print(f"[56] resize done ({time.time()-t0:.0f}s) shapes={Counter(shapes.values()).most_common(6)} "
          f"problems={len(problems)}", flush=True)

    frames = man[["sample_id", "instrument", "image_id", "target_date", "obs_time", "file", "path"]].copy()
    table, stats = COR.build_table(frames, workers=8)
    table.to_parquet(P["processed"] / "c3_features.parquet", index=False)
    print(f"[56] C3 feature table: {table.shape} failed={stats.get('frames_failed')} "
          f"({time.time()-t0:.0f}s)", flush=True)

    omni = load_omni()
    df = A.load_matched(P["cme_dir"], label_set="primary")
    X, _cols = A.arrival_features(df, omni)
    arrival = json.loads((P["results"] / "exp_10_cme_arrival/arrival.json")
                         .read_text(encoding="utf-8"))
    lasco_feats = arrival["primary"]["coronagraph_arm"]["features"]
    lasco_table = pd.read_parquet(P["processed"] / "coronagraph_features.parquet")
    lasco_joined = COR.join_causal(lasco_table, df["t"], max_age_h=COR.MAX_AGE_HOURS)
    lasco_cols = [c for c in lasco_joined.columns
                  if c in set(lasco_feats) | {"coro_age_hours"}]
    c3_joined = COR.join_causal(table, df["t"], max_age_h=COR.MAX_AGE_HOURS, prefix="c3_")
    Xb = pd.concat([X.reset_index(drop=True), lasco_joined[lasco_cols].reset_index(drop=True),
                    c3_joined.reset_index(drop=True)], axis=1)

    y = df["transit_hours"].to_numpy(dtype=float)
    split = df["split"].to_numpy()
    idx = {s: np.flatnonzero(split == s) for s in ("train", "val", "test")}
    cov_lasco = lasco_joined["coro_age_hours"].notna().to_numpy()
    cov_c3 = c3_joined["c3_age_hours"].notna().to_numpy()
    coverage = {}
    for s in ("train", "val", "test"):
        m = split == s
        coverage[s] = {"n": int(m.sum()), "n_lasco": int((cov_lasco & m).sum()),
                       "n_c3": int((cov_c3 & m).sum()),
                       "n_both": int((cov_lasco & cov_c3 & m).sum())}
    print(f"[56] coverage: {coverage}", flush=True)

    exp40 = P["results"] / "exp_40_coronagraph_coverage/predictions"
    te = idx["test"]
    ts_te = pd.DatetimeIndex(pd.to_datetime(df["t"].to_numpy()[te], utc=True))
    both_te = cov_lasco[te] & cov_c3[te]

    out: dict = {
        "stage": 56, "decision": "DEC-097",
        "design": {"resize": "1024x1024 (INTER_AREA down / INTER_LINEAR up)",
                   "geometry": "DEC-072 verbatim, c3_ prefix",
                   "arm": "base + LASCO-C2 (frozen feats) + C3",
                   "paired_vs": "frozen stage-53 LASCO arm on both-covered test rows"},
        "extraction": {"frames": int(len(frames)), "table_rows": int(len(table)),
                       "resize_problems": int(len(problems)),
                       "native_shapes": dict(Counter(shapes.values()).most_common(10))},
        "coverage_primary": coverage,
        "models": {},
    }

    for form, proto in _forms().items():
        model = copy.deepcopy(proto)
        model.fit(Xb.iloc[idx["train"]], y[idx["train"]])
        pred_all = np.asarray(model.predict(Xb), dtype=float)
        lp = exp40 / f"primary_{form}_test_covered.parquet"
        ldf = pd.read_parquet(lp)
        lasco_map = dict(zip(pd.to_datetime(ldf["timestamp"], utc=True),
                             ldf["y_pred_coronagraph"], strict=False))
        lasco_pred = np.array([lasco_map.get(t, np.nan) for t in ts_te], dtype=float)
        m_ = both_te
        rec = {
            "test_both_covered": A._score(y[te][m_], pred_all[te][m_], ref=lasco_pred[m_]),
            "paired_vs_lasco": A._paired_delta(y[te][m_], lasco_pred[m_], pred_all[te][m_]),
            "n_test_both": int(m_.sum()),
        }
        out["models"][form] = rec
        pd.DataFrame({
            "timestamp": ts_te.to_numpy(),
            "event_id": df["event_id"].to_numpy()[te],
            "y_true": y[te],
            "y_pred_lasco": lasco_pred,
            "y_pred_lasco_c3": pred_all[te],
            "lasco_covered": cov_lasco[te], "c3_covered": cov_c3[te],
        }).to_parquet(exp / "predictions" / f"primary_{form}_test.parquet", index=False)
        d = rec["paired_vs_lasco"]
        print(f"[56] {form:9s} both-covered n={int(m_.sum())} delta={d['delta_mae']:+.2f}h "
              f"CI [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]", flush=True)

    n_both = coverage["test"]["n_both"]
    out["estimable"] = bool(n_both >= MIN_BOTH_COVERED)
    out["verdict"] = "ESTIMABLE" if out["estimable"] else "NOT ESTIMABLE"
    out["elapsed_s"] = round(time.time() - t0, 1)

    with open(exp / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_strict_json(out), f, indent=2, allow_nan=False)
    pd.DataFrame([{"split": s, **c} for s, c in coverage.items()]).to_csv(
        exp / "coverage.csv", index=False)
    print(f"[56] verdict={out['verdict']} both-covered test={n_both} "
          f"in {out['elapsed_s']:.0f}s -> {exp}", flush=True)
    print("STAGE 56 OK", flush=True)


if __name__ == "__main__":
    main()
