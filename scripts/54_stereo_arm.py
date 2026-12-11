"""Stage 54 — STEREO features and first STEREO arrival arm (DEC-093).

Frozen design (DEC-093, registered before any STEREO feature exists):

* every verified STEREO browse JP2 is resized to 1024x1024 and passed through
  the unchanged DEC-072 extractor/geometry (`coronagraph.build_table`), once
  per instrument, in obs_time order;
* evaluation arms on the primary label set, stage-22 forms/hyperparameters,
  train fit only: base+STEREO-A (COR1+COR2) and base+LASCO+STEREO-A, paired
  on identical covered test rows against the frozen base arm and the frozen
  stage-53 LASCO arm respectively;
* STEREO-B frames are extracted into the table but excluded from the arms
  (coverage ends 2014-09-27 — era confound, DEC-093);
* no adoption under any outcome; committed cells unchanged.

Outputs: ``data/processed/stereo_features.parquet`` (gitignored) and
``results/exp_41_stereo_arm/{summary.json,coverage.csv,predictions/}``.
"""
from __future__ import annotations

import json
import math
import numbers
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import arrival as A  # noqa: E402
from vssc_sw.v2 import coronagraph as COR  # noqa: E402
from vssc_sw.v2.dataset import load_omni  # noqa: E402
from vssc_sw.v2.stereo_features import (  # noqa: E402
    INSTRUMENTS_A,
    INSTRUMENTS_ALL,
    frames_frame,
    write_resized_copies,
)

STEREO_ROOT = ROOT / "data/raw/stereo"
RESIZED_ROOT = ROOT / "data/processed/stereo_resized"
MANIFEST_PATH = STEREO_ROOT / "download_manifest_stereo_events.csv"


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
    exp = P["results"] / "exp_41_stereo_arm"
    (exp / "predictions").mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 54 — STEREO features + arrival arm (DEC-093)", flush=True)
    print("=" * 70, flush=True)

    t0 = time.time()
    manifest = pd.read_csv(MANIFEST_PATH, low_memory=False)
    frames_by_inst = {inst: frames_frame(manifest, inst, STEREO_ROOT, RESIZED_ROOT)
                      for inst in INSTRUMENTS_ALL}
    tasks = []
    for _inst, fr in frames_by_inst.items():
        for _, r in fr.iterrows():
            tasks.append((str(STEREO_ROOT / r["file"]), str(r["path"])))
    todo = [t for t in tasks if not Path(t[1]).exists()]
    print(f"[54] {len(tasks)} distinct frames, {len(todo)} resized copies to write", flush=True)
    shapes = write_resized_copies(todo, workers=8) if todo else {}
    bad = [s for s in shapes.values() if "unreadable" in s or "failed" in s]
    from collections import Counter
    print(f"[54] resize done ({time.time()-t0:.0f}s); native shapes: "
          f"{Counter(shapes.values()).most_common(6)}; problems={len(bad)}", flush=True)

    tables = {}
    for inst, fr in frames_by_inst.items():
        tab, stats = COR.build_table(fr, workers=8)
        tables[inst] = tab
        print(f"[54] {inst}: {len(tab)} feature rows, failed={stats.get('frames_failed')}",
              flush=True)
    combined = pd.concat(tables.values(), ignore_index=True)
    combined.to_parquet(P["processed"] / "stereo_features.parquet", index=False)
    print(f"[54] combined feature table: {combined.shape} ({time.time()-t0:.0f}s)", flush=True)

    # ---- evaluation arms (primary label set) ----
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

    stereo_joined = {}
    for inst in INSTRUMENTS_A:
        stereo_joined[inst] = COR.join_causal(
            tables[inst], df["t"], max_age_h=COR.MAX_AGE_HOURS, prefix=f"{inst}_")
    def design(extra_parts: list[pd.DataFrame]) -> pd.DataFrame:
        parts = [X.reset_index(drop=True)] + [p.reset_index(drop=True) for p in extra_parts]
        return pd.concat(parts, axis=1)

    arms_X = {
        "stereo_a": design([stereo_joined[i] for i in INSTRUMENTS_A]),
        "lasco_stereo_a": design([lasco_joined[lasco_cols]]
                                 + [stereo_joined[i] for i in INSTRUMENTS_A]),
    }
    y = df["transit_hours"].to_numpy(dtype=float)
    split = df["split"].to_numpy()
    idx = {s: np.flatnonzero(split == s) for s in ("train", "val", "test")}
    cov_stereo = np.ones(len(df), dtype=bool)
    for inst in INSTRUMENTS_A:
        cov_stereo &= stereo_joined[inst][f"{inst}_age_hours"].notna().to_numpy()
    cov_lasco = lasco_joined["coro_age_hours"].notna().to_numpy()

    coverage = {}
    for s in ("train", "val", "test"):
        m = split == s
        coverage[s] = {
            "n": int(m.sum()),
            "n_stereo_a": int((cov_stereo & m).sum()),
            "n_lasco": int((cov_lasco & m).sum()),
            "n_both": int((cov_stereo & cov_lasco & m).sum()),
        }

    exp10 = P["results"] / "exp_10_cme_arrival"
    exp40 = P["results"] / "exp_40_coronagraph_coverage/predictions"
    out: dict = {
        "stage": 54, "decision": "DEC-093",
        "design": {"resize": "1024x1024 (INTER_AREA down / INTER_LINEAR up)",
                   "geometry": "DEC-072 verbatim (annulus [190,640) px, 6 rings, 16 sectors)",
                   "arms": list(arms_X), "forms": ["ridge", "lightgbm"],
                   "paired": "vs frozen base (stereo_a) and vs frozen LASCO arm (lasco_stereo_a)"},
        "acquisition": {"manifest_rows": int(len(manifest)),
                        "verified": int((manifest.status == "verified").sum())},
        "extraction": {inst: {"frames": int(len(frames_by_inst[inst])),
                              "table_rows": int(len(tables[inst]))}
                       for inst in INSTRUMENTS_ALL},
        "native_shapes": dict(Counter(shapes.values()).most_common(10)),
        "resize_problems": int(len(bad)),
        "coverage_primary": coverage,
        "models": {},
    }

    te = idx["test"]
    ts_te = pd.DatetimeIndex(pd.to_datetime(df["t"].to_numpy()[te], utc=True))
    cov_te = cov_stereo[te]
    both_te = cov_te & cov_lasco[te]
    for form, model_proto in _forms().items():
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
            import copy as _copy
            model = _copy.deepcopy(model_proto)
            model.fit(Xb.iloc[idx["train"]], y[idx["train"]])
            pred_all = np.asarray(model.predict(Xb), dtype=float)
            preds_store[arm] = pred_all[te]
            if arm == "stereo_a":
                m_ = cov_te
                rec[arm] = {
                    "test_covered": A._score(y[te][m_], pred_all[te][m_], ref=base_pred[m_]),
                    "paired_vs_base": A._paired_delta(y[te][m_], base_pred[m_], pred_all[te][m_]),
                    "n_test_covered": int(m_.sum()),
                }
            else:
                m_ = both_te
                rec[arm] = {
                    "test_covered_both": A._score(y[te][m_], pred_all[te][m_],
                                                  ref=lasco_pred[m_]),
                    "paired_vs_lasco": A._paired_delta(y[te][m_], lasco_pred[m_],
                                                       pred_all[te][m_]),
                    "paired_vs_base": A._paired_delta(y[te][m_], base_pred[m_],
                                                      pred_all[te][m_]),
                    "n_test_covered_both": int(m_.sum()),
                }
            print(f"[54] {form:9s} {arm:14s} done", flush=True)
        out["models"][form] = rec
        pd.DataFrame({
            "timestamp": ts_te.to_numpy(),
            "event_id": df["event_id"].to_numpy()[te],
            "y_true": y[te],
            "y_pred_base": base_pred,
            "y_pred_lasco": lasco_pred,
            "y_pred_stereo_a": preds_store["stereo_a"],
            "y_pred_lasco_stereo_a": preds_store["lasco_stereo_a"],
            "stereo_covered": cov_te, "lasco_covered": cov_lasco[te],
        }).to_parquet(exp / "predictions" / f"primary_{form}_test.parquet", index=False)

    n_cov_test = coverage["test"]["n_stereo_a"]
    out["estimable"] = bool(n_cov_test >= 30)
    out["verdict"] = "ESTIMABLE" if out["estimable"] else "NOT ESTIMABLE"
    out["elapsed_s"] = round(time.time() - t0, 1)

    with open(exp / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_strict_json(out), f, indent=2, allow_nan=False)
    pd.DataFrame([{"split": s, **c} for s, c in coverage.items()]).to_csv(
        exp / "coverage.csv", index=False)
    print(f"[54] verdict={out['verdict']} stereo-covered test={n_cov_test} "
          f"in {out['elapsed_s']:.0f}s -> {exp}", flush=True)
    print("STAGE 54 OK", flush=True)


if __name__ == "__main__":
    main()
