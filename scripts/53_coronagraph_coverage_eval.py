"""Stage 53 — coronagraph coverage evaluation with frozen stage-22 models (DEC-089).

After DEC-088 completed the LASCO C2 acquisition to 2026-01-10 and stage 46
regenerated the feature table, the primary test split has 77/89 covered events
(DEC-072 join: latest frame at-or-before the event, max age 48 h). This stage
loads the **frozen** stage-22 coronagraph-arm joblibs — no refitting — rebuilds
their exact input design (arrival features + the 57 frozen coronagraph columns
in recorded order), predicts every primary/all event, and scores the covered
test subset paired against the frozen non-coronagraph arms on identical rows.

Outputs: ``results/exp_40_coronagraph_coverage/{summary.json,coverage.csv,predictions/}``.
"""
from __future__ import annotations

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


def acquisition_counts(coro_dir: Path) -> dict:
    """Manifest tallies per instrument/status (the DEC-088 acquisition record)."""
    man = coro_dir / "download_manifest_coronagraph.csv"
    if not man.exists():
        return {"manifest_present": False}
    df = pd.read_csv(man, low_memory=False)
    out = {"manifest_present": True, "rows": int(len(df)), "instruments": {}}
    for inst, g in df.groupby("instrument"):
        out["instruments"][str(inst)] = {
            "status": {str(k): int(v) for k, v in g["status"].value_counts().items()},
            "target_range": [str(g["target_date"].min()), str(g["target_date"].max())],
        }
    return out


def evaluate_label(label_set: str, P, table: pd.DataFrame, omni) -> dict:
    exp10 = P["results"] / "exp_10_cme_arrival"
    arrival = json.loads((exp10 / "arrival.json").read_text(encoding="utf-8"))
    frozen_feats = arrival[label_set]["coronagraph_arm"]["features"]

    df = A.load_matched(P["cme_dir"], label_set=label_set)
    X, _cols = A.arrival_features(df, omni)
    joined = join_causal(table, df["t"], max_age_h=MAX_AGE_HOURS)
    missing = [c for c in frozen_feats if c not in joined.columns]
    if missing:
        raise KeyError(f"frozen coronagraph features absent from join: {missing[:5]}")
    # replicate _coronagraph_arm's training design exactly: the full join was
    # concatenated (coro_age_hours included); the recorded 57 frozen features
    # plus the age column, in join order, are the model inputs
    join_cols = [c for c in joined.columns
                 if c in set(frozen_feats) | {"coro_age_hours"}]
    Xb = pd.concat([X.reset_index(drop=True),
                    joined[join_cols].reset_index(drop=True)], axis=1)
    y = df["transit_hours"].to_numpy(dtype=float)
    split = df["split"].to_numpy()
    covered = joined["coro_age_hours"].notna().to_numpy()
    age = joined["coro_age_hours"].to_numpy(dtype=float)

    coverage = {}
    for s in ("train", "val", "test"):
        m = split == s
        coverage[s] = {"n": int(m.sum()), "n_covered": int((covered & m).sum()),
                       "frac": float((covered & m).sum() / m.sum()) if m.sum() else None}

    rec: dict = {"coverage": coverage, "models": {}}
    te_mask = (split == "test") & covered
    for form in ("ridge", "lightgbm"):
        model = joblib.load(exp10 / f"arrival_{label_set}_{form}_coronagraph.joblib")
        pred_coro = np.asarray(model.predict(Xb), dtype=float)
        base_path = exp10 / f"arrival_{label_set}_{form}_test.parquet"
        base_df = pd.read_parquet(base_path)
        base_df["timestamp"] = pd.to_datetime(base_df["timestamp"], utc=True)
        te_idx = np.flatnonzero(split == "test")
        base_map = dict(zip(base_df["timestamp"], base_df["y_pred"], strict=False))
        base_pred = np.array([base_map.get(pd.Timestamp(t), np.nan)
                              for t in df["t"].to_numpy()[te_idx]], dtype=float)
        y_te = y[te_idx]
        cov_local = covered[te_idx]
        p_cov = pred_coro[te_idx][cov_local]
        b_cov = base_pred[cov_local]
        y_cov = y_te[cov_local]
        rec["models"][form] = {
            "test_covered": A._score(y_cov, p_cov, ref=b_cov),
            "paired_vs_base": A._paired_delta(y_cov, b_cov, p_cov),
            "n_test_covered": int(cov_local.sum()),
        }
        va_mask = (split == "val") & covered
        if va_mask.any():
            rec["models"][form]["val_covered_mae"] = float(
                np.mean(np.abs(y[va_mask] - pred_coro[va_mask])))
        cov_rows = np.flatnonzero(te_mask)
        pd.DataFrame({
            "timestamp": df["t"].to_numpy()[cov_rows],
            "event_id": df["event_id"].to_numpy()[cov_rows],
            "y_true": y[cov_rows],
            "y_pred_base": base_pred[cov_local],
            "y_pred_coronagraph": p_cov,
            "frame_age_hours": age[cov_rows],
        }).to_parquet(
            P["results"] / "exp_40_coronagraph_coverage" / "predictions"
            / f"{label_set}_{form}_test_covered.parquet", index=False)
        d = rec["models"][form]["paired_vs_base"]
        print(f"[53] {label_set} {form:9s} covered-test n={int(cov_local.sum())} "
              f"MAE base={np.mean(np.abs(y_cov-b_cov)):.2f}h coro={np.mean(np.abs(y_cov-p_cov)):.2f}h "
              f"delta={d['delta_mae']:+.2f}h CI [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]", flush=True)
    return rec


def main() -> None:
    P = paths()
    exp = P["results"] / "exp_40_coronagraph_coverage"
    (exp / "predictions").mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 53 — coronagraph coverage evaluation, frozen models (DEC-089)", flush=True)
    print("=" * 70, flush=True)

    table = pd.read_parquet(P["processed"] / "coronagraph_features.parquet")
    omni = load_omni()
    print(f"[53] feature table: {len(table)} frames", flush=True)

    out: dict = {"stage": 53, "decision": "DEC-089",
                 "design": {"evaluation": "frozen stage-22 coronagraph-arm models, no refit",
                            "join": f"DEC-072 causal join, max age {MAX_AGE_HOURS:g} h",
                            "primary_label_set": "primary"},
                 "acquisition": acquisition_counts(P["raw"] if "raw" in P else P["processed"].parent / "raw" / "coronagraph"),
                 "labels": {}}
    cov_rows = []
    for label_set in ("primary", "all"):
        rec = evaluate_label(label_set, P, table, omni)
        out["labels"][label_set] = rec
        for s, c in rec["coverage"].items():
            cov_rows.append({"label_set": label_set, "split": s, **c})

    prim = out["labels"]["primary"]["coverage"]["test"]
    out["estimable"] = bool(prim["n_covered"] >= 30)
    out["verdict"] = "ESTIMABLE" if out["estimable"] else "NOT ESTIMABLE"

    with open(exp / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_strict_json(out), f, indent=2, allow_nan=False)
    pd.DataFrame(cov_rows).to_csv(exp / "coverage.csv", index=False)
    print(f"[53] verdict={out['verdict']} primary test covered "
          f"{prim['n_covered']}/{prim['n']} -> {exp}", flush=True)
    print("STAGE 53 OK", flush=True)


if __name__ == "__main__":
    main()
