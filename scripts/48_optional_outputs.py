"""Stage 48 — optional outputs (W-04): CME arrival speed and disturbance expectation.

Both deliverables are optional in the brief and are built only where the frozen
labels support evaluation. DEC-075 fixes the design before this script runs;
DEC-076 records the outcome afterwards.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2.dataset import load_omni  # noqa: E402
from vssc_sw.v2.optional_outputs import (  # noqa: E402
    build_disturbance_table,
    run_arrival_speed,
    run_disturbance,
)


def _strict_json(obj):
    """Normalise a result tree to strict RFC-8259 JSON (non-finite -> null)."""
    import math
    import numbers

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


def _write_json(path: Path, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_strict_json(obj), f, indent=2, allow_nan=False)


def main() -> None:
    P = paths()
    exp = P["results"] / "exp_35_optional_outputs"
    exp.mkdir(parents=True, exist_ok=True)
    print("=" * 70, flush=True)
    print("STAGE 48 — optional outputs (arrival speed, disturbance)", flush=True)
    print("=" * 70, flush=True)

    omni = load_omni()
    cme_dir = P["cme_dir"]
    aia_path = P["processed"] / "aia_features.parquet"

    speed = run_arrival_speed(cme_dir, omni, exp,
                              model_dir=P["models"] / "v2" / "arrival")
    _write_json(exp / "speed.json", speed)
    rows = []
    for arm, rec in speed["arms"].items():
        t = rec["test"]
        rows.append({"arm": arm, "forecast": rec["forecast"],
                     "preregistered": rec["preregistered"],
                     "test_MAE": t["MAE"], "test_MedAE": t["MedAE"],
                     "test_RMSE": t["RMSE"], "test_R2": t["R2"], "test_Bias": t["Bias"],
                     "within_50kms": t["within_50kms"],
                     "within_100kms": t["within_100kms"],
                     "skill_vs_median": t["skill_vs_median"],
                     "skill_vs_physics_observed": t["skill_vs_physics_observed"]})
    pd.DataFrame(rows).to_csv(exp / "speed_arms.csv", index=False)

    print(f"[speed] events {speed['n']}", flush=True)
    for r in rows:
        print(f"[speed {r['arm']:17s}] MAE={r['test_MAE']:8.2f} km/s  "
              f"R2={r['test_R2']:+.3f}  bias={r['test_Bias']:+7.2f}  "
              f"within100={r['within_100kms']:.2f}  "
              f"skill_vs_median={r['skill_vs_median']:+.3f}", flush=True)
    for k, v in speed["paired"].items():
        print(f"[speed paired {k:32s}] dMAE={v['delta_mae']:+8.2f} "
              f"CI [{v['ci'][0]:+8.2f},{v['ci'][1]:+8.2f}] n={v['n']}", flush=True)

    table, cols = build_disturbance_table(cme_dir, omni, aia_path)
    dist = run_disturbance(table, cols, exp)
    _write_json(exp / "disturbance.json", dist)
    table.to_parquet(exp / "disturbance_table.parquet", index=False)

    print(f"[disturbance] verdict={dist['verdict']} n={dist['n']} "
          f"positives={dist['positives']}", flush=True)
    for name, rec in dist.get("models", {}).items():
        t = rec["test"]
        print(f"[disturbance {name:9s}] PR-AUC={t['pr_auc']:.4f} "
              f"base={t['base_rate']:.4f} ROC={t['roc_auc']:.4f} "
              f"Brier={t['brier']:.4f} F1={t['f1']:.4f}", flush=True)

    print("STAGE 48 OK", flush=True)


if __name__ == "__main__":
    main()
